"""Tests for ``cayu new`` (the project scaffold)."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from cayu._version import __version__ as cayu_version
from cayu.applications import CayuApp
from cayu.cli import main
from cayu.cli._bounded_command import BoundedCommandResult
from cayu.cli.project import project_context
from cayu.cli.scaffold_check import check_declared_scaffold_source
from cayu.cli.scaffold_plan import PRESETS, normalize_application_plan
from cayu.environments import (
    CodingDependencyInput,
    CodingToolchainError,
    CodingToolchainProfile,
    verify_local_coding_toolchain_dependencies,
)
from cayu.environments.docker_coding import DockerCodingEnvironmentFactory
from cayu.evals.models import EvalStatus
from cayu.evals.reporting import load_eval_run
from cayu.evals.testing import ScriptedModelProvider
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent, ProviderNotConfigured
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.runners.docker_workload import DockerImageIdentity
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.requests import RunRequest
from cayu.storage.memory import InMemoryKnowledgeStore
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tools.structured_commands import StructuredCommandToolPolicy
from cayu.workspaces.local import LocalWorkspace

_RESERVED_TEMPLATE_TOKENS = (
    "__PROJECT_NAME__",
    "__AGENT_NAME__",
    "__REVIEWER_NAME__",
    "__CAYU_VERSION__",
    "__PROVIDER_DISPLAY__",
    "__PROVIDER_LITERAL__",
    "__PROVIDER_GUIDE_POINTER__",
)


def _assert_generated_configuration_boundary(project: Path) -> None:
    """Keep maintained application configuration reads in one owned module."""

    settings = project / "configuration" / "settings.py"
    assert settings.is_file()
    assert "os.environ" in settings.read_text(encoding="utf-8")
    forbidden = (
        "os.environ",
        "os.getenv",
        "public_authority_alias_codec_from_environment(",
    )
    for path in project.rglob("*.py"):
        relative = path.relative_to(project)
        # Only pytest loads tests/ and the root conftest.py; the application never
        # does. The root conftest lends the tests a memory evidence key. The web app's
        # generated routes, the same in every project that has them, read only
        # CAYU_PROXY_IDENTITY_HEADER, the header Cayu's own sign-in reads from there too.
        if (
            path == settings
            or relative.parts[0] == "tests"
            or relative == Path("conftest.py")
            or relative.parts[:3] == ("integrations", "http", "generated")
        ):
            continue
        source = path.read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in source, f"{relative} bypasses configuration/settings.py"


def _bypass_coding_dependency_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep non-probe scaffold tests independent of host ripgrep availability."""

    from cayu.cli import scaffold

    git = shutil.which("git")
    assert git is not None

    def bypass(*, parent: Path) -> tuple[str, str]:
        del parent
        return git, "test-owned-rg"

    monkeypatch.setattr(scaffold, "_preflight_coding_commands", bypass)


def _compatible_coding_probe_result() -> BoundedCommandResult:
    """Return all positive evidence consumed by one dependency-preflight test."""

    evidence = (
        b"probe.txt\0staged.txt\0search.txt\0"
        b" M probe.txt\0A  staged.txt\0AM probe.txt\0"
        b"-cayu scaffold probe\n+cayu scaffold semantic probe\n"
        b"-cayu dependency baseline\n+cayu dependency changed\n"
        b"staged.txt\n+cayu staged semantic probe\n"
        b"1\t1\tprobe.txt\0"
        b"1\t0\tprobe.txt\0"
        b"1\t0\tstaged.txt\0"
        b"probe.txt|1|cayu scaffold semantic probe\n"
        b"search.txt|1|cayu dependency needle\n"
        b"probe.txt\01\nsearch.txt\01\n"
    )
    return BoundedCommandResult(
        returncode=0,
        output=evidence,
        output_truncated=False,
    )


def _install_hermetic_coding_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide exact test-owned Git/rg probe seams without invoking host tools."""

    from cayu.cli import scaffold

    monkeypatch.setattr(
        scaffold.shutil,
        "which",
        lambda command: f"/test-bin/{command}" if command in {"git", "rg"} else None,
    )

    def compatible(argv, **kwargs) -> BoundedCommandResult:
        del argv, kwargs
        return _compatible_coding_probe_result()

    monkeypatch.setattr(scaffold, "run_bounded_command", compatible)


def test_cayu_new_creates_a_valid_importable_project(tmp_path: Path, capsys) -> None:
    class FalsySessionStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        def __bool__(self) -> bool:
            return False

    class FalsyTaskStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __bool__(self) -> bool:
            return False

    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    proj = tmp_path / "myproj"
    _assert_generated_configuration_boundary(proj)
    for filename in (
        "app.py",
        "configuration/settings.py",
        "agents/registration.py",
        "CLAUDE.md",
        "pyproject.toml",
        "README.md",
        ".gitignore",
    ):
        assert (proj / filename).exists()
    for dirname in (
        "agents",
        "configuration",
        "domain",
        "environments",
        "evals",
        "integrations",
        "knowledge",
        "memory",
        "observability",
        "operations",
        "policies",
        "prompts",
        "tests",
        "tools",
        "workflows",
        "data",
    ):
        assert (proj / dirname).is_dir()

    # The generated app.py must import cleanly: every cayu export in the template
    # exists and the syntax is valid. build_app() is not called at import, so no
    # API key is needed here.
    spec = importlib.util.spec_from_file_location("scaffolded_app", proj / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(proj):
        spec.loader.exec_module(module)
    assert hasattr(module, "build_app")
    assert not any(isinstance(value, CayuApp) for value in vars(module).values())

    session_store = FalsySessionStore()
    task_store = FalsyTaskStore()
    first_app = module.build_app(
        provider=ScriptedModelProvider([]),
        session_store=session_store,
        task_store=task_store,
        knowledge_store=InMemoryKnowledgeStore(),
    )
    second_app = module.build_app(
        provider=ScriptedModelProvider([]),
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        knowledge_store=InMemoryKnowledgeStore(),
    )
    assert first_app is not second_app
    assert first_app.session_store is session_store
    assert first_app.task_store is task_store
    manifest = first_app.describe()
    assert manifest.stores.knowledge == "InMemoryKnowledgeStore"
    assert manifest.runtime.request_footprint.fingerprinting_enabled is True
    assert manifest.runtime.request_footprint.fingerprint_key_id == "standard-local-v1"
    agent = manifest.agents[0]
    assert agent.context_policy == "AutomaticRecallContextPolicy"
    assert agent.tool_policy == "ParameterConstrainedToolPolicy"
    assert {tool.name for tool in agent.tools} == {
        "ask_user",
        "current_time",
        "list_artifacts",
        "list_knowledge",
        "read_file",
        "read_knowledge",
        "remember_knowledge",
        "search_knowledge",
    }
    assert manifest.runtime.tool_result_projection_policy is not None
    assert (
        next(tool for tool in agent.tools if tool.name == "remember_knowledge").policy_coverage
        == "conditional"
    )
    environment = manifest.environments[0]
    assert environment.artifact_store == "LocalArtifactStore"
    assert environment.knowledge_store == "InMemoryKnowledgeStore"
    assert environment.runner is None
    assert environment.vault is None
    assert environment.mcp_servers == ()
    memory_key = proj / "data" / "memory-evidence.key"
    assert len(memory_key.read_text(encoding="utf-8").strip().encode("utf-8")) >= 32
    if os.name != "nt":
        assert memory_key.stat().st_mode & 0o777 == 0o600

    app_source = (proj / "app.py").read_text(encoding="utf-8")
    configuration_source = (proj / "configuration/settings.py").read_text(encoding="utf-8")
    provider_source = (proj / "configuration/providers.py").read_text(encoding="utf-8")
    storage_source = (proj / "configuration/storage.py").read_text(encoding="utf-8")
    assert "AnthropicProvider" in provider_source
    assert "ChatCompletionsProvider" in provider_source
    assert "OpenAISubscriptionProvider" in provider_source
    assert "CAYU_OPENAI_SUBSCRIPTION" not in provider_source
    assert "_SCAFFOLDED_PROVIDER = None" in configuration_source
    assert 'os.environ.get("CAYU_PROVIDER")' in configuration_source
    pyproject = (proj / "pyproject.toml").read_text(encoding="utf-8")
    assert f'dependencies = ["cayu[otel,postgres,server]=={cayu_version}"]' in pyproject
    assert 'console = ["cayu[console]"]' not in pyproject
    assert 'dev = ["pytest"]' in pyproject
    assert (
        '[tool.cayu.serve]\nauth = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"' in pyproject
    )
    assert '[tool.uv]\ncache-dir = ".cayu/uv-cache"' in pyproject
    assert (proj / ".gitignore").read_text(encoding="utf-8").startswith(".cayu/\n")
    assert '[tool.cayu]\nfactory = "app:build_app"' in pyproject
    assert 'eval_target = "evals.agent:build_eval"' in pyproject
    assert '[tool.cayu.session_store]\nbackend = "sqlite"\npath = "data/cayu.db"' in pyproject
    assert (
        'LOCAL_DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "cayu.db"'
        in storage_source
    )
    assert "        configured_database_url(),\n" in storage_source
    assert "configured_public_authority_alias_codec()" in storage_source
    assert "public_authority_alias_codec_from_environment()" in configuration_source
    assert "os.environ" not in provider_source
    assert "os.environ" not in storage_source
    assert "config=runtime.config" in app_source
    assert "build_tasks = task_store is None" in storage_source
    assert "sessions.sqlite" not in storage_source
    assert "def build_app(" in app_source
    assert "class " not in app_source
    assert (proj / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"
    readme = (proj / "README.md").read_text(encoding="utf-8")
    assert "uv run --no-sync cayu inspect --json" in readme
    assert "uv run --no-sync cayu guide anatomy" in readme
    assert readme.index("## Application structure") < readme.index("## Setup and prove the project")
    assert "pip install -e" not in readme
    assert "```bash\nuv sync\n" in readme
    assert "--extra dev" not in readme
    assert "uv run --no-sync cayu eval run" in readme
    assert "Run setup and proof commands in the listed order" in readme
    assert "Do not parallelize application-" in (proj / "AGENTS.md").read_text(encoding="utf-8")
    assert "uv run --no-sync cayu session list" in readme
    assert "uv run --no-sync cayu serve --dev" in readme
    assert "http://127.0.0.1:8000/cayu/" in readme
    assert "Developer dashboard" in readme
    assert "no Evals-specific Python configuration" in readme
    assert "uv run --no-sync cayu guide evals-first" in readme
    assert "cayu guide evals-ai-quality" in readme
    assert "Fresh Evals execution remains gated" not in readme
    assert "Never mount it with unauthenticated open access on a public listener" in readme
    assert "client-IP checks are not authentication" in readme
    assert "uv run --no-sync cayu auth openai login" in readme
    assert "CAYU_PROVIDER=openai-subscription" in readme
    assert "CAYU_PROVIDER=anthropic" in readme
    assert "ANTHROPIC_API_KEY" in readme
    assert "CAYU_PROVIDER=openrouter" in readme
    assert "OPENROUTER_API_KEY" in readme
    assert "CAYU_MODEL=vendor/model" in readme
    assert 'provider_options["openrouter"]' in readme
    assert "subscription holder's own local" in readme
    assert "development and evaluation" in readme
    assert "not intended for production" in readme
    assert "bypassing plan limits" in readme
    assert "cayu eval run evals.agent:build_eval" not in readme
    assert "uv run --no-sync cayu guide authoring#cayu-map" in readme
    assert "github.com" not in readme
    assert 'uv run --no-sync python run.py --message "YOUR REQUEST"' in readme
    assert "cayu generate slice" not in readme
    output = capsys.readouterr().out
    assert "uv sync\n" in output
    assert "--extra dev" not in output
    assert "uv run --no-sync cayu check --fail-on warning --json" in output
    assert "uv run --no-sync cayu serve --dev" in output
    assert "http://127.0.0.1:8000/cayu/" in output
    assert "none selected" in output


def test_cayu_new_ignores_dotenv_credentials_but_not_the_example(tmp_path: Path) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myproj"
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    names = (".env", ".env.local", ".env.example")
    ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", *names],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ignored.stdout.splitlines() == [".env", ".env.local"]
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "doesn't load a `.env` file itself" in readme
    assert "uv run --no-sync --env-file .env python run.py" in readme


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX umask semantics")
def test_cayu_new_preserves_restrictive_creation_umask(tmp_path: Path) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    script = f"""
import os
import stat
from pathlib import Path
from cayu.cli import main

parent = Path({str(tmp_path)!r})
os.umask(0o077)
if main(["new", "private-project", "--dir", str(parent), "--json"]) != 0:
    raise SystemExit(71)
project = parent / "private-project"
expected = {{
    project: 0o700,
    project / "data": 0o700,
    project / "data" / "artifacts": 0o700,
    project / "app.py": 0o600,
    project / "data" / "memory-evidence.key": 0o600,
}}
for path, mode in expected.items():
    if stat.S_IMODE(path.stat().st_mode) != mode:
        raise SystemExit(72)
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository_root,
        env={**os.environ, "PYTHONPATH": str(repository_root / "src")},
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX mode semantics")
def test_cayu_new_preserves_preexisting_empty_target_mode(tmp_path: Path) -> None:
    target = tmp_path / "existing-project"
    target.mkdir()
    target.chmod(0o711)

    assert main(["new", target.name, "--dir", str(tmp_path), "--json"]) == 0

    assert stat.S_IMODE(target.stat(follow_symlinks=False).st_mode) == 0o711


def test_cayu_new_coding_emits_explicit_composition_and_clean_git_baseline(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "coder"
    _assert_generated_configuration_boundary(project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "unless `REVIEWER_MODEL` in\n`agents/reviewer.py`" in readme
    assert "cayu cloud connections bind primary" not in readme

    for filename in (
        "environments/command_probe.py",
        "environments/coding.py",
        "knowledge/coding.py",
        "operations/coding.py",
        "policies/coding.py",
        "prompts/coding.py",
        "tools/coding.py",
        "agents/reviewer.py",
        "tests/test_coding_composition.py",
    ):
        assert (project / filename).is_file()
    assert (
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        == ""
    )
    assert (
        subprocess.run(
            ["git", "log", "-1", "--format=%s"],
            cwd=project,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        == "Initial Cayu coding composition"
    )

    composition = (project / "operations/coding.py").read_text(encoding="utf-8")
    command_probe = (project / "environments/command_probe.py").read_text(encoding="utf-8")
    assert (project / ".gitignore").read_text(encoding="utf-8").startswith(".cayu/\n")
    assert "from environments.command_probe import" in composition
    assert "cayu.cli._bounded_command" not in composition
    assert "run_bounded_command" in command_probe
    for public_surface in (
        "LocalWorkspace",
        "LocalRunner",
        "LocalArtifactStore",
        "SearchTextTool",
        "GitChangesTool",
        "SubagentTool",
        "SubagentResultTool",
        "UserInputTool",
        "ParameterConstrainedToolPolicy",
    ):
        assert public_surface in composition
    assert "AllRegisteredToolsExposurePolicy" in (project / "agents/registration.py").read_text(
        encoding="utf-8"
    )
    assert 'sqlite_path=state_root / "cayu.db"' in (
        project / "configuration/coding_storage.py"
    ).read_text(encoding="utf-8")
    assert "mode=SubagentExecutionMode.BACKGROUND" in composition
    settings_source = (project / "configuration/settings.py").read_text(encoding="utf-8")
    assert 'os.environ.get("CAYU_WORKSPACE_ROOT", ".")' in settings_source
    assert "configured_coding_workspace_root()" in (project / "environments/coding.py").read_text(
        encoding="utf-8"
    )
    assert "inherit_env=False" in composition
    assert '_STATE_ROOT = _PROJECT_ROOT / ".cayu" / "runtime"' in composition
    assert "excluded_directory_names=_PROTECTED_WORKSPACE_DIRECTORY_NAMES" in composition
    assert "LocalWorkspace.require_path_operations_supported()" in composition
    assert "exclude_directories=_SEARCH_EXCLUDED_DIRECTORIES" in composition
    assert "protected_entry_names=_PROTECTED_WORKSPACE_DIRECTORY_NAMES" in composition
    readme = (project / "README.md").read_text(encoding="utf-8")
    instructions = (project / "AGENTS.md").read_text(encoding="utf-8")
    for identity in (
        "_PRIMARY_TOOL_POLICY_IDENTITY",
        "_SUBAGENT_RESULT_TOOL_IDENTITY",
        "_coding_environment_identity()",
        "REVIEWER_EXECUTION_PROFILE_IDENTITY",
        "_subagent_tool_identity()",
    ):
        assert identity in readme
        assert identity in instructions
    assert "older continuations fail closed" in " ".join(readme.split())
    assert "stale durable continuations fail closed" in " ".join(instructions.split())
    assert "project-owned standard-library support" in " ".join(readme.split())
    assert "state is stored below that protected `.cayu` boundary" in " ".join(readme.split())
    assert "runtime-private `.cayu` directories excluded" in " ".join(instructions.split())
    assert "do not replace it with an import from Cayu's private modules" in " ".join(
        instructions.split()
    )

    spec = importlib.util.spec_from_file_location("coding_scaffolded_app", project / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        monkeypatch.setitem(
            module.build_coding_app.__globals__,
            "_verify_coding_dependencies",
            lambda root: None,
        )
        app = module.build_app(
            provider=ScriptedModelProvider([]),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
    manifest = app.describe()
    assert {agent.name for agent in manifest.agents} == {"coder", "coder-reviewer"}
    registered_primary = app._agents["coder"]
    assert registered_primary.tools["subagent"].tool.spec.execution_profile_identity is not None
    result_tool = registered_primary.tools["subagent_result"].tool
    assert result_tool.spec.execution_profile_identity is not None
    primary = next(agent for agent in manifest.agents if agent.name == "coder")
    assert {tool.name for tool in primary.tools} >= {
        "list_files",
        "search_text",
        "read_file",
        "apply_patch",
        "write_file",
        "edit_file",
        "delete_file",
        "git_changes",
        "list_artifacts",
        "list_knowledge",
        "search_knowledge",
        "read_knowledge",
        "remember_knowledge",
        "subagent",
        "subagent_result",
        "ask_user",
        "current_time",
    }
    assert manifest.defaults.environment == "coding"
    assert manifest.stores.knowledge == "SQLiteKnowledgeStore"

    output = capsys.readouterr().out
    assert "pytest -q tests/test_coding_composition.py" in output
    assert '--agent coder --message "YOUR REQUEST"' in output


def test_cayu_new_docker_coding_emits_explicit_checks_and_immutable_image_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert (
        main(
            [
                "new",
                "docker-coder",
                "--preset",
                "coding",
                "--execution",
                "docker",
                "--coding-toolchain",
                "python",
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "docker-coder"
    expected_support = {
        ".dockerignore",
        "Dockerfile.coding",
        "build_coding_image.py",
        "docker-coding-build.json",
        "docker-coding-image.json",
        "domain/coding_product.py",
        "integrations/github.py",
        "integrations/remote_git.py",
        "tests/conftest.py",
        "tests/test_project.py",
        "workflows/coding_product.py",
    }
    assert all((project / path).is_file() for path in expected_support)
    agent_test = (project / "tests/test_agent.py").read_text(encoding="utf-8")
    assert "@pytest.mark.coding_image\ndef test_agent_runs_through_the_runtime()" in agent_test
    private_cayu_imports = {
        path.relative_to(project).as_posix()
        for path in project.rglob("*.py")
        if "from cayu._" in path.read_text(encoding="utf-8")
        or "import cayu._" in path.read_text(encoding="utf-8")
    }
    assert private_cayu_imports == set()
    assert (
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=project,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        == ""
    )

    composition_source = (project / "operations/coding.py").read_text(encoding="utf-8")
    primary_source = (project / "agents" / "agent.py").read_text(encoding="utf-8")
    dockerfile = (project / "Dockerfile.coding").read_text(encoding="utf-8")
    builder = (project / "build_coding_image.py").read_text(encoding="utf-8")
    readme = (project / "README.md").read_text(encoding="utf-8")
    domain_source = (project / "domain" / "coding_product.py").read_text(encoding="utf-8")
    workflow_source = (project / "workflows" / "coding_product.py").read_text(encoding="utf-8")
    remote_git_source = (project / "integrations" / "remote_git.py").read_text(encoding="utf-8")
    github_source = (project / "integrations" / "github.py").read_text(encoding="utf-8")
    # The generated composition assembles library parts instead of copying them.
    assert "select_coding_backend(" in composition_source
    assert "register_coding_environment(" in composition_source
    assert "DockerCodingBackendOptions(" in composition_source
    # Transfer limits come from the library defaults, not scaffold copies.
    assert "DockerWorkspaceTransferLimits" not in composition_source
    assert "RunCheckTool" in composition_source
    assert "RunCommandTool" in composition_source
    assert "StructuredCommandToolPolicy" in composition_source
    assert "CodingToolchainProfile(" in composition_source
    assert "DockerCodingToolchainProfile" not in composition_source
    assert "named_checks_from_toolchain(" in composition_source
    assert "ExactNamedCheckCommandPolicy(" in composition_source
    assert "class _ExactCheckCommandPolicy" not in composition_source
    assert "def register_workspace_environment(" in composition_source
    assert '"docker-coding-image.json",' in composition_source
    assert "does not match the current schema version 4" in composition_source
    assert "_BASE_DEPENDENCY_PATHS" in composition_source
    assert '    "data",\n' in composition_source
    assert "values=list(check_names)" in composition_source
    assert "values=list(command_selectors)" in composition_source
    assert 'code_trust="untrusted"' not in composition_source
    assert "ExecutionRequirements.untrusted" not in composition_source
    assert "ExecCommandTool" not in composition_source
    assert "LocalRunner" not in composition_source
    assert r"(?:\.cayu|\.git|\.runtime)" in composition_source
    assert "PRIMARY_EXECUTION_PROFILE_IDENTITY" in primary_source
    assert "ARG CAYU_BASE_IMAGE" in dockerfile
    assert "ARG CAYU_DEBIAN_SNAPSHOT" in dockerfile
    assert "snapshot.debian.org/archive/debian/%s %s main" in dockerfile
    # The base image's packages can come from the security archive (perl-base, for
    # example), so apt must see it or the pinned packages' dependencies can't install.
    assert "snapshot.debian.org/archive/debian-security/%s %s-security main" in dockerfile
    assert "snapshot.debian.org/archive/debian/%s %s-updates main" in dockerfile
    assert "uv sync --frozen --extra dev --no-install-project" in dockerfile
    assert "from=cayu-wheel" in dockerfile
    assert "pip install" in dockerfile
    assert "cayu_wheel_sha256" in builder
    assert '"--build-context"' in builder
    assert "Docker is the P1 bounded path" in readme
    assert "Untrusted-code execution belongs on Lambda MicroVM" in readme
    assert "does not claim exact" in readme
    assert "patch_ready_for_delivery" in readme
    assert "class CodingProductTask" in domain_source
    assert "class CodingProductApplication" in workflow_source
    assert "await asyncio.to_thread(" in workflow_source
    assert "source_git_authority_validator=self._validate_source_git_authority" in workflow_source
    assert "admit_or_recover_coding_product_request" in workflow_source
    assert "register_coding_product_contract" in workflow_source
    assert "REMOTE_GIT_DELIVERY_ENABLED = False" in remote_git_source
    assert "RemoteGitDeliveryBroker" in remote_git_source
    assert "GITHUB_DELIVERY_ENABLED = False" in github_source
    assert "GitHubPullRequestConnector" in github_source
    assert json.loads((project / "docker-coding-image.json").read_text())["content_digest"] is None
    build_configuration = json.loads((project / "docker-coding-build.json").read_text())
    assert build_configuration["schema_version"] == "2"
    assert build_configuration["profile_revision"] == "1"
    assert build_configuration["extra_build_inputs"] == []
    assert build_configuration["extra_probe_executables"] == []
    assert build_configuration["cayu_wheel"] is None
    assert build_configuration["cayu_wheel_sha256"] is None
    assert build_configuration["debian_snapshot"] is None
    assert build_configuration["debian_suite"] is None
    scaffold_output = capsys.readouterr().out
    assert "Build and record image" in scaffold_output
    assert "admitted trusted-repository Docker checks and commands" in scaffold_output

    check_cli = importlib.import_module("cayu.cli.check")

    def build_app_without_host_dependency_probe(
        target: str,
        *,
        command: str = "Project",
    ) -> CayuApp:
        del command
        assert target == "app:build_app"
        composition = importlib.import_module("operations.coding")
        monkeypatch.setattr(composition, "_verify_coding_dependencies", lambda root: None)
        app_module = importlib.import_module("app")
        return app_module.build_app()

    # This assertion owns the immutable-image diagnostic, not the host runner's
    # optional ripgrep installation. The ordinary dependency preflight has
    # dedicated semantic tests below.
    monkeypatch.setattr(
        check_cli,
        "build_project_app",
        build_app_without_host_dependency_probe,
    )
    monkeypatch.chdir(project)
    assert main(["check", "--json"]) == 2
    diagnostic = json.loads(capsys.readouterr().out)
    assert diagnostic["error"]["code"] == "PROJECT_CHECK_FAILED"
    assert "no immutable image ID" in diagnostic["error"]["message"]
    assert "environment" not in diagnostic["error"]

    spec = importlib.util.spec_from_file_location(
        "docker_coding_scaffolded_app", project / "app.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    image_id = "sha256:" + ("a" * 64)
    with project_context(project):
        spec.loader.exec_module(module)
        globals_ = module.build_coding_app.__globals__
        monkeypatch.setitem(globals_, "_verify_coding_dependencies", lambda root: None)
        receipt = globals_["CodingImageReceipt"](
            image_identity=DockerImageIdentity(
                reference="docker-coder:test",
                content_digest=image_id,
            ),
            profile_revision="1",
            platform_architecture="amd64",
            dependency_inputs=(),
            trusted_build_context_sha256="sha256:" + ("c" * 64),
        )
        select_backend = globals_["_coding_backend"]
        monkeypatch.setitem(globals_, "read_coding_image_receipt", lambda: receipt)
        monkeypatch.setitem(
            globals_,
            "_coding_backend",
            lambda profile, receipt: select_backend(
                profile, receipt, environ={}, verify_local_image=False
            ),
        )
        app = module.build_app(
            provider=ScriptedModelProvider([]),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )

    environment = app._environment_registry.registrations["coding"]
    assert environment.factory_backed is True
    assert isinstance(environment.factory, DockerCodingEnvironmentFactory)
    primary = app._agents["docker-coder"]
    reviewer = app._agents["docker-coder-reviewer"]
    assert set(reviewer.tools) == set()
    assert "run_check" in primary.tools
    assert "apply_patch" in primary.tools
    assert "run_command" in primary.tools
    assert "exec_command" not in primary.tools
    assert primary.execution_requirements.code_trust == "trusted"
    assert primary.execution_requirements.network_access == "deny_by_default"
    assert primary.tools["run_check"].tool.schema["properties"]["check"]["enum"] == [
        "format",
        "lint",
        "test",
    ]
    assert primary.tools["run_command"].publish_arguments is False
    assert isinstance(primary.tool_policy, StructuredCommandToolPolicy)
    assert primary.tools["run_command"].tool.schema["properties"]["selector"]["enum"] == [
        "focused-test",
        "lint-file",
        "python-version",
    ]
    test_check = primary.tools["run_check"].tool._checks_by_name["test"]
    assert tuple(test_check.command.argv or ()) == (
        "/opt/cayu-project/.venv/bin/pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "tests/test_project.py",
    )

    generated_environment = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2] / "src")
    inherited_pythonpath = generated_environment.get("PYTHONPATH")
    generated_environment["PYTHONPATH"] = (
        source_root
        if inherited_pythonpath is None
        else os.pathsep.join((source_root, inherited_pythonpath))
    )
    generated_environment.pop("CAYU_REQUIRE_CODING_IMAGE", None)
    generated_suite = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "-rs",
            "-o",
            "faulthandler_timeout=60",
        ],
        cwd=project,
        env=generated_environment,
        check=False,
        capture_output=True,
        text=True,
        # This runs the entire generated suite in another interpreter,
        # alongside the outer CI shard.
        timeout=600,
    )
    # The whole suite passes with no built image: only the test that runs a
    # session in the image's container is skipped, and it says why.
    assert generated_suite.returncode == 0, generated_suite.stdout + generated_suite.stderr
    assert "tests/test_application.py::" in generated_suite.stdout
    skipped = [line for line in generated_suite.stdout.splitlines() if line.startswith("SKIPPED")]
    assert len(skipped) == 1, generated_suite.stdout
    assert "tests/test_agent.py" in skipped[0]
    assert "docker-coding-image.json has no immutable image ID" in skipped[0]

    generated_environment["CAYU_REQUIRE_CODING_IMAGE"] = "1"
    required_image = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_agent.py"],
        cwd=project,
        env=generated_environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert required_image.returncode != 0, required_image.stdout + required_image.stderr
    assert "no immutable image ID" in required_image.stdout


def test_generated_docker_builder_uses_one_immutable_input_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert (
        main(
            [
                "new",
                "snapshot-builder",
                "--preset",
                "coding",
                "--execution",
                "docker",
                "--coding-toolchain",
                "python",
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "snapshot-builder"
    build_configuration_path = project / "docker-coding-build.json"
    build_configuration = json.loads(build_configuration_path.read_text(encoding="utf-8"))
    build_configuration.update(
        {
            "base_image": "python@sha256:" + ("b" * 64),
            "uv_version": "0.9.0",
            "debian_snapshot": "20260101T000000Z",
            "debian_suite": "bookworm",
            "git_package": "1:2.39.5-0+deb12u2",
            "ripgrep_package": "13.0.0-4+b2",
        }
    )
    build_configuration_path.write_text(
        json.dumps(build_configuration, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    image_configuration_path = project / "docker-coding-image.json"
    empty_image_configuration = image_configuration_path.read_bytes()
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    original_lock = (project / "uv.lock").read_bytes()
    spec = importlib.util.spec_from_file_location(
        "snapshot_builder_build_coding_image",
        project / "build_coding_image.py",
    )
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    monkeypatch.setattr(builder.shutil, "which", lambda name: "/usr/bin/docker")
    real_subprocess_run = subprocess.run
    built_image_id = "sha256:" + ("a" * 64)
    mutate_during_build = False
    substitute_tag = False
    captured_build_contexts: list[dict[str, bytes]] = []
    generated_environment = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2] / "src")
    inherited_pythonpath = generated_environment.get("PYTHONPATH")
    generated_environment["PYTHONPATH"] = (
        source_root
        if inherited_pythonpath is None
        else os.pathsep.join((source_root, inherited_pythonpath))
    )

    def fake_run(command, **kwargs):
        del kwargs
        nonlocal mutate_during_build, substitute_tag
        argv = tuple(command)
        if argv[1] == "build":
            context = Path(argv[-1])
            assert context != project
            captured_build_contexts.append(
                {
                    path.relative_to(context).as_posix(): path.read_bytes()
                    for path in context.rglob("*")
                    if path.is_file()
                }
            )
            image_id_receipt = Path(argv[argv.index("--iidfile") + 1])
            image_id_receipt.write_text(built_image_id + "\n", encoding="ascii")
            if mutate_during_build:
                (project / "uv.lock").write_bytes(original_lock + b"# changed during build\n")
            return subprocess.CompletedProcess(command, 0)
        if argv[1:3] == ("image", "inspect"):
            if argv[4] == "{{.Architecture}}":
                assert argv[-1] == built_image_id
                return subprocess.CompletedProcess(command, 0, stdout=b"amd64\n")
            assert argv[-1] == build_configuration["image_reference"]
            tagged_image_id = "sha256:" + (("c" if substitute_tag else "a") * 64)
            return subprocess.CompletedProcess(
                command, 0, stdout=(tagged_image_id + "\n").encode("ascii")
            )
        if argv[1] == "run":
            image_argument = argv.index("--entrypoint") + 2
            assert argv[image_argument] == built_image_id
            # Exercise the generated Python probe even when Docker is mocked.
            # An invalid import must not masquerade as a successful image check.
            probe = shlex.split(argv[-1])
            assert probe[-3:-1] == ["/opt/cayu-project/.venv/bin/python", "-c"]
            checked = real_subprocess_run(
                [sys.executable, "-c", probe[-1]],
                env=generated_environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert checked.returncode == 0, checked.stdout + checked.stderr
            return subprocess.CompletedProcess(command, 0)
        raise AssertionError(f"unexpected Docker command: {argv}")

    monkeypatch.setattr(builder.subprocess, "run", fake_run)

    assert builder.main() == 0
    recorded = json.loads(image_configuration_path.read_text(encoding="utf-8"))
    assert recorded["content_digest"] == built_image_id
    recorded_dependencies = {
        item["path"]: item["content_sha256"] for item in recorded["dependency_inputs"]
    }
    assert recorded_dependencies["uv.lock"] == (
        "sha256:" + hashlib.sha256(original_lock).hexdigest()
    )
    # pyproject.toml is recorded by what uv sync installs from, so a pytest
    # marker doesn't make the image stale, but a requires-python change does,
    # and the error names the file and the rebuild command.
    assert {
        item["path"]: item.get("digest_scope", "file") for item in recorded["dependency_inputs"]
    } == {path: "file" for path in builder._BASE_BUILD_CONTEXT_INPUT_LIMITS} | {
        "pyproject.toml": "pyproject_environment"
    }
    image_profile = CodingToolchainProfile(
        profile_id="snapshot-builder",
        revision="1",
        dependency_inputs=tuple(
            CodingDependencyInput.model_validate(item) for item in recorded["dependency_inputs"]
        ),
        rebuild_command="uv run --no-sync python build_coding_image.py",
    )
    original_pyproject = (project / "pyproject.toml").read_bytes()
    assert b'pythonpath = ["."]\n' in original_pyproject
    (project / "pyproject.toml").write_bytes(
        original_pyproject.replace(
            b'pythonpath = ["."]\n',
            b'pythonpath = ["."]\nmarkers = ["docker: needs the local image"]\n',
        )
    )
    verify_local_coding_toolchain_dependencies(image_profile, project)
    (project / "pyproject.toml").write_bytes(
        original_pyproject.replace(b'requires-python = ">=3.11"', b'requires-python = ">=3.12"')
    )
    with pytest.raises(CodingToolchainError) as stale:
        verify_local_coding_toolchain_dependencies(image_profile, project)
    assert "inputs: pyproject.toml); rebuild the toolchain with " in str(stale.value)
    assert str(stale.value).endswith("`uv run --no-sync python build_coding_image.py`.")
    (project / "pyproject.toml").write_bytes(original_pyproject)
    assert captured_build_contexts == [
        {
            path: builder._read_project_input(path, max_bytes=limit)
            for path, limit in builder._BASE_BUILD_CONTEXT_INPUT_LIMITS.items()
        }
    ]
    assert recorded["schema_version"] == "4"
    assert recorded["profile_revision"] == build_configuration["profile_revision"]
    assert {item["path"]: item["max_bytes"] for item in recorded["dependency_inputs"]} == {
        path: min(limit, builder._DEPENDENCY_INPUT_MAX_BYTES)
        for path, limit in builder._BASE_BUILD_CONTEXT_INPUT_LIMITS.items()
    }
    configured_self_test = real_subprocess_run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_coding_composition.py::test_image_build_requires_reviewed_pinned_inputs",
        ],
        cwd=project,
        env=generated_environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert configured_self_test.returncode == 0, (
        configured_self_test.stdout + configured_self_test.stderr
    )

    image_configuration_path.write_bytes(empty_image_configuration)
    substitute_tag = True
    with pytest.raises(RuntimeError, match="tag changed"):
        builder.main()
    assert image_configuration_path.read_bytes() == empty_image_configuration

    image_configuration_path.write_bytes(empty_image_configuration)
    substitute_tag = False
    mutate_during_build = True
    with pytest.raises(RuntimeError, match="changed during the image build"):
        builder.main()
    assert image_configuration_path.read_bytes() == empty_image_configuration
    assert captured_build_contexts[-1]["uv.lock"] == original_lock


def test_generated_docker_builder_snapshots_declared_uv_projects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert (
        main(
            [
                "new",
                "uv-targets",
                "--preset",
                "coding",
                "--execution",
                "docker",
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "uv-targets"
    dockerfile = (project / "Dockerfile.coding").read_bytes()
    assert b"--mount=type=bind,source=.,target=/opt/cayu-build-context,ro" in dockerfile
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    target = project / "targets" / "service"
    target.mkdir(parents=True)
    (target / "pyproject.toml").write_text('[project]\nname = "service"\n', encoding="utf-8")
    (target / "uv.lock").write_text("version = 1\n# service\n", encoding="utf-8")
    build_path = project / "docker-coding-build.json"
    build = json.loads(build_path.read_text(encoding="utf-8"))
    assert build["extra_uv_projects"] == []
    spec = importlib.util.spec_from_file_location(
        "uv_targets_build_coding_image", project / "build_coding_image.py"
    )
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    without_targets = builder._trusted_build_context_snapshot()

    build["extra_uv_projects"] = [{"path": "targets/service", "extras": ["dev"]}]
    build_path.write_text(json.dumps(build, indent=2) + "\n", encoding="utf-8")
    snapshot = builder._trusted_build_context_snapshot()

    assert set(snapshot) - set(without_targets) == {
        "targets/service/pyproject.toml",
        "targets/service/uv.lock",
    }
    assert snapshot["targets/service/uv.lock"] == b"version = 1\n# service\n"
    fingerprint = builder._trusted_build_context_sha256(snapshot)
    (target / "uv.lock").write_text("version = 1\n# changed\n", encoding="utf-8")
    assert (
        builder._trusted_build_context_sha256(builder._trusted_build_context_snapshot())
        != fingerprint
    )
    # The Dockerfile never changes with the declared projects.
    assert (project / "Dockerfile.coding").read_bytes() == dockerfile
    # With the generated Dockerfile every pyproject.toml it installs from is
    # recorded by what uv sync reads; an edited Dockerfile could read more.
    configuration = json.loads(snapshot["docker-coding-build.json"])

    def scopes(context: dict[str, bytes]) -> dict[str, str]:
        return {
            item["path"]: item.get("digest_scope", "file")
            for item in builder._recorded_dependency_inputs(context, configuration)
            if item["path"].endswith("pyproject.toml")
        }

    assert scopes(snapshot) == {
        "pyproject.toml": "pyproject_environment",
        "targets/service/pyproject.toml": "pyproject_environment",
    }
    edited = {**snapshot, "Dockerfile.coding": dockerfile + b"RUN true\n"}
    assert scopes(edited) == {"pyproject.toml": "file", "targets/service/pyproject.toml": "file"}

    (target / "uv.lock").unlink()
    with pytest.raises(RuntimeError, match=r"build input 'targets/service/uv\.lock'"):
        builder._trusted_build_context_snapshot()
    build["extra_build_inputs"] = [{"path": "targets/service/pyproject.toml", "max_bytes": 64}]
    build_path.write_text(json.dumps(build), encoding="utf-8")
    with pytest.raises(RuntimeError, match="declared twice"):
        builder._trusted_build_context_snapshot()


def test_generated_dockerfile_installs_declared_uv_projects_into_opt_targets() -> None:
    from cayu.cli.coding_composition import _DOCKERFILE

    step = _DOCKERFILE.split("--mount=type=bind,source=.,target=/opt/cayu-build-context,ro")[1]
    assert '"/opt/targets/" + os.path.basename(project["path"])' in step
    assert '["uv", "sync", "--frozen", "--no-install-project"]' in step
    assert 'command += ["--extra", extra]' in step
    assert '["--python", "/usr/local/bin/python"]' in step
    assert 'UV_PROJECT_ENVIRONMENT=target + "/.venv"' in step
    assert 'json.load(handle).get("extra_uv_projects", [])' in step


def test_generated_dockerfile_installs_dependencies_as_an_unprivileged_build_user() -> None:
    from cayu.cli.coding_composition import _DOCKERFILE

    root_part, build_part = _DOCKERFILE.split("COPY pyproject.toml uv.lock ./\n")
    # Root installs only system packages and uv; no dependency sync runs as root.
    assert 'python -m pip install --no-cache-dir "uv==${CAYU_UV_VERSION}"' in root_part
    assert "uv sync" not in root_part
    lines = build_part.splitlines()
    install_lines = [line for line in lines if "uv sync" in line or "uv pip install" in line]
    assert install_lines == [
        "as_build_user uv sync --frozen --extra dev --no-install-project",
        "    as_build_user uv pip install --python /opt/cayu-project/.venv/bin/python \\",
    ]
    assert "as_build_user python3 -I - <<'PY'" in build_part
    assert "setpriv --reuid=10001 --regid=10001 --clear-groups --no-new-privs" in build_part
    assert "--shell /usr/sbin/nologin cayu-build" in build_part
    assert "chown -h -R root:root /opt/cayu-project /opt/targets" in build_part
    assert "-exec chmod u-s,g-s {} +" in build_part
    assert "os.kill(-1, signal.SIGKILL)" in build_part
    assert 'echo "files owned by the build user remain" >&2' in build_part
    # One RUN step does it all, so the Dockerfile never depends on declared projects.
    assert build_part.count("\nRUN ") + build_part.startswith("RUN ") == 1


def test_generated_docker_builder_resolves_only_null_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)
    assert (
        main(["new", "pins", "--preset", "coding", "--execution", "docker", "--dir", str(tmp_path)])
        == 0
    )
    project = tmp_path / "pins"
    configuration_path = project / "docker-coding-build.json"
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    # A pin the operator already reviewed must survive resolution.
    configuration["git_package"] = "1:2.39.5-0+deb12u2"
    configuration_path.write_text(json.dumps(configuration), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("pins_builder", project / "build_coding_image.py")
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    monkeypatch.setattr(builder.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[tuple[str, ...]] = []

    def docker_output(docker: str, *arguments: str) -> str:
        calls.append(arguments)
        if arguments[:2] == ("image", "inspect"):
            return json.dumps(["python@sha256:" + "c" * 64])
        if arguments[0] == "run" and "--network" in arguments:
            return "bookworm"
        if arguments[0] == "run":
            assert "madison ripgrep" in arguments[-1]
            # The probe resolves against the same three archives as Dockerfile.coding.
            assert "/archive/debian/" in arguments[-1]
            assert " bookworm-updates main" in arguments[-1]
            assert "/archive/debian-security/" in arguments[-1]
            assert " bookworm-security main" in arguments[-1]
            return "   ripgrep | 13.0.0-4+b2 | https://snapshot.debian.org bookworm/main\n"
        return ""

    monkeypatch.setattr(builder, "_docker_output", docker_output)
    monkeypatch.setattr(
        builder.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "uv 0.9.5\n", ""),
    )

    assert builder.resolve_pins() == 0

    resolved = json.loads(configuration_path.read_text(encoding="utf-8"))
    assert resolved["base_image"] == "python@sha256:" + "c" * 64
    assert resolved["debian_suite"] == "bookworm"
    assert re.fullmatch(r"[0-9]{8}T000000Z", resolved["debian_snapshot"])
    assert resolved["git_package"] == "1:2.39.5-0+deb12u2"
    assert resolved["ripgrep_package"] == "13.0.0-4+b2"
    assert resolved["uv_version"] == "0.9.5"
    assert resolved["cayu_wheel"] is None
    assert ("pull", "--quiet", "python:3.13-slim-bookworm") in calls
    # The result satisfies the builder's own pin validation.
    builder._configuration(configuration_path.read_bytes())


def test_service_preset_rejects_docker_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "new",
                "invalid-docker",
                "--preset",
                "service",
                "--execution",
                "docker",
                "--dir",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert not (tmp_path / "invalid-docker").exists()
    assert "execution" in capsys.readouterr().err


def test_agent_preset_docker_execution_scaffolds_a_hardened_sandbox(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "sandboxed", "--execution", "docker", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "sandboxed"

    for relative in (
        "environments/sandbox.py",
        "sandbox_image.py",
        "docker-sandbox.json",
        "tests/conftest.py",
        "tests/test_sandbox_live.py",
    ):
        assert (project / relative).is_file(), relative
    assert json.loads((project / "docker-sandbox.json").read_text())["image"] is None
    sandbox = (project / "environments/sandbox.py").read_text(encoding="utf-8")
    # The sandbox composes Cayu's hardened Docker factory instead of reimplementing it.
    assert "DockerCodingEnvironmentFactory(" in sandbox
    assert "git_baseline=False" in sandbox
    assert "DockerRunner" not in sandbox
    assert "build_sandbox_factory(" in (project / "app.py").read_text(encoding="utf-8")
    instructions = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Docker sandbox" in instructions
    assert "recover_incomplete_session" in instructions
    assert check_declared_scaffold_source(project) == ()

    with project_context(project):
        app_module = importlib.import_module("app")
        sandbox_module = importlib.import_module("environments.sandbox")
        app = app_module.build_app(
            provider=ScriptedModelProvider(
                [
                    ModelStreamEvent.text_delta("Sandboxed result."),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        environment = app.describe().environments[0]
        assert environment.name == "sandbox"
        # Unpinned image: a plain environment without a runner, so sandboxed
        # tools fail closed.
        assert environment.is_default and not environment.factory_backed
        assert environment.runner is None
        outcome = asyncio.run(
            run_to_completion(
                app,
                RunRequest(agent_name="sandboxed", messages=[Message.text("user", "Hi")]),
            )
        )
        assert outcome.ok
        assert sandbox_module.START_CONTAINERS is True


def test_pinned_sandbox_registers_the_docker_factory_without_git(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "pinned", "--execution", "docker", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "pinned"
    configuration = json.loads((project / "docker-sandbox.json").read_text())
    configuration["image"] = "python@sha256:" + "a" * 64
    configuration["platform_architecture"] = "arm64"
    (project / "docker-sandbox.json").write_text(json.dumps(configuration))

    with project_context(project):
        app_module = importlib.import_module("app")
        app = app_module.build_app(
            provider=ScriptedModelProvider([]),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        factory = app._environment_registry.registrations["sandbox"].factory

    assert isinstance(factory, DockerCodingEnvironmentFactory)
    assert factory.git_baseline is False
    assert factory.deferred_materialization is True
    assert factory.warm_spares == 1
    assert "git" not in factory.required_executables
    assert factory.toolchain_profile.platform_architecture == "arm64"
    assert app.describe().environments[0].factory_backed


def test_scaffold_check_reports_a_missing_sandbox_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "sandboxed", "--execution", "docker", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "sandboxed"
    (project / "sandbox_image.py").unlink()

    findings = check_declared_scaffold_source(project)

    assert any(
        finding.code == "SCAFFOLD_PLAN_DRIFT" and finding.path == "sandbox_image.py"
        for finding in findings
    )


def test_coding_toolchain_requires_docker_execution(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert (
        main(
            [
                "new",
                "invalid-toolchain",
                "--preset",
                "coding",
                "--coding-toolchain",
                "python",
                "--dir",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert not (tmp_path / "invalid-toolchain").exists()
    assert "requires --execution docker" in capsys.readouterr().err


def test_cayu_new_coding_rejects_unsupported_local_workspace_before_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unsupported() -> None:
        raise RuntimeError(
            "LocalWorkspace requires POSIX descriptor-relative filesystem primitives."
        )

    monkeypatch.setattr(
        LocalWorkspace,
        "require_path_operations_supported",
        staticmethod(unsupported),
    )

    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 1

    assert not (tmp_path / "coder").exists()
    assert "requires POSIX descriptor-relative filesystem primitives" in capsys.readouterr().err


@pytest.mark.skipif(os.name != "nt", reason="requires native Windows capability evidence")
def test_cayu_new_coding_rejects_native_windows_workspace_before_creation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "coder", "--preset", "coding", "--dir", str(tmp_path)]) == 1

    assert not (tmp_path / "coder").exists()
    assert "requires POSIX descriptor-relative filesystem primitives" in capsys.readouterr().err


def test_cayu_new_coding_rejects_missing_dependencies(
    tmp_path: Path,
    capsys,
    monkeypatch,
) -> None:
    from cayu.cli import scaffold

    real_which = scaffold.shutil.which
    monkeypatch.setattr(
        scaffold.shutil,
        "which",
        lambda command: None if command == "rg" else real_which(command),
    )
    assert main(["new", "missing-rg", "--preset", "coding", "--dir", str(tmp_path)]) == 1
    assert not (tmp_path / "missing-rg").exists()
    assert "requires these commands on PATH: rg" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "unsupported_flag"),
    [
        ("git", "--force"),
        ("git", "ls-files"),
        ("git", "--cached"),
        ("git", "--numstat"),
        ("rg", "--files-with-matches"),
        ("rg", "--count-matches"),
        ("rg", "--glob"),
        ("rg", "--iglob"),
        ("rg", "--ignore-case"),
    ],
)
def test_cayu_new_coding_rejects_incompatible_runtime_command_dialects(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    unsupported_flag: str,
) -> None:
    from cayu.cli import scaffold
    from cayu.cli._bounded_command import BoundedCommandResult

    _install_hermetic_coding_preflight(monkeypatch)

    def incompatible(argv, **kwargs):
        if Path(argv[0]).name == command and unsupported_flag in argv:
            return BoundedCommandResult(
                returncode=7,
                output=b"",
                output_truncated=False,
            )
        return _compatible_coding_probe_result()

    monkeypatch.setattr(scaffold, "run_bounded_command", incompatible)
    project_name = f"incompatible-{command}-{unsupported_flag.removeprefix('--')}"
    assert (
        main(
            [
                "new",
                project_name,
                "--preset",
                "coding",
                "--dir",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert not (tmp_path / project_name).exists()
    assert f"{command} failed with exit code 7" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "semantic_argument"),
    [
        ("git", "status"),
        ("rg", "--files"),
    ],
)
def test_cayu_new_coding_rejects_false_success_dependency_shims(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    semantic_argument: str,
) -> None:
    from cayu.cli import scaffold
    from cayu.cli._bounded_command import BoundedCommandResult

    _install_hermetic_coding_preflight(monkeypatch)

    def false_success(argv, **kwargs):
        if Path(argv[0]).name == command and semantic_argument in argv:
            return BoundedCommandResult(
                returncode=0,
                output=b"",
                output_truncated=False,
            )
        return _compatible_coding_probe_result()

    monkeypatch.setattr(scaffold, "run_bounded_command", false_success)
    project_name = f"false-success-{command}"
    assert (
        main(
            [
                "new",
                project_name,
                "--preset",
                "coding",
                "--dir",
                str(tmp_path),
            ]
        )
        == 1
    )
    assert not (tmp_path / project_name).exists()
    assert f"{command} semantic probe failed" in capsys.readouterr().err


@pytest.mark.parametrize("execution", ["none", "docker"])
def test_cayu_new_coding_does_not_start_automatic_git_maintenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
) -> None:
    from cayu.cli import scaffold

    _bypass_coding_dependency_preflight(monkeypatch)
    trace = tmp_path / "git-trace.jsonl"
    original_environment = scaffold._sanitized_scaffold_git_environment

    def traced_environment(*, cwd: Path) -> dict[str, str]:
        environment = original_environment(cwd=cwd)
        environment["GIT_TRACE2_EVENT"] = str(trace)
        return environment

    monkeypatch.setattr(scaffold, "_sanitized_scaffold_git_environment", traced_environment)
    result = main(
        [
            "new",
            "quiet-coder",
            "--preset",
            "coding",
            "--execution",
            execution,
            "--dir",
            str(tmp_path),
        ]
    )

    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert any(event["event"] == "cmd_name" and event.get("name") == "commit" for event in events)
    # Observe real Git children, rather than depending on repack timing or Git's
    # version-specific threshold for deleting the objects publication is sealing.
    maintenance = [
        event
        for event in events
        if event["event"] == "child_start"
        and {"maintenance", "gc"}.intersection(event.get("argv", []))
    ]
    assert maintenance == []
    assert result == 0
    assert (tmp_path / "quiet-coder" / ".git" / "HEAD").is_file()


def test_cayu_new_coding_confines_git_authority_and_ignores_global_hooks(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    _bypass_coding_dependency_preflight(monkeypatch)

    canary = tmp_path / "canary"
    canary.mkdir()
    setup_hooks = tmp_path / "setup-hooks"
    setup_hooks.mkdir()
    git = scaffold.shutil.which("git")
    assert git is not None
    setup_environment = scaffold._sanitized_scaffold_git_environment(cwd=canary)
    scaffold._run_scaffold_command(
        scaffold._safe_git_argv(
            git,
            "init",
            "-b",
            "main",
            f"--template={setup_hooks}",
            hooks_dir=setup_hooks,
        ),
        cwd=canary,
        env=setup_environment,
    )
    (canary / "owned.txt").write_text("unchanged\n", encoding="utf-8")
    scaffold._run_scaffold_command(
        scaffold._safe_git_argv(git, "add", "--", ".", hooks_dir=setup_hooks),
        cwd=canary,
        env=setup_environment,
    )
    scaffold._run_scaffold_command(
        scaffold._safe_git_argv(
            git,
            "-c",
            "user.name=Cayu Test",
            "-c",
            "user.email=test@cayu.local",
            "commit",
            "-m",
            "canary",
            hooks_dir=setup_hooks,
        ),
        cwd=canary,
        env=setup_environment,
    )
    ambient_index = tmp_path / "ambient-index"
    ambient_index.write_bytes((canary / ".git" / "index").read_bytes())
    before = ambient_index.read_bytes()

    fake_home = tmp_path / "home"
    hooks = fake_home / "hooks"
    hooks.mkdir(parents=True)
    global_git = fake_home / ".config" / "git"
    global_git.mkdir(parents=True)
    (global_git / "ignore").write_text("*.py\n", encoding="utf-8")
    (global_git / "attributes").write_text("*.md binary\n", encoding="utf-8")
    hook_marker = tmp_path / "ambient-hook-ran"
    hook = hooks / "pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {hook_marker}\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    (fake_home / ".gitconfig").write_text(
        f"[core]\n\thooksPath = {hooks}\n[commit]\n\tgpgSign = true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("GIT_DIR", str(canary / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(canary))
    monkeypatch.setenv("GIT_INDEX_FILE", str(ambient_index))

    assert main(["new", "safe-coder", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    assert ambient_index.read_bytes() == before
    assert not hook_marker.exists()
    project = tmp_path / "safe-coder"
    assert (project / ".git").is_dir()
    tracked_output = scaffold._run_scaffold_command(
        scaffold._safe_git_argv(
            git,
            "ls-files",
            "--cached",
            "-z",
            "--",
            hooks_dir=setup_hooks,
        ),
        cwd=project,
        env=scaffold._sanitized_scaffold_git_environment(cwd=project),
    )
    assert {path for path in tracked_output.split("\0") if path} == set(
        scaffold.project_files("safe-coder", preset="coding")
    )
    assert "Scaffolded" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX sticky-directory modes")
def test_cayu_new_coding_rejects_nonsticky_shared_parent(
    tmp_path: Path,
    capsys,
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)

    assert main(["new", "unsafe-coder", "--preset", "coding", "--dir", str(shared)]) == 1
    assert not (shared / "unsafe-coder").exists()
    assert "group/world-writable unless it is sticky" in capsys.readouterr().err


def test_scaffold_parent_mode_does_not_apply_posix_bits_on_windows() -> None:
    from cayu.cli import scaffold

    assert scaffold._unsafe_shared_scaffold_parent_mode(0o777, platform="posix") is True
    assert scaffold._unsafe_shared_scaffold_parent_mode(0o1777, platform="posix") is False
    assert scaffold._unsafe_shared_scaffold_parent_mode(0o777, platform="nt") is False


def test_scaffold_parent_allows_group_write_only_for_a_private_group() -> None:
    from cayu.cli import scaffold

    unsafe = scaffold._unsafe_shared_scaffold_parent_mode
    # umask 002 home directories: group-writable, group is the user's own.
    assert unsafe(0o775, platform="posix", group_is_private=True) is False
    assert unsafe(0o775, platform="posix", group_is_private=False) is True
    # World-writable is never made safe by the group.
    assert unsafe(0o777, platform="posix", group_is_private=True) is True
    assert unsafe(0o755, platform="posix", group_is_private=False) is False


@pytest.mark.skipif(os.name == "nt", reason="POSIX users and groups")
@pytest.mark.parametrize(
    ("owner", "gid", "group_name", "members", "primary_users", "private"),
    [
        ("self", 4242, "alice", [], [], True),
        ("self", 4242, "alice", ["alice"], [], True),
        ("self", 4242, "alice", ["bob"], [], False),
        # gr_mem lists supplementary members only; a primary-group user shares it too.
        ("self", 4242, "alice", [], ["bob"], False),
        ("self", 4242, "developers", [], [], False),
        ("self", 5000, "alice", [], [], False),
        ("other", 4242, "alice", [], [], False),
        # macOS: the primary group is the shared `staff`, never a private group.
        ("self", 20, "staff", [], ["carol"], False),
    ],
)
def test_owned_private_group_requires_owner_primary_and_no_other_members(
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
    gid: int,
    group_name: str,
    members: list[str],
    primary_users: list[str],
    private: bool,
) -> None:
    import grp
    import pwd
    import types

    from cayu.cli import scaffold

    uid = os.geteuid()
    user_gid = 20 if group_name == "staff" else 4242
    monkeypatch.setattr(
        pwd, "getpwuid", lambda _uid: types.SimpleNamespace(pw_name="alice", pw_gid=user_gid)
    )
    monkeypatch.setattr(
        pwd,
        "getpwall",
        lambda: [
            types.SimpleNamespace(pw_name="alice", pw_uid=uid, pw_gid=user_gid),
            *(
                types.SimpleNamespace(pw_name=name, pw_uid=uid + 1 + index, pw_gid=gid)
                for index, name in enumerate(primary_users)
            ),
        ],
    )
    monkeypatch.setattr(
        grp,
        "getgrgid",
        lambda _gid: types.SimpleNamespace(gr_name=group_name, gr_mem=members),
    )
    parent_stat = types.SimpleNamespace(st_uid=uid if owner == "self" else uid + 1, st_gid=gid)

    assert scaffold._owned_private_group(parent_stat) is private


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX group-write modes")
def test_cayu_new_accepts_a_private_group_writable_parent(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    parent = tmp_path / "home"
    parent.mkdir()
    parent.chmod(0o775)
    monkeypatch.setattr(scaffold, "_owned_private_group", lambda _stat: True)

    assert main(["new", "umask-project", "--dir", str(parent)]) == 0
    assert (parent / "umask-project" / "app.py").is_file()
    capsys.readouterr()

    monkeypatch.setattr(scaffold, "_owned_private_group", lambda _stat: False)
    assert main(["new", "shared-project", "--dir", str(parent)]) == 1
    assert not (parent / "shared-project").exists()
    assert "private group" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX group-write modes")
@pytest.mark.parametrize(("mode", "consulted"), [(0o755, False), (0o1775, False), (0o775, True)])
def test_cayu_new_reads_the_user_database_only_when_group_write_decides(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
    mode: int,
    consulted: bool,
) -> None:
    from cayu.cli import scaffold

    parent = tmp_path / "home"
    parent.mkdir()
    parent.chmod(mode)
    calls: list[object] = []

    def owned_private_group(parent_stat: object) -> bool:
        calls.append(parent_stat)
        return True

    monkeypatch.setattr(scaffold, "_owned_private_group", owned_private_group)

    assert main(["new", "probe", "--dir", str(parent)]) == 0
    capsys.readouterr()
    assert bool(calls) is consulted


def test_cayu_new_coding_removes_generated_files_after_git_failure(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    _bypass_coding_dependency_preflight(monkeypatch)

    original = scaffold._run_scaffold_command

    def fail_target_commit(argv, *, cwd, env=None, allowed_exit_codes=frozenset({0})):
        if cwd.name.startswith(".cayu-tree-stage-") and "commit" in argv:
            raise scaffold._ScaffoldCommandError("forced commit failure")
        return original(
            argv,
            cwd=cwd,
            env=env,
            allowed_exit_codes=allowed_exit_codes,
        )

    monkeypatch.setattr(scaffold, "_run_scaffold_command", fail_target_commit)
    assert main(["new", "broken-coder", "--preset", "coding", "--dir", str(tmp_path)]) == 1
    assert not (tmp_path / "broken-coder").exists()
    assert "forced commit failure" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX process-signal delivery")
def test_scaffold_git_signal_is_not_masked_by_post_command_identity_failure(
    tmp_path: Path,
) -> None:
    working_directory = tmp_path / "stage"
    working_directory.mkdir()
    repository_root = Path(__file__).resolve().parents[2]
    script = f"""
import os
import signal
from pathlib import Path
from cayu.cli import scaffold

working_directory = Path({str(working_directory)!r})
checks = 0

def assert_unchanged():
    global checks
    checks += 1
    if checks > 1:
        raise OSError("secondary identity failure")

def interrupt_command(*args, **kwargs):
    del args, kwargs
    os.kill(os.getpid(), signal.SIGINT)
    raise SystemExit(91)

scaffold._run_scaffold_command = interrupt_command
identity = scaffold._scaffold_directory_identity(working_directory)
try:
    scaffold._run_scaffold_git_command(
        ["git", "status"],
        cwd=working_directory,
        env={{}},
        expected_directory_identity=identity,
        assert_directory_unchanged=assert_unchanged,
    )
except KeyboardInterrupt:
    if checks != 1:
        raise SystemExit(77)
    raise SystemExit(75)
raise SystemExit(76)
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository_root,
        env={**os.environ, "PYTHONPATH": str(repository_root / "src")},
        check=False,
    )

    assert completed.returncode == 75


def test_cayu_new_coding_preserves_preexisting_empty_target_after_git_failure(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    _bypass_coding_dependency_preflight(monkeypatch)

    target = tmp_path / "existing-coder"
    target.mkdir(mode=0o700)
    before = target.stat()
    original = scaffold._run_scaffold_command

    def fail_target_commit(argv, *, cwd, env=None, allowed_exit_codes=frozenset({0})):
        if cwd.name.startswith(".cayu-tree-stage-") and "commit" in argv:
            raise scaffold._ScaffoldCommandError("forced commit failure")
        return original(
            argv,
            cwd=cwd,
            env=env,
            allowed_exit_codes=allowed_exit_codes,
        )

    monkeypatch.setattr(scaffold, "_run_scaffold_command", fail_target_commit)
    assert main(["new", target.name, "--preset", "coding", "--dir", str(tmp_path)]) == 1
    after = target.stat()
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
    assert after.st_mode == before.st_mode
    assert list(target.iterdir()) == []
    assert "forced commit failure" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX symlink semantics")
def test_cayu_new_coding_cleanup_does_not_follow_replaced_generated_directory(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    _bypass_coding_dependency_preflight(monkeypatch)

    outside = tmp_path / "outside"
    outside.mkdir()
    canary = outside / "reviewer.py"
    canary.write_text("outside-owned\n", encoding="utf-8")
    original = scaffold._run_scaffold_command

    def replace_agents_then_fail(argv, *, cwd, env=None, allowed_exit_codes=frozenset({0})):
        if cwd.name.startswith(".cayu-tree-stage-") and "commit" in argv:
            shutil.rmtree(cwd / "agents")
            (cwd / "agents").symlink_to(outside, target_is_directory=True)
            raise scaffold._ScaffoldCommandError("forced commit failure")
        return original(
            argv,
            cwd=cwd,
            env=env,
            allowed_exit_codes=allowed_exit_codes,
        )

    monkeypatch.setattr(scaffold, "_run_scaffold_command", replace_agents_then_fail)
    assert main(["new", "symlink-coder", "--preset", "coding", "--dir", str(tmp_path)]) == 1
    assert canary.read_text(encoding="utf-8") == "outside-owned\n"
    assert not (tmp_path / "symlink-coder").exists()
    assert "forced commit failure" in capsys.readouterr().err


def test_cayu_new_coding_does_not_clean_replacement_target(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bypass_coding_dependency_preflight(monkeypatch)

    target = tmp_path / "replaced-coder"
    replacement_canary = "replacement-owned\n"
    from cayu.cli import _guarded_tree_publication as publication

    original = publication._publication_fault

    def replace_before_publish(phase: str) -> None:
        if phase != "stage_created":
            original(phase)
            return
        target.mkdir()
        (target / ".git").mkdir()
        (target / ".git" / "replacement-owned").write_text(
            replacement_canary,
            encoding="utf-8",
        )
        (target / "pyproject.toml").write_text(replacement_canary, encoding="utf-8")
        (target / "owned.txt").write_text(replacement_canary, encoding="utf-8")

    monkeypatch.setattr(publication, "_publication_fault", replace_before_publish)
    assert main(["new", target.name, "--preset", "coding", "--dir", str(tmp_path)]) == 1
    assert (target / "pyproject.toml").read_text(encoding="utf-8") == replacement_canary
    assert (target / "owned.txt").read_text(encoding="utf-8") == replacement_canary
    assert (target / ".git" / "replacement-owned").read_text(encoding="utf-8") == (
        replacement_canary
    )
    assert "destination appeared" in capsys.readouterr().err


def test_cayu_new_does_not_adopt_concurrent_empty_target(
    tmp_path: Path,
    capsys,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "concurrent-empty"
    from cayu.cli import _guarded_tree_publication as publication

    original = publication._publication_fault
    replacement_identity: tuple[int, int] | None = None

    def create_empty_target_after_admission(phase: str) -> None:
        nonlocal replacement_identity
        if phase != "stage_created":
            original(phase)
            return
        target.mkdir()
        value = target.stat(follow_symlinks=False)
        replacement_identity = (value.st_dev, value.st_ino)

    monkeypatch.setattr(
        publication,
        "_publication_fault",
        create_empty_target_after_admission,
    )

    assert main(["new", target.name, "--dir", str(tmp_path), "--json"]) == 1

    current = target.stat(follow_symlinks=False)
    assert replacement_identity is not None
    assert (current.st_dev, current.st_ino) == replacement_identity
    assert list(target.iterdir()) == []
    assert "destination appeared" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("failure", "detail"),
    [
        ("start", "could not start"),
        ("timeout", "timed out"),
        ("read", "output could not be read"),
    ],
)
def test_scaffold_command_probe_bounds_start_and_timeout_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    detail: str,
) -> None:
    from cayu.cli import scaffold

    def fail(*args, **kwargs):
        del args, kwargs
        if failure == "start":
            raise scaffold.BoundedCommandStartError
        if failure == "timeout":
            raise scaffold.BoundedCommandTimeoutError
        raise scaffold.BoundedCommandReadError

    monkeypatch.setattr(scaffold, "run_bounded_command", fail)
    with pytest.raises(scaffold._ScaffoldCommandError, match=detail):
        scaffold._run_scaffold_command(["rg", "--version"], cwd=tmp_path)


def test_scaffold_command_probe_reports_incompatible_exit_without_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold
    from cayu.cli._bounded_command import BoundedCommandResult

    canary = "PRIVATE_COMMAND_OUTPUT"

    def incompatible(argv, **kwargs):
        del argv, kwargs
        return BoundedCommandResult(
            returncode=9,
            output=canary.encode(),
            output_truncated=False,
        )

    monkeypatch.setattr(scaffold, "run_bounded_command", incompatible)
    with pytest.raises(scaffold._ScaffoldCommandError) as raised:
        scaffold._run_scaffold_command(["rg", "--version"], cwd=tmp_path)
    assert "exit code 9" in str(raised.value)
    assert canary not in str(raised.value)


def test_cayu_new_service_emits_the_supported_secure_product_shell(
    tmp_path: Path,
    capsys,
) -> None:
    assert main(["new", "myservice", "--preset", "service", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myservice"
    _assert_generated_configuration_boundary(project)
    # Use the generated project's formatter configuration, not the repository's.
    formatted = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", "configuration/settings.py"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert formatted.returncode == 0, formatted.stdout + formatted.stderr

    for filename in (
        "service.py",
        "tests/test_public_service_security.py",
    ):
        assert (project / filename).is_file()
    # The product operation store is Cayu's, selected with the other stores.
    assert not (project / "product_store.py").exists()
    pyproject = (project / "pyproject.toml").read_text(encoding="utf-8")
    assert f'dependencies = ["cayu[otel,postgres,server]=={cayu_version}"]' in pyproject
    assert 'dev = ["pytest", "ruff>=0.15.15,<0.16"]' in pyproject
    assert 'service_factory = "service:build_service"' in pyproject
    assert 'factory = "app:build_app"' in pyproject
    assert "[tool.cayu.serve]" not in pyproject

    service_source = (project / "service.py").read_text(encoding="utf-8")
    settings_source = (project / "configuration/settings.py").read_text(encoding="utf-8")
    storage_source = (project / "configuration/storage.py").read_text(encoding="utf-8")
    assert "create_agent_service(" in service_source
    assert "execution_timeout_s=3600" in service_source
    assert "product_operations=True" in service_source
    assert "from product_store" not in service_source
    assert "product_operations=build_product" in storage_source
    assert "open_application_stores(" in storage_source
    assert "AuthenticatedProductAccess" in service_source
    assert "AuthenticatedAccess" in service_source
    assert "PlaceholderOperatorAccess" in service_source
    assert "ProductPrincipal" in service_source
    assert "ProjectControlPlaneContext" in service_source
    assert "project_context: ProjectControlPlaneContext | None = None" in service_source
    assert "project_context=project_context" in service_source
    assert "PRODUCT_AUTH_TOKENS_JSON" in settings_source
    assert "CAYU_OPERATOR_BEARER_TOKEN" in settings_source
    assert "configured_product_auth_tokens_json()" in service_source
    assert "configured_operator_bearer_token()" in service_source
    assert "@app." not in service_source
    assert "create_agent_service(" in service_source

    security_test = (project / "tests/test_public_service_security.py").read_text(encoding="utf-8")
    assert "resolve_execution_profile_identity" in security_test
    for phrase in (
        "anonymous",
        "cross_tenant",
        "idempotency",
        "control_plane",
        "redact",
        "background",
        "oversized",
        "profiled_session_identity",
        "AdmitInvocationCommand",
        "apply_invocation_lifecycle_command",
    ):
        assert phrase in security_test

    readme = (project / "README.md").read_text(encoding="utf-8")
    agents = (project / "AGENTS.md").read_text(encoding="utf-8")
    for guidance in (readme, agents):
        assert "cayu check --deploy --fail-on warning --json" in guidance
        assert "pytest -q tests/test_public_service_security.py" in guidance
        assert "customer" in guidance
        assert "Developer dashboard" in guidance
        assert "tenant-qualified" in guidance
        assert "arbitrary ASGI" in guidance
    assert "TLS-terminating" in readme
    assert "Never send either bearer token" in readme
    assert "at most 1 MiB of encoded JSON" in readme
    assert "private, no-store" in readme

    output = capsys.readouterr().out
    # The closing output gives the check a fresh checkout passes without settings.
    assert "  uv run --no-sync cayu check --fail-on warning --json\n" in output
    assert "--deploy" not in output
    assert "PRODUCT_AUTH_TOKENS_JSON" not in output
    assert "pytest -q tests/test_public_service_security.py" in output
    assert "Product API: http://127.0.0.1:8000/api/operations" in output
    assert "Developer dashboard: http://127.0.0.1:8000/cayu/" in output
    assert re.search(r"control[- ]plane", output, re.IGNORECASE) is None


def test_scaffolded_service_replacement_recovery_uses_profiled_admission(
    tmp_path: Path,
) -> None:
    assert main(["new", "myservice", "--preset", "service", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myservice"
    environment = os.environ.copy()
    for name in ("CAYU_PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        environment.pop(name, None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import runpy, tempfile; from pathlib import Path; "
                "tests = runpy.run_path('tests/test_public_service_security.py'); "
                "context = tempfile.TemporaryDirectory(prefix='cayu-scaffold-profile-'); "
                "tests['test_replacement_worker_continues_same_durable_session']"
                "(Path(context.name)); context.cleanup()"
            ),
        ],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_documented_service_check(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    settings: dict[str, str],
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    """Run a fresh service project's documented check as written, with *settings*."""

    from cayu.cli.scaffold_plan import normalize_application_plan

    assert main(["new", "fresh", "--preset", "service", "--dir", str(tmp_path)]) == 0
    receipt = capsys.readouterr().out
    project = tmp_path / "fresh"
    plan = normalize_application_plan(name="fresh", agent_name="fresh", preset="service")
    documented = plan.check_command() + " --json"
    assert f"  {documented}\n" in receipt
    readme = (project / "README.md").read_text(encoding="utf-8")
    agents = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert f"\n{documented}\n" in readme.split("## Setup and prove the project", 1)[1]
    assert f"`{documented}`" in agents

    # `uv run --no-sync` uses the project's .venv; this one is the test's own
    # environment, which has this Cayu installed.
    (project / ".venv").symlink_to(sys.prefix, target_is_directory=True)
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in {"PRODUCT_AUTH_TOKENS_JSON", "CAYU_OPERATOR_BEARER_TOKEN"}
        and not name.startswith(("CAYU_", "UV_", "VIRTUAL_ENV"))
    }
    environment.update(settings)
    result = subprocess.run(
        shlex.split(documented),
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    return result, json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv on PATH")
@pytest.mark.skipif(sys.prefix == sys.base_prefix, reason="needs a virtual environment")
def test_fresh_service_project_passes_its_documented_check_as_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check README, AGENTS.md and `cayu new` give passes with no settings."""

    result, report = _run_documented_service_check(tmp_path, capsys, {})
    assert result.returncode == 0, result.stdout + result.stderr
    assert {item["severity"] for item in report["diagnostics"]} <= {"info"}
    assert {item["parameters"]["reason"] for item in report["diagnostics"]} == {"unset"}


_VALID_PRODUCT_TOKENS = '{"customer-token":{"tenant_id":"tenant-a","subject_id":"alice"}}'


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv on PATH")
@pytest.mark.skipif(sys.prefix == sys.base_prefix, reason="needs a virtual environment")
@pytest.mark.parametrize(
    ("settings", "code", "setting", "reason"),
    [
        (
            {"PRODUCT_AUTH_TOKENS_JSON": "{not-json-secret"},
            "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
            "PRODUCT_AUTH_TOKENS_JSON",
            "malformed",
        ),
        (
            {
                "PRODUCT_AUTH_TOKENS_JSON": _VALID_PRODUCT_TOKENS,
                "CAYU_OPERATOR_BEARER_TOKEN": "øperator-secret",
            },
            "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
            "CAYU_OPERATOR_BEARER_TOKEN",
            "malformed",
        ),
        (
            {
                "PRODUCT_AUTH_TOKENS_JSON": _VALID_PRODUCT_TOKENS,
                "CAYU_OPERATOR_BEARER_TOKEN": "customer-token",
            },
            "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
            "CAYU_OPERATOR_BEARER_TOKEN",
            "reused",
        ),
    ],
    ids=["malformed-product-tokens", "malformed-operator-token", "reused-operator-token"],
)
def test_fresh_service_documented_check_fails_on_a_malformed_or_reused_setting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    settings: dict[str, str],
    code: str,
    setting: str,
    reason: str,
) -> None:
    """A setting that is present but wrong fails the documented check, not just deploy."""

    result, report = _run_documented_service_check(tmp_path, capsys, settings)
    assert result.returncode == 1, result.stdout + result.stderr
    findings = {item["code"]: item for item in report["diagnostics"]}
    finding = findings[code]
    assert finding["severity"] == "error"
    assert finding["parameters"]["reason"] == reason
    assert finding["parameters"]["settings"] == [setting]
    assert setting in finding["message"]
    for value in settings.values():
        assert value not in result.stdout + result.stderr


def test_scaffolded_service_deploy_check_fails_closed_then_accepts_configured_auth(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    def assert_local_check_names(code: str, setting: str, reason: str) -> None:
        # A present but wrong setting fails the plain check too, naming the setting
        # and the reason but never the value.
        assert main(["check", "--fail-on", "warning", "--json"]) == 1
        output = capsys.readouterr().out
        local = json.loads(output)
        finding = next(item for item in local["diagnostics"] if item["code"] == code)
        assert finding["severity"] == "error"
        assert finding["parameters"]["reason"] == reason
        assert setting in finding["message"]
        assert os.environ[setting] not in output

    assert main(["new", "service", "--preset", "service", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "service"
    capsys.readouterr()
    monkeypatch.chdir(project)
    monkeypatch.delenv("PRODUCT_AUTH_TOKENS_JSON", raising=False)
    monkeypatch.delenv("CAYU_OPERATOR_BEARER_TOKEN", raising=False)

    assert main(["check", "--deploy", "--json"]) == 1
    unsafe = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in unsafe["diagnostics"]] == [
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
    ]
    # The deploy finding names exactly the settings to provide.
    named = {
        item["code"]: (item["severity"], item["parameters"]["settings"], item["hint"])
        for item in unsafe["diagnostics"]
    }
    for code, setting in (
        ("PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE", "CAYU_OPERATOR_BEARER_TOKEN"),
        ("PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE", "PRODUCT_AUTH_TOKENS_JSON"),
    ):
        severity, settings, hint = named[code]
        assert (severity, settings) == ("error", [setting])
        assert hint.startswith(f"Set {setting} ")

    # Outside --deploy the same missing settings are information, not a failure.
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    local = json.loads(capsys.readouterr().out)
    assert {(item["code"], item["severity"]) for item in local["diagnostics"]} == {
        ("PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE", "info"),
        ("PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE", "info"),
    }

    monkeypatch.setenv("PRODUCT_AUTH_TOKENS_JSON", '{"customer-token":null}')
    monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "operator-token")
    assert main(["check", "--deploy", "--json"]) == 1
    invalid_principal = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in invalid_principal["diagnostics"]] == [
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE"
    ]
    assert_local_check_names(
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE", "PRODUCT_AUTH_TOKENS_JSON", "malformed"
    )

    monkeypatch.setenv(
        "PRODUCT_AUTH_TOKENS_JSON",
        json.dumps({"tøk": {"tenant_id": "tenant-a", "subject_id": "alice"}}),
    )
    assert main(["check", "--deploy", "--json"]) == 1
    invalid_product_token = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in invalid_product_token["diagnostics"]] == [
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE"
    ]
    assert_local_check_names(
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE", "PRODUCT_AUTH_TOKENS_JSON", "malformed"
    )

    monkeypatch.setenv(
        "PRODUCT_AUTH_TOKENS_JSON",
        '{"customer-token":{"tenant_id":"tenant-a","subject_id":"alice"}}',
    )
    monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "øperator-token")
    assert main(["check", "--deploy", "--json"]) == 1
    invalid_operator_token = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in invalid_operator_token["diagnostics"]] == [
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE"
    ]
    assert_local_check_names(
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE", "CAYU_OPERATOR_BEARER_TOKEN", "malformed"
    )

    monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "customer-token")
    assert main(["check", "--deploy", "--json"]) == 1
    overlapping = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in overlapping["diagnostics"]] == [
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE"
    ]
    assert overlapping["diagnostics"][0]["parameters"]["reason"] == "reused"
    assert_local_check_names(
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE", "CAYU_OPERATOR_BEARER_TOKEN", "reused"
    )

    monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "operator-token")
    assert main(["check", "--deploy", "--fail-on", "warning", "--json"]) == 0
    supported = json.loads(capsys.readouterr().out)
    assert supported["diagnostics"] == []
    assert supported["service_evidence"]["configuration"] == "supported"


def test_scaffold_subscription_mode_selects_a_compatible_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert (
        main(
            [
                "new",
                "myproj",
                "--dir",
                str(tmp_path),
                "--provider",
                "openai-subscription",
            ]
        )
        == 0
    )
    project = tmp_path / "myproj"
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("Subscription result."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ],
        name="openai_subscription",
    )
    monkeypatch.setattr("cayu.providers.OpenAISubscriptionProvider", lambda: provider)

    spec = importlib.util.spec_from_file_location("subscription_scaffold_app", project / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        app = module.build_app(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        outcome = asyncio.run(
            run_to_completion(
                app,
                RunRequest(
                    agent_name="myproj",
                    messages=[Message.text("user", "Test with my subscription")],
                ),
            )
        )

    assert outcome.ok
    assert provider.requests[0].model == "gpt-6-luna"


def test_scaffold_applies_provider_settings_made_after_import(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "lateproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "lateproj"
    monkeypatch.delenv("CAYU_PROVIDER", raising=False)
    monkeypatch.delenv("CAYU_MODEL", raising=False)
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("Late result."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ],
        name="openai_subscription",
    )
    monkeypatch.setattr("cayu.providers.OpenAISubscriptionProvider", lambda: provider)

    spec = importlib.util.spec_from_file_location("late_provider_scaffold_app", project / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        # A host entrypoint imports the application before choosing a provider.
        spec.loader.exec_module(module)
        monkeypatch.setenv("CAYU_PROVIDER", "openai-subscription")
        monkeypatch.setenv("CAYU_MODEL", "gpt-6.1-sol")
        app = module.build_app(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        outcome = asyncio.run(
            run_to_completion(
                app,
                RunRequest(
                    agent_name="lateproj",
                    messages=[Message.text("user", "Run after late configuration")],
                ),
            )
        )

    assert outcome.ok
    assert provider.requests[0].model == "gpt-6.1-sol"


def test_scaffold_does_not_infer_provider_from_credentials(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    spec = importlib.util.spec_from_file_location("neutral_scaffold_app", project / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        provider = module.configured_provider()
        app = module.build_app(
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )

    assert isinstance(provider, ScriptedModelProvider)
    assert provider.name == "unconfigured"
    assert app.describe().agents[0].model == "provider-model-unconfigured"
    with pytest.raises(ProviderNotConfigured, match="no provider is selected"):
        module.validate_run_configuration(app, "myproj")


def test_scaffold_provider_env_explicitly_overrides_scaffold_default(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openai"]) == 0
    project = tmp_path / "myproj"
    provider = ScriptedModelProvider([], name="anthropic")
    monkeypatch.setenv("CAYU_PROVIDER", "anthropic")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setattr("cayu.providers.AnthropicProvider", lambda *, api_key: provider)
    monkeypatch.setattr(
        "cayu.providers.OpenAIProvider",
        lambda **kwargs: pytest.fail("credential presence must not override CAYU_PROVIDER"),
    )

    spec = importlib.util.spec_from_file_location("anthropic_scaffold_app", project / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        selected = module.configured_provider()
        app = module.build_app(
            provider=selected,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )

    assert selected is provider
    agent = app.describe().agents[0]
    assert agent.configured_provider == "anthropic"
    assert agent.model == "claude-sonnet-4-6"


@pytest.mark.parametrize("blank", ["", "  "])
@pytest.mark.parametrize(
    ("scaffolded", "expected"), [("neutral", None), ("anthropic", "anthropic")]
)
def test_scaffold_treats_a_blank_provider_env_as_unset(
    tmp_path: Path, monkeypatch, scaffolded: str, expected: str | None, blank: str
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", scaffolded]) == 0
    monkeypatch.setenv("CAYU_PROVIDER", blank)
    with project_context(tmp_path / "myproj"):
        settings = importlib.import_module("configuration.settings")
        assert settings.configured_provider_choice() == expected
        importlib.import_module("app").build_app(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )


@pytest.mark.parametrize("selection", ["cayu-gateway", "neutral"])
def test_scaffold_gateway_uses_explicit_configuration(tmp_path, monkeypatch, selection):
    from cayu.providers.gateway import GatewayProvider

    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", selection]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("CAYU_PROVIDER", "cayu-gateway")
    monkeypatch.setenv("CAYU_GATEWAY_API_KEY", "synthetic-gateway-key")
    monkeypatch.setenv("CAYU_GATEWAY_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("CAYU_MODEL", "example/model")
    with project_context(project):
        module = importlib.import_module("configuration.providers")
        provider = module.configured_provider()
        assert isinstance(provider, GatewayProvider)
        assert provider.name == "cayu_gateway"
        assert provider.base_url == "https://gateway.example/v1"
        assert provider.api_key == "synthetic-gateway-key"
        settings = importlib.import_module("configuration.settings")
        assert settings.configured_provider_name() == "cayu_gateway"
        assert settings.configured_model() == "example/model"


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, "https://api.openai.com"),
        ("https://proxy.example/v1", "https://proxy.example"),
        ("http://127.0.0.1:2455/v1", "http://127.0.0.1:2455"),
    ],
)
def test_scaffold_openai_reads_openai_base_url(tmp_path, monkeypatch, base_url, expected):
    from cayu.providers import OpenAIProvider

    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openai"]) == 0
    monkeypatch.delenv("CAYU_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai-key")
    if base_url is None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_BASE_URL", base_url)
    with project_context(tmp_path / "myproj"):
        provider = importlib.import_module("configuration.providers").configured_provider()
    assert isinstance(provider, OpenAIProvider)
    assert provider.base_url == expected


def test_scaffold_openai_refuses_plain_http_base_url_off_this_machine(tmp_path, monkeypatch):
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openai"]) == 0
    monkeypatch.delenv("CAYU_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://proxy.example/v1")
    with project_context(tmp_path / "myproj"):
        module = importlib.import_module("configuration.providers")
        with pytest.raises(ValueError, match="must use https"):
            module.configured_provider()


@pytest.mark.parametrize("preset", ["agent", "service"])
@pytest.mark.parametrize(
    ("model", "expected"),
    [(None, "openai/gpt-6-luna"), ("example/model", "example/model")],
)
def test_scaffold_gateway_uses_the_primary_slot_default_unless_cayu_model_is_set(
    tmp_path, monkeypatch, preset, model, expected
):
    args = [
        "new",
        "myproj",
        "--dir",
        str(tmp_path),
        "--preset",
        preset,
        "--provider",
        "cayu-gateway",
    ]
    assert main(args) == 0
    project = tmp_path / "myproj"
    assert "cayu cloud gateway models use MODEL --application AGENT" in (
        project / "README.md"
    ).read_text(encoding="utf-8")
    monkeypatch.delenv("CAYU_PROVIDER", raising=False)
    if model is None:
        monkeypatch.delenv("CAYU_MODEL", raising=False)
    else:
        monkeypatch.setenv("CAYU_MODEL", model)
    with project_context(project):
        module = importlib.import_module("app")
        app = module.build_app(
            provider=ScriptedModelProvider([], name="cayu_gateway"),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        agent = app.describe().agents[0]
        assert (agent.model, agent.model_slot) == (expected, "primary")
        assert [slot.declaration() for slot in app.model_slots()] == [
            {"name": "primary", "default": expected, "label": "Primary model"}
        ]


def test_scaffold_runs_a_model_id_a_slot_cant_hold_without_the_slot(tmp_path, monkeypatch):
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "anthropic"]) == 0
    monkeypatch.setenv("CAYU_PROVIDER", "anthropic")
    monkeypatch.setenv("CAYU_MODEL", "claude-sonnet-4@20250514")
    with project_context(tmp_path / "myproj"):
        module = importlib.import_module("app")
        with pytest.warns(UserWarning, match="can't be a model slot's default"):
            app = module.build_app(
                provider=ScriptedModelProvider([], name="anthropic"),
                session_store=InMemorySessionStore(),
                task_store=InMemoryTaskStore(),
            )
        agent = app.describe().agents[0]
        assert (agent.model, agent.model_slot) == ("claude-sonnet-4@20250514", None)
        assert app.model_slots() == ()


@pytest.mark.parametrize("missing", ["CAYU_GATEWAY_API_KEY", "CAYU_GATEWAY_BASE_URL"])
def test_scaffold_gateway_fails_before_dispatch_with_incomplete_configuration(
    tmp_path, monkeypatch, missing
):
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "cayu-gateway"]) == 0
    monkeypatch.setenv("CAYU_PROVIDER", "cayu-gateway")
    monkeypatch.delenv("CAYU_MODEL", raising=False)
    for name, value in {
        "CAYU_GATEWAY_API_KEY": "test",
        "CAYU_GATEWAY_BASE_URL": "https://gateway.example/v1",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(missing)
    with project_context(tmp_path / "myproj"):
        provider = importlib.import_module("configuration.providers").configured_provider()
        with pytest.raises(RuntimeError, match=f"requires .*{missing}"):
            provider.preflight_model_target(model="openai/gpt-6-luna")


def test_scaffold_openrouter_builds_first_class_provider_with_explicit_model(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openrouter"]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.setenv("CAYU_MODEL", "stealth/ox-alpha")
    monkeypatch.setenv("OPENROUTER_HTTP_REFERER", "https://example.test/cayu")
    monkeypatch.setenv("OPENROUTER_APP_TITLE", "Cayu")
    monkeypatch.setenv("OPENROUTER_ROUTER_METADATA", "enabled")

    spec = importlib.util.spec_from_file_location("openrouter_scaffold_app", project / "app.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        provider = module.configured_provider()
        app = module.build_app(
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        module.validate_run_configuration(app, "myproj")

    assert app.describe().agents[0].model == "stealth/ox-alpha"
    assert isinstance(provider, ChatCompletionsProvider)
    assert provider.name == "openrouter"
    assert provider.api_key_env == "OPENROUTER_API_KEY"
    assert provider.base_url == "https://openrouter.ai/api/v1"
    headers = provider._headers()
    assert headers["HTTP-Referer"] == "https://example.test/cayu"
    assert headers["X-OpenRouter-Title"] == "Cayu"
    assert headers["X-OpenRouter-Metadata"] == "enabled"


def test_scaffold_openrouter_requires_model_before_live_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openrouter"]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.delenv("CAYU_MODEL", raising=False)

    spec = importlib.util.spec_from_file_location(
        "openrouter_missing_model_scaffold_app",
        project / "app.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        session_store = InMemorySessionStore()
        app = module.build_app(
            session_store=session_store,
            task_store=InMemoryTaskStore(),
        )
        with pytest.raises(RuntimeError, match="requires an explicit CAYU_MODEL"):
            module.validate_run_configuration(app, "myproj")

        outcome = asyncio.run(
            run_to_completion(
                app,
                RunRequest(
                    agent_name="myproj",
                    session_id="openrouter-missing-model-direct-sdk",
                    messages=[Message.text("user", "must not dispatch")],
                ),
            )
        )

    assert app.describe().agents[0].model == "openrouter-model-unconfigured"
    assert outcome.events == ()
    assert outcome.error == (
        "ProviderNotConfigured: provider 'openrouter' requires an explicit CAYU_MODEL model slug"
    )
    assert asyncio.run(session_store.load("openrouter-missing-model-direct-sdk")) is None


def test_scaffold_openrouter_requires_selected_provider_key_before_live_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openrouter"]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("CAYU_MODEL", "vendor/model")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    spec = importlib.util.spec_from_file_location(
        "openrouter_missing_key_scaffold_app",
        project / "app.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        app = module.build_app(
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY is not set"):
            module.validate_run_configuration(app, "myproj")


def test_scaffold_openrouter_rejects_invalid_router_metadata_setting(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "openrouter"]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-key")
    monkeypatch.setenv("OPENROUTER_ROUTER_METADATA", "verbose")

    spec = importlib.util.spec_from_file_location(
        "openrouter_invalid_metadata_scaffold_app",
        project / "app.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with project_context(project):
        spec.loader.exec_module(module)
        with pytest.raises(RuntimeError, match="must be 'enabled' or 'disabled'"):
            module.configured_provider()


@pytest.mark.parametrize(
    ("scaffold_provider", "environment_provider"),
    [
        pytest.param(None, None, id="neutral"),
        pytest.param("openai", None, id="openai"),
        pytest.param("anthropic", None, id="anthropic"),
        pytest.param("openai-subscription", None, id="openai-subscription"),
        pytest.param("openrouter", None, id="openrouter"),
        pytest.param(None, "openai", id="neutral-env-openai"),
        pytest.param(None, "anthropic", id="neutral-env-anthropic"),
        pytest.param(None, "openai-subscription", id="neutral-env-openai-subscription"),
        pytest.param(None, "openrouter", id="neutral-env-openrouter"),
    ],
)
def test_scaffolded_credential_free_proof_ignores_live_provider_selection(
    tmp_path: Path,
    scaffold_provider: str | None,
    environment_provider: str | None,
) -> None:
    command = ["new", "myproj", "--dir", str(tmp_path)]
    if scaffold_provider is not None:
        command.extend(("--provider", scaffold_provider))
    assert main(command) == 0
    project = tmp_path / "myproj"
    environment = os.environ.copy()
    for name in (
        "CAYU_PROVIDER",
        "CAYU_MODEL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        environment.pop(name, None)
    if environment_provider is not None:
        environment["CAYU_PROVIDER"] = environment_provider
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")

    test_result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert test_result.returncode == 0, test_result.stdout + test_result.stderr

    eval_result = subprocess.run(
        [sys.executable, "-m", "cayu", "eval", "run"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert eval_result.returncode == 0, eval_result.stdout + eval_result.stderr
    assert json.loads(eval_result.stdout)["status"] == "passed"


def test_standard_scaffold_inspect_and_check_are_credential_free(
    tmp_path: Path,
) -> None:
    assert main(["new", "standard", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "standard"
    environment = os.environ.copy()
    for name in (
        "CAYU_PROVIDER",
        "CAYU_MODEL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "CAYU_MEMORY_EVIDENCE_KEY",
    ):
        environment.pop(name, None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")

    inspected = subprocess.run(
        [sys.executable, "-m", "cayu", "inspect", "--json"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert inspected.returncode == 0, inspected.stdout + inspected.stderr
    manifest = json.loads(inspected.stdout)
    assert manifest["stores"]["knowledge"] == "SQLiteKnowledgeStore"
    assert manifest["runtime"]["request_footprint"]["fingerprinting_enabled"] is True
    assert manifest["agents"][0]["context_policy"] == "AutomaticRecallContextPolicy"

    checked = subprocess.run(
        [
            sys.executable,
            "-m",
            "cayu",
            "check",
            "--fail-on",
            "warning",
            "--json",
        ],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert json.loads(checked.stdout)["diagnostics"] == []


def test_python_m_cayu_routes_to_the_cli() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cayu", "version"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.startswith("cayu ")
    assert result.stderr == ""


def test_project_context_isolates_and_restores_project_packages(
    tmp_path: Path,
    monkeypatch,
) -> None:
    previous_tools = {
        name: module for name, module in sys.modules.items() if name.partition(".")[0] == "tools"
    }
    for name in previous_tools:
        sys.modules.pop(name, None)
    try:
        host_root = tmp_path / "host"
        host_tools_path = host_root / "tools"
        host_tools_path.mkdir(parents=True)
        (host_tools_path / "__init__.py").write_text("MARKER = 'host'\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(host_root))
        importlib.import_module("tools")
        host_tools = sys.modules["tools"]
        project_root = tmp_path / "project"
        project_root.mkdir()
        project_tools = project_root / "tools"
        project_tools.mkdir()
        (project_tools / "__init__.py").write_text("", encoding="utf-8")
        (project_tools / "greet.py").write_text("MARKER = 'project'\n", encoding="utf-8")

        with project_context(project_root):
            greet = importlib.import_module("tools.greet")
            assert greet.MARKER == "project"

        assert sys.modules["tools"] is host_tools
        assert host_tools.MARKER == "host"
        assert "tools.greet" not in sys.modules
    finally:
        for name in tuple(sys.modules):
            if name.partition(".")[0] == "tools":
                sys.modules.pop(name, None)
        sys.modules.update(previous_tools)


def test_project_context_does_not_leak_modules_between_projects(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "project_marker.py").write_text("VALUE = 'first'\n", encoding="utf-8")
    (second / "project_marker.py").write_text("VALUE = 'second'\n", encoding="utf-8")

    with project_context(first):
        assert importlib.import_module("project_marker").VALUE == "first"
    assert "project_marker" not in sys.modules

    with project_context(second):
        assert importlib.import_module("project_marker").VALUE == "second"
    assert "project_marker" not in sys.modules


def test_project_context_preserves_loaded_standard_library_modules(tmp_path: Path) -> None:
    import secrets

    stdlib_secrets = secrets
    (tmp_path / "secrets.py").write_text("TOKEN = 'project'\n", encoding="utf-8")

    with project_context(tmp_path):
        loaded = importlib.import_module("secrets")

    assert loaded is stdlib_secrets
    assert not hasattr(loaded, "TOKEN")


def test_project_context_does_not_shadow_unloaded_standard_library_modules(
    tmp_path: Path,
) -> None:
    previous_fractions = {
        name: module
        for name, module in sys.modules.items()
        if name.partition(".")[0] == "fractions"
    }
    for name in previous_fractions:
        sys.modules.pop(name, None)
    try:
        (tmp_path / "fractions.py").write_text("TOKEN = 'project'\n", encoding="utf-8")

        with project_context(tmp_path):
            loaded = importlib.import_module("fractions")
            assert loaded.Fraction(1, 2).numerator == 1
            assert not hasattr(loaded, "TOKEN")

        assert "fractions" not in sys.modules
    finally:
        for name in tuple(sys.modules):
            if name.partition(".")[0] == "fractions":
                sys.modules.pop(name, None)
        sys.modules.update(previous_fractions)


def test_cayu_new_emits_safe_agent_instructions_and_credential_free_proof(
    tmp_path: Path,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myproj"

    assert (project / "AGENTS.md").is_file()
    assert (project / "agents" / "agent.py").is_file()
    assert not (project / "tools" / "greet.py").exists()
    assert (project / "tests" / "test_agent.py").is_file()
    assert (project / "evals" / "agent.py").is_file()
    assert (project / "workflows" / "__init__.py").is_file()
    assert (project / "memory" / "context.py").is_file()
    capability_cards = (
        "knowledge/CAPABILITY.md",
        "memory/CAPABILITY.md",
        "environments/ARTIFACTS.md",
        "operations/TASKS.md",
        "operations/HUMAN_INPUT.md",
        "operations/APPROVALS.md",
        "operations/RECOVERY.md",
        "evals/CAPABILITY.md",
        "observability/CAPABILITY.md",
    )
    for relative in capability_cards:
        card = (project / relative).read_text(encoding="utf-8")
        for heading in (
            "**Behavior:**",
            "**Use it when:**",
            "**Project state:**",
            "**Restricted/unavailable:**",
            "**Explicit seam:**",
            "**Verify:**",
        ):
            assert heading in card

    app_source = (project / "app.py").read_text(encoding="utf-8")
    assert "ExecCommandTool" not in app_source
    registration_source = (project / "agents/registration.py").read_text(encoding="utf-8")
    assert "# <cayu:generated-imports>" in registration_source
    assert "# <cayu:generated-registrations>" in registration_source
    agent_source = (project / "agents" / "agent.py").read_text(encoding="utf-8")
    eval_source = (project / "evals" / "agent.py").read_text(encoding="utf-8")
    assert 'name="myproj"' in agent_source
    assert "_SYSTEM_PROMPT_PARTS: list[str] = list(SYSTEM_PROMPT_PARTS)" in agent_source
    assert "system_prompt=" in agent_source
    assert "workflow_tool_names=" in agent_source
    assert "ToolCalled" not in eval_source

    instructions = (project / "AGENTS.md").read_text(encoding="utf-8")
    readme = (project / "README.md").read_text(encoding="utf-8")
    for capability in (
        "approvals",
        "artifacts",
        "evals",
        "human-input",
        "knowledge",
        "memory",
        "observability",
        "recovery",
        "tasks",
    ):
        assert f"| `{capability}` | configured |" in readme
        assert f"| `{capability}` | configured |" in instructions
    assert "uv run --no-sync cayu guide anatomy" in instructions
    assert "uv run --no-sync cayu inspect --json" in instructions
    assert "uv run --no-sync cayu check --fail-on warning --json" in instructions
    assert "uv run --no-sync pytest" in instructions
    assert "uv run --no-sync cayu eval run" in instructions
    assert "uv run --no-sync cayu serve --dev" in instructions
    assert "http://127.0.0.1:8000/cayu/" in instructions
    assert "Developer dashboard" in instructions
    assert "uv run --no-sync cayu guide evals-first" in instructions
    assert "end-user UI" in instructions
    assert "Never mount it with `OpenAccess()` on a public listener" in instructions
    assert "Client-IP and forwarded-header checks are not authentication" in instructions
    assert "cayu eval run evals.agent:build_eval" not in instructions
    assert "Edit the existing agent, test, and eval" in instructions
    assert "uv run --no-sync cayu guide authoring#cayu-map" in instructions
    assert "uv run --no-sync cayu guide references" in instructions
    assert "github.com" not in instructions
    assert "Deployment is a separate task" in instructions
    # A deployed web process sleeps; background work has to be a worker.
    assert "## Running on Cayu Cloud" in instructions
    assert "`[tool.cayu.workers]`, which runs\nas the Agent's `[worker]`" in instructions
    # It is woken only when its tasks are due, so an idle Agent costs nothing.
    assert "can get `--until-idle`" in instructions
    assert "run as a `[tool.cayu.workers]` entry (`cayu worker NAME`)" in instructions
    assert "Clarify users, jobs, triggers" not in instructions
    assert "cayu generate slice" not in instructions
    assert (
        "uv run --no-sync cayu generate tool TOOL_NAME --agent myproj --effect EFFECT"
        in instructions
    )


def test_cayu_new_routes_provider_questions_to_the_package_compatibility_guide(
    tmp_path: Path,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myproj"

    for relative_path in ("README.md", "AGENTS.md"):
        text = " ".join((project / relative_path).read_text(encoding="utf-8").split())
        assert "OpenRouter is a first-class scaffold choice" in text
        assert "other compatible endpoints work through Cayu's generic adapter" in text
        assert "uv run --no-sync cayu guide providers#compatible-chat-completions" in text
        for service in ("OpenRouter", "Fireworks", "Baseten", "OpenCode Go"):
            assert service in text


def test_cayu_new_routes_durable_operations_to_the_package_quickstart(tmp_path: Path) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myproj"

    readme = " ".join((project / "README.md").read_text(encoding="utf-8").split())
    agents = " ".join((project / "AGENTS.md").read_text(encoding="utf-8").split())
    assert "For durable operational changes" in readme
    assert "propose, authorize, act once, verify, inspect, and recover" in readme
    assert "uv run --no-sync cayu guide durable-operations" in readme
    assert "If the job observes, proposes, authorizes, executes, verifies, or recovers" in agents
    assert "uv run --no-sync cayu guide durable-operations" in agents


def test_cayu_new_uses_supported_hyphenated_project_name_for_the_agent(
    tmp_path: Path,
) -> None:
    assert main(["new", "code-review", "--dir", str(tmp_path)]) == 0

    agent_source = (tmp_path / "code-review" / "agents" / "agent.py").read_text(encoding="utf-8")
    assert 'name="code-review"' in agent_source


def test_cayu_new_uses_an_explicit_agent_name_across_the_generated_contract(
    tmp_path: Path,
) -> None:
    assert (
        main(
            [
                "new",
                "kimi-test-agent",
                "--agent-name",
                "code-review-agent",
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "kimi-test-agent"

    assert 'name = "kimi-test-agent"' in (project / "pyproject.toml").read_text()
    assert 'name="code-review-agent"' in (project / "agents" / "agent.py").read_text()
    assert 'agent_name="code-review-agent"' in (project / "tests" / "test_agent.py").read_text()
    assert 'agent_name="code-review-agent"' in (project / "evals" / "agent.py").read_text()
    readme = " ".join((project / "README.md").read_text().split())
    assert "registered specialist identity is `code-review-agent`" in readme
    instructions = " ".join((project / "AGENTS.md").read_text().split())
    assert "registered specialist identity is `code-review-agent`" in instructions
    assert "--agent code-review-agent --effect EFFECT" in instructions

    environment = os.environ.copy()
    for variable in ("CAYU_PROVIDER", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        environment.pop(variable, None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")
    test_result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert test_result.returncode == 0, test_result.stdout + test_result.stderr
    eval_result = subprocess.run(
        [sys.executable, "-m", "cayu", "eval", "run"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert eval_result.returncode == 0, eval_result.stdout + eval_result.stderr
    assert json.loads(eval_result.stdout)["status"] == "passed"


@pytest.mark.parametrize(
    ("preset", "execution"),
    [(spec.name, "none") for spec in PRESETS] + [("agent", "docker"), ("coding", "docker")],
)
def test_generated_files_keep_no_template_tokens(preset: str, execution: str) -> None:
    from cayu.cli.scaffold import project_files

    plan = normalize_application_plan(
        name="example-app", agent_name="example-agent", preset=preset, execution=execution
    )
    files = project_files("example-app", application_plan=plan)

    leftovers = {
        relative: tokens
        for relative, content in files.items()
        if (tokens := [token for token in _RESERVED_TEMPLATE_TOKENS if token in content])
    }
    assert leftovers == {}
    assert 'name="example-app.provider.setup-required"' in files["configuration/providers.py"]


@pytest.mark.parametrize("preset", ("agent", "service", "coding"))
def test_generated_agent_instructions_open_with_the_cayu_identity(preset: str) -> None:
    from cayu.cli._identity import CAYU_CAPABILITIES, CAYU_IDENTITY, CAYU_IS_NOT
    from cayu.cli.scaffold import project_files

    files = project_files("identity-agent", preset=preset)
    instructions = files["AGENTS.md"]

    assert instructions.startswith(f"# Coding-agent instructions\n\n{CAYU_IDENTITY}\n")
    intro = instructions.split("\n## ", 1)[0]
    for capability, parts in CAYU_CAPABILITIES:
        assert f"| {capability} | {parts} |" in intro
    assert CAYU_IS_NOT in intro
    assert files["CLAUDE.md"] == "@AGENTS.md\n"
    for guidance in ("README.md", "AGENTS.md"):
        assert re.search(r"cayu(\[[^\]]*\])?==\d", files[guidance]) is None, guidance


@pytest.mark.parametrize("reserved_token", _RESERVED_TEMPLATE_TOKENS)
def test_cayu_new_preserves_reserved_tokens_in_the_default_agent_identity(
    tmp_path: Path,
    reserved_token: str,
) -> None:
    project_name = f"project{reserved_token}"
    assert main(["new", project_name, "--dir", str(tmp_path)]) == 0
    project = tmp_path / project_name

    assert f'name = "{project_name}"' in (project / "pyproject.toml").read_text()
    assert f'name="{project_name}"' in (project / "agents" / "agent.py").read_text()
    assert f'agent_name="{project_name}"' in (project / "tests" / "test_agent.py").read_text()
    assert f'agent_name="{project_name}"' in (project / "evals" / "agent.py").read_text()
    readme = " ".join((project / "README.md").read_text().split())
    assert f"registered specialist identity is `{project_name}`" in readme
    instructions = " ".join((project / "AGENTS.md").read_text().split())
    assert f"registered specialist identity is `{project_name}`" in instructions


@pytest.mark.parametrize("reserved_token", _RESERVED_TEMPLATE_TOKENS)
def test_cayu_new_preserves_reserved_tokens_in_an_explicit_agent_identity(
    tmp_path: Path,
    reserved_token: str,
) -> None:
    agent_name = f"agent{reserved_token}"
    assert (
        main(
            [
                "new",
                "project",
                "--agent-name",
                agent_name,
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "project"

    assert 'name = "project"' in (project / "pyproject.toml").read_text()
    assert f'name="{agent_name}"' in (project / "agents" / "agent.py").read_text()
    assert f'agent_name="{agent_name}"' in (project / "tests" / "test_agent.py").read_text()
    assert f'agent_name="{agent_name}"' in (project / "evals" / "agent.py").read_text()
    readme = " ".join((project / "README.md").read_text().split())
    assert f"registered specialist identity is `{agent_name}`" in readme
    instructions = " ".join((project / "AGENTS.md").read_text().split())
    assert f"registered specialist identity is `{agent_name}`" in instructions


def test_scaffolded_default_eval_runs_from_nested_directory_without_api_keys(
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "myproj"
    nested = project / "agents" / "reviewer"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    assert main(["eval", "run", "--output", "eval-run.json"]) == 0

    report_path = project / "eval-run.json"
    report = load_eval_run(report_path)
    assert report.status == EvalStatus.PASSED
    assert report.suite_id == "agent-output"
    assert not (nested / "eval-run.json").exists()
    # Its cases share one provider that also answers them at once.
    assert main(["eval", "run", "--max-concurrency", "2", "--output", "concurrent.json"]) == 0
    assert load_eval_run(project / "concurrent.json").status == EvalStatus.PASSED


def test_cayu_new_refuses_a_nonempty_directory(tmp_path: Path) -> None:
    proj = tmp_path / "myproj"
    proj.mkdir()
    (proj / "existing.txt").write_text("keep me")
    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 1
    assert (proj / "existing.txt").read_text() == "keep me"


def test_cayu_new_refuses_an_existing_file(tmp_path: Path) -> None:
    proj = tmp_path / "myproj"
    proj.write_text("keep me")

    assert main(["new", "myproj", "--dir", str(tmp_path)]) == 1
    assert proj.read_text() == "keep me"


def test_cayu_new_rejects_invalid_names(tmp_path: Path) -> None:
    assert main(["new", "../escape", "--dir", str(tmp_path)]) == 1
    assert main(["new", "has space", "--dir", str(tmp_path)]) == 1


def test_cayu_new_rejects_an_invalid_explicit_agent_name_before_creating_files(
    tmp_path: Path,
    capsys,
) -> None:
    assert (
        main(
            [
                "new",
                "valid-project",
                "--agent-name",
                "code review agent",
                "--dir",
                str(tmp_path),
            ]
        )
        == 1
    )

    assert "invalid agent name 'code review agent'" in capsys.readouterr().err
    assert not (tmp_path / "valid-project").exists()


@pytest.mark.parametrize("preset", ["agent", "service", "coding"])
def test_generated_presets_apply_runtime_configuration(tmp_path, monkeypatch, preset):
    _bypass_coding_dependency_preflight(monkeypatch)
    assert (
        main(
            [
                "new",
                "configured-app",
                "--preset",
                preset,
                "--dir",
                str(tmp_path),
                "--without",
                "knowledge",
                "--without",
                "memory",
            ]
        )
        == 0
    )
    project = tmp_path / "configured-app"
    runtime_path = project / "configuration" / "runtime.py"
    source = runtime_path.read_text()
    source = source.replace(
        "from cayu import CayuConfig\n",
        "from cayu import CayuConfig\nfrom cayu.configuration import RunDefaults\n",
    )
    source = source.replace(
        "config=CayuConfig(),", "config=CayuConfig(run=RunDefaults(max_steps=96)),"
    )
    runtime_path.write_text(source)
    _assert_generated_configuration_boundary(project)
    with project_context(project):
        module = importlib.import_module("app")
        app = module.build_app(provider=ScriptedModelProvider([]))
        assert app.config.run.max_steps == 96
        assert app.describe().runtime.configuration.values["run"]["max_steps"] == 96


def test_agents_md_maps_user_requests_to_cayu_features(tmp_path: Path, capsys) -> None:
    assert main(["new", "intentproj", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    instructions = (tmp_path / "intentproj" / "AGENTS.md").read_text(encoding="utf-8")
    table = instructions.split("## When the user asks for...", 1)[1].split("\n## ", 1)[0]

    # The rows coding agents missed in practice name the exact API to use.
    assert "ResumeRequest(session_id=" in table
    assert "--effect external" in table
    assert "StructuredOutputSpec" in table
    assert "client.js" in table
    # Each part a row names is importable from where the row says, or is a CayuApp method.
    from cayu import CayuApp

    for module_name, name in (
        ("cayu.tools", "WebFetchTool"),
        ("cayu.tools", "WebFetchHttpTransport"),
        ("cayu.egress", "PublicHttpTransport"),
        ("cayu.egress", "fetch_hops"),
        ("cayu.tools", "terminal_payload_limit"),
        ("cayu.connectors.github", "comment_once"),
        ("cayu.connectors.github", "file_issue_once"),
        ("cayu.connectors.github", "review_once"),
        ("cayu.connectors.github", "reply_once"),
        ("cayu.connectors.github", "Marker"),
        ("cayu.connectors.github", "GitHubClient"),
        ("cayu.tasks", "task_steps"),
        ("cayu.tasks", "create_task_unless_active"),
        ("cayu.tasks", "create_task_once"),
        ("cayu.tasks", "TaskSeries"),
        ("cayu.tasks", "series_task_handler"),
        ("cayu.tasks", "TaskQuery"),
        ("cayu.sessions", "run_once"),
        ("cayu.sessions", "EventQuery"),
        ("cayu.managed_settings", "ManagedSetting"),
        ("cayu.budgets", "BudgetLimit"),
        ("cayu.budgets", "BudgetWindow"),
        ("cayu.budgets", "default_price_book"),
        ("cayu.artifacts", "ArtifactStore"),
        ("cayu.vaults", "SecretRedactor"),
    ):
        assert name in table, name
        assert name in importlib.import_module(module_name).__all__, (module_name, name)
    for method in (
        "propose_tool_call",
        "propose_tool_call_once",
        "read_tool_call_proposal",
        "run_tool_call_once",
        "raise_notice",
        "resolve_notice",
        "register_task_type",
        "declare_settings",
        "managed_setting_value",
        "get_sessions_cost",
        "redact_json",
    ):
        assert f"app.{method}(" in table, method
        assert callable(getattr(CayuApp, method)), method
    for reference in sorted(set(re.findall(r"`cayu guide ([a-z0-9-]+(?:#[a-z0-9-]+)?)`", table))):
        assert main(["guide", reference]) == 0, reference
        capsys.readouterr()

    [web_page_row] = [
        line for line in table.splitlines() if line.startswith("| Reading a web page |")
    ]
    assert "`cayu.tools.WebFetchTool`" in web_page_row
    assert "`cayu.egress.PublicHttpTransport`" in web_page_row
    assert "`cayu.egress.fetch_hops`" in web_page_row


def _fake_cayu_checkout(root: Path, *, version: str = "9.9.0") -> Path:
    package = root / "src" / "cayu"
    package.mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "cayu"\nversion = "{version}"\n', encoding="utf-8"
    )
    return package


def test_source_checkout_detection_uses_the_checkout_version(tmp_path: Path) -> None:
    from cayu.cli import scaffold

    package = _fake_cayu_checkout(tmp_path / "checkout", version="0.7.0")
    detected = scaffold._cayu_source_checkout(package)
    assert detected is not None
    assert detected.root == (tmp_path / "checkout").resolve()
    assert detected.version == "0.7.0"

    release = tmp_path / "venv" / "lib" / "python3.13" / "site-packages" / "cayu"
    release.mkdir(parents=True)
    assert scaffold._cayu_source_checkout(release) is None

    other = tmp_path / "other"
    (other / "src" / "cayu").mkdir(parents=True)
    (other / "pyproject.toml").write_text('[project]\nname = "app"\nversion = "1.0"\n')
    assert scaffold._cayu_source_checkout(other / "src" / "cayu") is None


@pytest.mark.parametrize("checkout_name", ["checkout", "checkout-🚀", "checkout-\x7f"])
def test_scaffold_from_a_source_checkout_points_the_project_at_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    checkout_name: str,
) -> None:
    from cayu.cli import scaffold

    checkout_root = (tmp_path / checkout_name).resolve()
    package = _fake_cayu_checkout(checkout_root)
    real_detection = scaffold._cayu_source_checkout
    monkeypatch.setattr(scaffold, "_cayu_source_checkout", lambda: real_detection(package))
    # Stale editable metadata must not decide the pin.
    monkeypatch.setattr(scaffold, "_installed_cayu_version", lambda: "0.1.0")

    assert main(["new", "fromsource", "--dir", str(tmp_path)]) == 0
    receipt = capsys.readouterr().out

    document = tomllib.loads((tmp_path / "fromsource" / "pyproject.toml").read_text())
    assert document["project"]["dependencies"] == ["cayu[otel,postgres,server]==9.9.0"]
    assert document["tool"]["uv"]["sources"] == {
        "cayu": {"path": str(checkout_root), "editable": True}
    }
    assert f"Cayu source: {checkout_root}" in receipt

    # The coding Docker image cannot see the host checkout; it keeps its wheel seam.
    coding = scaffold.project_files(
        "coder",
        application_plan=scaffold.normalize_application_plan(
            name="coder", agent_name="coder", preset="coding", execution="docker"
        ),
    )
    coding_document = tomllib.loads(coding["pyproject.toml"])
    assert "sources" not in coding_document["tool"]["uv"]
    assert coding_document["project"]["dependencies"][0] == "cayu[otel,postgres,server]==9.9.0"


def test_scaffold_from_a_release_install_keeps_the_pypi_pin(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli import scaffold

    monkeypatch.setattr(scaffold, "_cayu_source_checkout", lambda: None)
    monkeypatch.setattr(scaffold, "_installed_cayu_version", lambda: "1.2.3")

    assert main(["new", "fromrelease", "--dir", str(tmp_path)]) == 0
    receipt = capsys.readouterr().out

    document = tomllib.loads((tmp_path / "fromrelease" / "pyproject.toml").read_text())
    assert document["project"]["dependencies"] == ["cayu[otel,postgres,server]==1.2.3"]
    # The test tools are in the dev group, which a plain `uv sync` installs; the
    # empty extra keeps `uv sync --extra dev` working.
    assert document["dependency-groups"]["dev"] == ["pytest"]
    assert document["project"]["optional-dependencies"]["dev"] == []
    assert document["tool"]["uv"] == {"cache-dir": ".cayu/uv-cache"}
    assert "Cayu source:" not in receipt


def _pytest_without_cayu(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    # A pytest whose Python can't find cayu, like one from elsewhere on PATH.
    script = (
        "import sys\n"
        "sys.modules['cayu'] = None\n"
        "import pytest\n"
        "raise SystemExit(pytest.main(sys.argv[1:]))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, "-q", "-p", "no:cacheprovider", *arguments],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


# The Docker agent preset also writes a tests/conftest.py that imports cayu.
@pytest.mark.parametrize("options", ((), ("--execution", "docker")))
def test_generated_conftest_names_the_missing_test_environment(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    options: tuple[str, ...],
) -> None:
    assert main(["new", "guarded", "--dir", str(tmp_path), *options]) == 0
    capsys.readouterr()
    project = tmp_path / "guarded"
    assert (project / "tests" / "conftest.py").is_file() == bool(options)

    for arguments in ((), ("tests",), ("tests/test_agent.py",), ("-k", "agent")):
        result = _pytest_without_cayu(project, *arguments)
        assert result.returncode == pytest.ExitCode.USAGE_ERROR, result.stdout + result.stderr
        assert "Cayu isn't installed for" in result.stderr
        assert "Run `uv sync`" in result.stderr
        assert "No module named 'cayu'" not in result.stdout + result.stderr

    # A nested project with its own environment, such as a coding target, runs.
    target = project / "targets" / "sample"
    target.mkdir(parents=True)
    (target / "test_sample.py").write_text("def test_sample():\n    pass\n", encoding="utf-8")
    result = _pytest_without_cayu(project, "targets/sample")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _pytest_without_cayu(target).returncode == 0


def test_generated_tests_run_in_a_fresh_checkout_without_a_memory_evidence_key(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A CI checkout has neither the git-ignored key file nor the variable.
    assert main(["new", "checkout", "--dir", str(tmp_path)]) == 0
    assert main(["new", "forgetful", "--without", "memory", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "checkout"
    (project / "data" / "memory-evidence.key").unlink()
    formatted = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--isolated", "--check", "-"],
        input=(project / "conftest.py").read_text(encoding="utf-8"),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert formatted.returncode == 0, formatted.stdout + formatted.stderr
    environment = os.environ.copy()
    for name in ("CAYU_MEMORY_EVIDENCE_KEY", "CAYU_PROVIDER", "OPENAI_API_KEY"):
        environment.pop(name, None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=project,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    # The key lasted only for the pytest run; nothing was written for later.
    assert not (project / "data" / "memory-evidence.key").exists()
    # Without memory the app reads no key, so the conftest lends none.
    conftest = (tmp_path / "forgetful" / "conftest.py").read_text(encoding="utf-8")
    assert "CAYU_MEMORY_EVIDENCE_KEY" not in conftest


def test_generated_agent_test_closes_the_app_it_builds(tmp_path: Path) -> None:
    # Closing the app releases what its sessions allocated, such as a Docker
    # sandbox container, so repeated test runs don't leave containers behind.
    assert main(["new", "closes", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "closes"
    source = (project / "tests" / "test_agent.py").read_text(encoding="utf-8")
    assert "async with build_app(" in source
    assert "            knowledge_store=InMemoryKnowledgeStore(),\n" in source
    formatted = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--isolated", "--check", "-"],
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert formatted.returncode == 0, formatted.stdout + formatted.stderr

    spec = importlib.util.spec_from_file_location(
        "closes_test_agent", project / "tests/test_agent.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    built: list[CayuApp] = []
    with project_context(project):
        spec.loader.exec_module(module)
        build_app = module.build_app

        def recording_build_app(**options):
            app = build_app(**options)
            built.append(app)
            return app

        module.build_app = recording_build_app
        module.test_agent_runs_through_the_runtime()

    assert len(built) == 1
    assert built[0].lifecycle_state == "closed"


def test_a_real_run_into_an_existing_scaffold_reports_a_non_empty_target(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["new", "existing", "--dir", str(tmp_path), "--json"]) == 0
    capsys.readouterr()

    # A different request into the published project used to fail with an
    # internal publication-receipt error; it is simply a non-empty target.
    result = main(["new", "existing", "--dir", str(tmp_path), "--provider", "anthropic", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert result == 1
    assert payload["error"]["code"] == "TARGET_NOT_EMPTY"
    # The identical request still settles as an authenticated retry.
    assert main(["new", "existing", "--dir", str(tmp_path), "--json"]) == 0


@pytest.mark.parametrize("preset", ["agent", "service", "coding", "b2b"])
def test_presets_with_evals_declare_valid_compass_objectives(tmp_path: Path, preset: str) -> None:
    from cayu.cli.scaffold import project_files
    from cayu.evals import load_project_improvement, validate_project_improvement

    files = project_files("objectives-agent", preset=preset)
    for relative, content in files.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(content, encoding="utf-8")

    declaration = load_project_improvement(tmp_path)

    # A web dependency install creates executable links outside the source.
    commands = tmp_path / "web/node_modules/.bin"
    commands.mkdir(parents=True, exist_ok=True)
    (commands / "builder").symlink_to("../builder/bin.js")
    surface = declaration.objectives.mutable_surfaces
    # No preset has a tool that pauses for approval, so none needs a mandatory control.
    assert declaration.objectives.mandatory_controls == ()
    assert surface.scope == "whole_agent"
    assert surface.body_paths == ()
    assert surface.protected_paths == ()
    assert not surface.model_per_step and not surface.execution_profile
    assert not declaration.allows_body_path("web/node_modules/builder/bin.js")
    assert declaration.allows_body_path("new_module.py")
    assert declaration.allows_body_path("prompts/new.md")
    assert not declaration.allows_body_path("evals/agent.py")
    assert declaration.config.objectives == "cayu-objectives.toml"
    assert declaration.config.eval_targets == ("evals.agent:build_eval",)
    assert [entry.suite_id for entry in declaration.objectives.correctness_floor] == [
        "agent-output"
    ]
    assert validate_project_improvement(declaration) == ()
    assert "evals/agent_scorer.py" in files
    assert list(declaration.config.host_scorers) == ["evals.agent:build_eval"]
    assert list(declaration.config.held_out) == ["evals.agent:build_eval"]
    assert "cayu guide improvable-agents" in files["AGENTS.md"]


@pytest.mark.parametrize("preset", ["agent", "service", "coding", "b2b"])
def test_generated_eval_runs_its_agent_in_a_workflow(preset: str, tmp_path: Path) -> None:
    """A host scorer decides a case only when a workflow ran it."""
    from cayu.cli.scaffold import project_files

    for relative, content in project_files("workflow-agent", preset=preset).items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(content, encoding="utf-8")
    # The coding preset works in a Git repository.
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    program = (
        "import asyncio\n"
        "from cayu.evals import run_workflow_eval_suite\n"
        "from evals.agent import build_eval\n"
        "plan = build_eval()\n"
        "run = asyncio.run(run_workflow_eval_suite(plan.workflow_target, plan.suite))\n"
        "print([(case.case_id, case.status.value) for case in run.cases])\n"
    )
    environment = {**os.environ, "CAYU_MEMORY_EVIDENCE_KEY": "k" * 32, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == str(
        [("returns-output", "passed"), ("returns-output-reworded", "passed")]
    )


@pytest.mark.parametrize("preset", ["agent", "service", "coding", "b2b"])
def test_generated_host_scorer_decides_every_case_from_the_recorded_output(
    preset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.cli.scaffold import project_files
    from cayu.evals import EvalOutcome, Trajectory, evaluate_assertions

    files = project_files("scored-agent", preset=preset)
    split = tomllib.loads(files["evals/private/held-out.toml"])
    cases = re.findall(r'^    "([a-z-]+)": "', files["evals/agent.py"], re.MULTILINE)
    # A split needs a sealed case and a development case.
    assert set(split["sealed"]) < set(cases)
    assert split["submission_limit"] == 2
    for relative in (path for path in files if path.startswith("evals/")):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(files[relative], encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "evals", raising=False)
    monkeypatch.delitem(sys.modules, "evals.agent_scorer", raising=False)
    scorer = importlib.import_module("evals.agent_scorer")

    async def outcomes(output: str) -> dict[str, list[EvalOutcome]]:
        decided = {}
        for case_id, checks in scorer.build_scorer().items():
            assert all(check.reads_final_output_only for check in checks)
            results = await evaluate_assertions(
                Trajectory(final_output=output), tuple(checks), suite_id="s", case_id=case_id
            )
            decided[case_id] = [result.outcome for result in results]
        return decided

    assert asyncio.run(outcomes("Agent result.")) == {case: [EvalOutcome.PASSED] for case in cases}
    assert asyncio.run(outcomes("Something else.")) == {
        case: [EvalOutcome.FAILED] for case in cases
    }
    # Where the reference is withheld, the eval's own check leaves the case to the scorer.
    (tmp_path / "evals/private/expected-output.json").unlink()
    check = scorer.ExpectedOutput(cases[0])
    [result] = asyncio.run(
        evaluate_assertions(Trajectory(final_output="x"), (check,), suite_id="s", case_id="c")
    )
    assert result.outcome is EvalOutcome.UNAVAILABLE


def test_a_project_without_evals_gets_no_objectives() -> None:
    from cayu.cli.scaffold import project_files

    files = project_files("objectives-agent", without_capabilities=("evals",))

    assert "cayu-objectives.toml" not in files
    assert "improvement" not in tomllib.loads(files["pyproject.toml"])["tool"]["cayu"]


def test_scaffold_declares_the_starter_model_as_a_model_slot(tmp_path, monkeypatch):
    assert main(["new", "myproj", "--dir", str(tmp_path), "--provider", "anthropic"]) == 0
    project = tmp_path / "myproj"
    monkeypatch.setenv("CAYU_PROVIDER", "anthropic")
    monkeypatch.delenv("CAYU_MODEL", raising=False)
    with project_context(project):
        module = importlib.import_module("app")
        app = module.build_app(
            provider=ScriptedModelProvider([], name="anthropic"),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        agent = app.describe().agents[0]
        assert agent.model_slot == "primary"
        assert [slot.declaration() for slot in app.model_slots()] == [
            {"name": "primary", "default": "claude-sonnet-4-6", "label": "Primary model"}
        ]
        settings = {item["key"]: item for item in app.managed_settings_schema()["settings"]}
        assert f"agent.{agent.name}.model" not in settings
        assert "config.run.max_steps" in settings
    registration = (project / "agents/registration.py").read_text()
    assert "model_setting" not in registration
    assert 'app.require_model("primary"' in registration


@pytest.mark.parametrize(
    ("project_name", "agent_name"), [("MyProj", "MyProj"), ("longproj", "a" * 130)]
)
def test_scaffold_with_any_agent_name_uses_the_primary_model_slot(
    tmp_path, monkeypatch, project_name, agent_name
):
    arguments = ["new", project_name, "--dir", str(tmp_path), "--provider", "anthropic"]
    assert main([*arguments, "--agent-name", agent_name]) == 0
    project = tmp_path / project_name
    monkeypatch.setenv("CAYU_PROVIDER", "anthropic")
    with project_context(project):
        module = importlib.import_module("app")
        app = module.build_app(
            provider=ScriptedModelProvider([], name="anthropic"),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        )
        assert app.describe().agents[0].name == agent_name
        assert app.describe().agents[0].model_slot == "primary"
        assert not any(key.startswith("agent.") for key in (s.key for s in app.managed_settings()))
