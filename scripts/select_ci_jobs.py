from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

_SCOPE_DEFINITION_PATHS = {
    ".github/actions/install-system-packages/action.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/qualification.yml",
    "scripts/package_ci_steps.yml",
    "scripts/run_ci.py",
    "scripts/ci_shard_plan.py",
    "scripts/select_ci_jobs.py",
    "docs/public-api-migration.json",
    "docs/public-api-packages.json",
    "tests/core/test_ci_verification_scope.py",
    "tests/core/test_local_ci.py",
}
_SHARED_DEPENDENCY_PATHS = {
    "pyproject.toml",
    "uv.lock",
}
# Derive migrated ownership from the same inventory checked by release validation.
_ROOT = Path(__file__).resolve().parents[1]
_PUBLIC_MOVES = json.loads((_ROOT / "docs/public-api-migration.json").read_text())
_PUBLIC_PACKAGES = json.loads((_ROOT / "docs/public-api-packages.json").read_text())
_RELOCATED_RUNTIME_PATHS = {
    "src/" + canonical.replace(".", "/") + ".py"
    for original, canonical in _PUBLIC_MOVES.items()
    if original.startswith("cayu.runtime.")
}
_RELOCATED_CORE_PATHS = {
    "src/" + canonical.replace(".", "/") + ".py"
    for original, canonical in _PUBLIC_MOVES.items()
    if original.startswith("cayu.core.")
}
# A concept owns future helpers too, not just files listed in the migration.
# Root-level concepts remain exact paths so unrelated modules stay selective.
_RUNTIME_CONCEPT_PREFIXES = tuple(
    sorted(
        {path.rsplit("/", 1)[0] + "/" for path in _RELOCATED_RUNTIME_PATHS if path.count("/") > 2}
        | {"src/cayu/verification/"}
    )
)
_CORE_CONCEPT_PREFIXES = tuple(
    sorted({path.rsplit("/", 1)[0] + "/" for path in _RELOCATED_CORE_PATHS if path.count("/") > 2})
)
_PUBLIC_EXPORT_PATHS = {
    "src/" + package.replace(".", "/") + "/" + filename
    for package in _PUBLIC_PACKAGES
    for filename in ("__init__.py", "__init__.pyi", "_exports.py")
}
_SQLITE_EXACT_PATHS = {
    "src/cayu/_task_wait.py",
    "tests/core/test_runtime.py",
    "tests/core/test_runtime_event_emission_characterization.py",
    "tests/core/test_runtime_event_writer.py",
    "tests/core/test_subagent_cancellation.py",
    "tests/core/test_task_wait.py",
    "tests/core/test_verified_task_worker.py",
}
# The fault-injection scenarios run CayuApp over the Runtime, so they cover the
# SQLite cancellation lane's Runtime inventory (including tests/runtime/, whose
# provider support the harness imports) plus CayuApp's helpers and the harness.
_FAULT_INJECTION_PREFIXES = (
    "src/cayu/_application_",
    "tests/fault_injection/",
)
_DASHBOARD_EXACT_PATHS = {
    ".gitattributes",
    "scripts/build_app_web.py",
    "scripts/build_dashboard.py",
    "scripts/generate_dashboard_api_types.py",
    "src/cayu/_dashboard_artifacts.py",
    "src/cayu/_server_contract_version.py",
    "src/cayu/_validation.py",
    # How the web app templates compose, which scripts/build_app_web.py builds.
    "src/cayu/cli/scaffold_app_web.py",
}
# What `cayu new` writes, and what proves it: the generated projects' matrix
# (scripts/check_generated_project.py) runs when one changes. A change elsewhere in Cayu that
# breaks a generated project shows on main, where every gate runs.
_GENERATED_PROJECT_PREFIXES = (
    "src/cayu/cli/scaffold",
    "src/cayu/cli/_scaffold",
    "src/cayu/cli/templates/",
    # Generated organizations projects import it instead of carrying copies.
    "src/cayu/memberships/",
    "src/cayu/app_database/",
    "tests/fixtures/preset_trees/",
)
_GENERATED_PROJECT_EXACT_PATHS = {
    "scripts/build_app_web.py",
    "scripts/check_generated_project.py",
    "src/cayu/cli/coding_composition.py",
    # The generated CI's PostgreSQL image, and the server the matrix starts with it.
    "src/cayu/cli/dev_postgres.py",
    "tests/fixtures/b2b_tree.json",
}
_DOCKER_CODING_PREFIXES = (
    "src/cayu/environments/",
    "src/cayu/evals/",
    "src/cayu/runners/",
    "src/cayu/runtime/",
    "src/cayu/sessions/",
    "src/cayu/storage/",
    "src/cayu/workflows/",
    "src/cayu/workspaces/",
    "tests/environments/",
    "tests/runners/",
)
_DOCKER_CODING_EXACT_PATHS = {
    "scripts/docker-coding-test.Dockerfile",
    "src/cayu/_application_environment_maintenance.py",
    "src/cayu/_application_environment_registry.py",
    "src/cayu/_application_session_abandonment.py",
    "src/cayu/_coding_product_authority.py",
    "src/cayu/_filesystem_lock.py",
    "src/cayu/_workspace_mutation.py",
    "src/cayu/applications.py",
    "src/cayu/immutable_inputs.py",
    "tests/core/late_copy_back_support.py",
    "tests/core/test_late_copy_back.py",
    "tests/docker_toolchain.py",
    "tests/evals/test_workflow_eval_target_docker_live.py",
}
_RELEASE_EXACT_PATHS = {
    ".gitattributes",
    "LICENSE",
    "NOTICE",
    "README.md",
    "docs/release-notes.md",
    "examples/dashboard_behavior_live.py",
    "examples/dashboard_role_access.py",
    "examples/dashboard_session_journey.py",
    "examples/dashboard_eval_authoring.py",
    "examples/dashboard_eval_settings.py",
    "examples/dashboard_eval_recovery.py",
    "examples/fixtures/dashboard-memory-report-request.json",
    "examples/dashboard_eval_boundaries.py",
    "examples/dashboard_eval_editor_layout.py",
    "examples/dashboard_eval_suite_pages.py",
    "examples/evals_judge_calibration_live.py",
    "examples/evals_release_acceptance_live.py",
    "pyproject.toml",
    "scripts/check_release_artifacts.py",
    "scripts/build_dashboard_source_bundle.py",
    "scripts/check_ejected_dashboard_build.py",
    "scripts/extract_release_notes.py",
    "scripts/generate_sidecar_manifest.py",
    "scripts/report_distribution_size.py",
    "scripts/smoke_ejected_dashboard.py",
    "scripts/smoke_built_wheel_serve.py",
    "scripts/verify_release_sidecar_artifacts.sh",
    "scripts/smoke_built_wheel_doctor.py",
    "scripts/verify_release_state.py",
    "src/cayu/_server_contract_version.py",
    "src/cayu/_support_bundle_staging.py",
    "src/cayu/runtime/system_diagnostics.py",
    "src/cayu/server/dashboard/THIRD_PARTY_LICENSES.md",
    "src/cayu/support_bundles.py",
    "tests/cli/test_scaffold_docker_live.py",
    "uv.lock",
}


@dataclass(frozen=True)
class VerificationScope:
    dashboard: bool
    release_artifacts: bool
    sqlite_cancellation: bool
    fault_injection: bool
    generated_projects: bool
    docker_coding: bool

    def render_github_outputs(self) -> str:
        return "\n".join(
            (
                f"dashboard={str(self.dashboard).lower()}",
                f"release_artifacts={str(self.release_artifacts).lower()}",
                f"sqlite_cancellation={str(self.sqlite_cancellation).lower()}",
                f"fault_injection={str(self.fault_injection).lower()}",
                f"generated_projects={str(self.generated_projects).lower()}",
                f"docker_coding={str(self.docker_coding).lower()}",
            )
        )


def select_pull_request_jobs(changed_paths: Iterable[str]) -> VerificationScope:
    paths = {_normalize_path(path) for path in changed_paths}
    scope_definition_changed = bool(paths & _SCOPE_DEFINITION_PATHS)
    dependency_changed = bool(paths & _SHARED_DEPENDENCY_PATHS)
    return VerificationScope(
        dashboard=scope_definition_changed
        or dependency_changed
        or any(_affects_dashboard(path) for path in paths),
        release_artifacts=scope_definition_changed
        or any(_affects_release_artifacts(path) for path in paths),
        sqlite_cancellation=scope_definition_changed
        or dependency_changed
        or any(_affects_sqlite_cancellation(path) for path in paths),
        fault_injection=scope_definition_changed
        or dependency_changed
        or any(_affects_fault_injection(path) for path in paths),
        generated_projects=scope_definition_changed
        or dependency_changed
        or any(_affects_generated_projects(path) for path in paths),
        docker_coding=scope_definition_changed
        or dependency_changed
        or any(_affects_docker_coding(path) for path in paths),
    )


def _affects_sqlite_cancellation(path: str) -> bool:
    return (
        path in _PUBLIC_EXPORT_PATHS
        or path in _SQLITE_EXACT_PATHS
        or path in _RELOCATED_RUNTIME_PATHS
        or path.startswith(_RUNTIME_CONCEPT_PREFIXES)
        or path.startswith(("src/cayu/runtime/", "src/cayu/storage/", "tests/runtime/"))
        or (
            path.startswith("tests/")
            and any(component in path for component in ("sqlite", "session_store"))
        )
    )


def _affects_fault_injection(path: str) -> bool:
    return _affects_sqlite_cancellation(path) or path.startswith(_FAULT_INJECTION_PREFIXES)


def _affects_generated_projects(path: str) -> bool:
    return path in _GENERATED_PROJECT_EXACT_PATHS or path.startswith(_GENERATED_PROJECT_PREFIXES)


def _affects_docker_coding(path: str) -> bool:
    return (
        path in _PUBLIC_EXPORT_PATHS
        or path in _DOCKER_CODING_EXACT_PATHS
        or path.startswith(_DOCKER_CODING_PREFIXES)
    )


def _affects_dashboard(path: str) -> bool:
    return path in (
        _DASHBOARD_EXACT_PATHS
        | _RELOCATED_RUNTIME_PATHS
        | _RELOCATED_CORE_PATHS
        | _PUBLIC_EXPORT_PATHS
    ) or path.startswith(
        _RUNTIME_CONCEPT_PREFIXES
        + _CORE_CONCEPT_PREFIXES
        + (
            "dashboard/",
            "src/cayu/artifacts/",
            # The web app templates: the generic app, the layers on top of it, and the
            # committed build of each composition.
            "src/cayu/cli/templates/app_web/",
            "src/cayu/cli/templates/app_web_builds/",
            "src/cayu/cli/templates/app_web_conversations/",
            "src/cayu/cli/templates/app_web_knowledge/",
            "src/cayu/cli/templates/app_web_operators/",
            "src/cayu/cli/templates/app_web_organizations/",
            "src/cayu/core/",
            "src/cayu/data/dashboard_parts/",
            "src/cayu/evals/",
            "src/cayu/runtime/",
            "src/cayu/server/",
            "src/cayu/storage/",
            "tests/browser_client/",
            "tests/dashboard_parts_consumer/",
            "tests/server/",
        )
    )


def _affects_release_artifacts(path: str) -> bool:
    if path in _RELEASE_EXACT_PATHS or path in _PUBLIC_EXPORT_PATHS:
        return True
    if path.startswith(
        (
            "dashboard/",
            "maintenance/model_catalog/",
            "src/cayu/artifacts/",
            "src/cayu/cli/",
            "src/cayu/data/",
            "src/cayu/guides/",
        )
    ):
        return True
    return (
        path.startswith("src/cayu/")
        and ("dashboard" in path or "lambda_microvm" in path or "manifest" in path)
    ) or (
        path.startswith("examples/aws/")
        and ("lambda_microvm" in path or path.startswith("examples/aws/lambda_microvm"))
    )


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./")


def _changed_paths(base_sha: str, head_sha: str) -> list[str]:
    completed = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            f"{base_sha}...{head_sha}",
        ],
        check=True,
        capture_output=True,
    )
    return [path.decode(errors="surrogateescape") for path in completed.stdout.split(b"\0") if path]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select expensive CI jobs from pull-request changed paths."
    )
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    args = parser.parse_args(argv)
    scope = select_pull_request_jobs(_changed_paths(args.base_sha, args.head_sha))
    print(scope.render_github_outputs())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
