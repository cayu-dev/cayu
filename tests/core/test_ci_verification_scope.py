from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[2]
_SELECTOR = runpy.run_path(str(_ROOT / "scripts" / "select_ci_jobs.py"))
VerificationScope = _SELECTOR["VerificationScope"]
select_pull_request_jobs = _SELECTOR["select_pull_request_jobs"]


def test_unrelated_pull_request_keeps_expensive_jobs_skipped() -> None:
    assert select_pull_request_jobs(
        [
            "docs/runtime-contracts.md",
            "src/cayu/providers/openai.py",
            "tests/core/test_search_text_tool.py",
        ]
    ) == VerificationScope(
        dashboard=False,
        release_artifacts=False,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )


def test_sqlite_regression_path_selects_only_cross_version_lane() -> None:
    expected = VerificationScope(
        dashboard=False,
        release_artifacts=False,
        sqlite_cancellation=True,
        fault_injection=True,
        generated_projects=False,
        docker_coding=False,
    )
    assert select_pull_request_jobs(["tests/examples/test_sqlite_example_paths.py"]) == expected
    assert select_pull_request_jobs(["src/cayu/_task_wait.py"]) == expected
    assert select_pull_request_jobs(["tests/core/test_task_wait.py"]) == expected
    assert select_pull_request_jobs(["tests/core/test_subagent_cancellation.py"]) == expected
    assert select_pull_request_jobs(["tests/runtime/runtime_environment_support.py"]) == expected
    assert select_pull_request_jobs(["tests/runtime/runtime_provider_support.py"]) == expected
    assert select_pull_request_jobs(["tests/runtime/runtime_session_support.py"]) == expected
    assert (
        select_pull_request_jobs(["tests/runtime/test_runtime_environment_cleanup.py"]) == expected
    )


def test_runtime_change_selects_sqlite_dashboard_and_fault_injection_lanes() -> None:
    assert select_pull_request_jobs(["src/cayu/sessions/base.py"]) == VerificationScope(
        dashboard=True,
        release_artifacts=False,
        sqlite_cancellation=True,
        fault_injection=True,
        generated_projects=False,
        docker_coding=True,
    )


@pytest.mark.parametrize(
    "path",
    [
        "src/cayu/runtime/_session_engine.py",
        "src/cayu/tasks/worker.py",
        "src/cayu/storage/sqlite.py",
        "src/cayu/sessions/memory.py",
        "src/cayu/applications.py",
        "src/cayu/_application_task_creation.py",
        "src/cayu/approvals/tools.py",
        "src/cayu/tools/rounds.py",
        "src/cayu/budgets/limits.py",
        "tests/runtime/runtime_provider_support.py",
        "tests/fault_injection/harness.py",
    ],
)
def test_runtime_store_and_harness_changes_select_fault_injection(path: str) -> None:
    assert select_pull_request_jobs([path]).fault_injection


def test_dashboard_contract_changes_select_dashboard_and_release_artifact_lanes() -> None:
    assert select_pull_request_jobs(["dashboard/src/api.ts"]) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )

    dashboard_only = VerificationScope(
        dashboard=True,
        release_artifacts=False,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )
    assert select_pull_request_jobs(["scripts/generate_dashboard_api_types.py"]) == dashboard_only
    assert select_pull_request_jobs(["src/cayu/artifacts/base.py"]) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )
    assert select_pull_request_jobs(["src/cayu/evals/corpus.py"]) == VerificationScope(
        dashboard=True,
        release_artifacts=False,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=True,
    )
    assert select_pull_request_jobs(["tests/browser_client/client.test.mjs"]) == dashboard_only
    assert select_pull_request_jobs(["src/cayu/server/browser_client/client.js"]) == dashboard_only
    # The web app templates, the generic app, its layers and their builds, and how they
    # compose, are built and checked in the dashboard job, which has Node, and ship in the
    # package. Generated projects build them too.
    for path in (
        "src/cayu/cli/templates/app_web/src/main.tsx",
        "src/cayu/cli/templates/app_web_operators/src/agent/task-runs.tsx",
        "src/cayu/cli/templates/app_web_conversations/src/agent/cayu.ts",
        "src/cayu/cli/templates/app_web_organizations/src/agent/members.tsx",
        "src/cayu/cli/templates/app_web_knowledge/src/generated/knowledge/index.tsx",
        "src/cayu/cli/templates/app_web_builds/operators+knowledge/index.html",
        "src/cayu/cli/scaffold_app_web.py",
    ):
        assert select_pull_request_jobs([path]) == VerificationScope(
            dashboard=True,
            release_artifacts=True,
            sqlite_cancellation=False,
            fault_injection=False,
            generated_projects=True,
            docker_coding=False,
        )
    assert select_pull_request_jobs(["scripts/build_app_web.py"]) == VerificationScope(
        dashboard=True,
        release_artifacts=False,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=True,
        docker_coding=False,
    )
    assert select_pull_request_jobs([".gitattributes"]) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )


def test_release_input_selects_only_release_artifact_lane() -> None:
    expected = VerificationScope(
        dashboard=False,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )
    assert select_pull_request_jobs(["LICENSE"]) == expected
    assert select_pull_request_jobs(["README.md"]) == expected
    assert select_pull_request_jobs(["docs/release-notes.md"]) == expected
    assert select_pull_request_jobs(["examples/dashboard_behavior_live.py"]) == expected
    assert select_pull_request_jobs(["examples/dashboard_eval_authoring.py"]) == expected
    assert select_pull_request_jobs(["examples/dashboard_eval_settings.py"]) == expected
    assert select_pull_request_jobs(["examples/dashboard_eval_recovery.py"]) == expected
    assert (
        select_pull_request_jobs(["examples/fixtures/dashboard-memory-report-request.json"])
        == expected
    )
    assert select_pull_request_jobs(["examples/dashboard_eval_boundaries.py"]) == expected
    assert select_pull_request_jobs(["examples/dashboard_eval_editor_layout.py"]) == expected
    assert select_pull_request_jobs(["examples/dashboard_eval_suite_pages.py"]) == expected
    assert select_pull_request_jobs(["examples/evals_judge_calibration_live.py"]) == expected
    assert select_pull_request_jobs(["examples/evals_release_acceptance_live.py"]) == expected
    assert select_pull_request_jobs(["scripts/extract_release_notes.py"]) == expected
    assert select_pull_request_jobs(["scripts/verify_release_state.py"]) == expected
    assert select_pull_request_jobs(["scripts/smoke_built_wheel_serve.py"]) == expected
    assert select_pull_request_jobs(["scripts/verify_release_sidecar_artifacts.sh"]) == expected
    assert select_pull_request_jobs(["scripts/smoke_built_wheel_doctor.py"]) == expected
    assert select_pull_request_jobs(["scripts/report_distribution_size.py"]) == expected
    assert select_pull_request_jobs(["src/cayu/support_bundles.py"]) == expected
    assert select_pull_request_jobs(["src/cayu/_support_bundle_staging.py"]) == expected
    assert select_pull_request_jobs(
        ["src/cayu/runtime/system_diagnostics.py"]
    ) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=True,
        fault_injection=True,
        generated_projects=False,
        docker_coding=True,
    )
    assert select_pull_request_jobs(["tests/cli/test_scaffold_docker_live.py"]) == expected
    assert select_pull_request_jobs(["src/cayu/guides/evals-first.md"]) == expected
    assert select_pull_request_jobs(["src/cayu/artifacts/settlement.py"]) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )
    assert select_pull_request_jobs(
        ["src/cayu/server/dashboard/THIRD_PARTY_LICENSES.md"]
    ) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )


def test_cloud_cli_changes_select_release_artifact_lane() -> None:
    expected = VerificationScope(
        dashboard=False,
        release_artifacts=True,
        sqlite_cancellation=False,
        fault_injection=False,
        generated_projects=False,
        docker_coding=False,
    )
    assert select_pull_request_jobs(["src/cayu/cli/cloud.py"]) == expected
    assert select_pull_request_jobs(["src/cayu/cli/_cloud_project.py"]) == expected


def test_dependency_or_scope_changes_fail_open() -> None:
    all_jobs = VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=True,
        fault_injection=True,
        generated_projects=True,
        docker_coding=True,
    )
    assert select_pull_request_jobs(["pyproject.toml"]) == all_jobs
    assert select_pull_request_jobs([".github/workflows/ci.yml"]) == all_jobs
    assert (
        select_pull_request_jobs([".github/actions/install-system-packages/action.yml"]) == all_jobs
    )
    assert select_pull_request_jobs(["scripts/package_ci_steps.yml"]) == all_jobs
    assert select_pull_request_jobs(["scripts/run_ci.py"]) == all_jobs
    assert select_pull_request_jobs(["scripts/select_ci_jobs.py"]) == all_jobs
    assert select_pull_request_jobs(["tests/core/test_local_ci.py"]) == all_jobs


def test_github_outputs_are_stable_lowercase_booleans() -> None:
    assert VerificationScope(
        dashboard=True,
        release_artifacts=False,
        sqlite_cancellation=True,
        fault_injection=False,
        generated_projects=False,
        docker_coding=True,
    ).render_github_outputs() == (
        "dashboard=true\nrelease_artifacts=false\nsqlite_cancellation=true\nfault_injection=false"
        "\ngenerated_projects=false\ndocker_coding=true"
    )


@pytest.mark.parametrize(
    "canonical",
    [
        canonical
        for original, canonical in json.loads(
            (_ROOT / "docs/public-api-migration.json").read_text()
        ).items()
        if original.startswith("cayu.runtime.")
    ],
)
def test_relocated_runtime_implementations_keep_runtime_ci_coverage(canonical: str) -> None:
    scope = select_pull_request_jobs(["src/" + canonical.replace(".", "/") + ".py"])
    assert scope.dashboard
    assert scope.sqlite_cancellation


@pytest.mark.parametrize(
    "path",
    [
        "src/cayu/_exports.py",
        "src/cayu/sessions/__init__.pyi",
        "src/cayu/tools/__init__.py",
        "docs/public-api-migration.json",
        "docs/public-api-packages.json",
    ],
)
def test_public_export_and_layout_changes_select_all_contract_lanes(path: str) -> None:
    assert select_pull_request_jobs([path]) == VerificationScope(
        dashboard=True,
        release_artifacts=True,
        sqlite_cancellation=True,
        fault_injection=True,
        # The layout inventories define CI scope, so they select every job.
        generated_projects=path.startswith("docs/"),
        docker_coding=True,
    )


@pytest.mark.parametrize(
    "package",
    [
        "approvals",
        "budgets",
        "context",
        "egress",
        "memory",
        "observability",
        "sessions",
        "tasks",
        "tools",
        "verification",
        "workspaces",
    ],
)
@pytest.mark.parametrize("helper", ["new_helper.py", "internal/new_helper.py"])
def test_new_concept_helpers_keep_runtime_ci_coverage(package: str, helper: str) -> None:
    assert select_pull_request_jobs([f"src/cayu/{package}/{helper}"]) == VerificationScope(
        dashboard=True,
        release_artifacts=False,
        sqlite_cancellation=True,
        fault_injection=True,
        generated_projects=False,
        docker_coding=package in {"sessions", "workspaces"},
    )


@pytest.mark.parametrize(
    "path",
    [
        "src/cayu/cli/scaffold.py",
        "src/cayu/cli/scaffold_ci.py",
        "src/cayu/cli/scaffold_organizations.py",
        "src/cayu/memberships/postgres.py",
        "src/cayu/cli/_scaffold_test_tools.py",
        "src/cayu/cli/coding_composition.py",
        "src/cayu/cli/templates/app_web/package.json",
        "tests/fixtures/preset_trees/agent.json",
        "tests/fixtures/b2b_tree.json",
        "scripts/check_generated_project.py",
    ],
)
def test_scaffold_changes_select_the_generated_projects(path: str) -> None:
    assert select_pull_request_jobs([path]).generated_projects


def test_other_cli_changes_leave_the_generated_projects_to_main() -> None:
    assert not select_pull_request_jobs(["src/cayu/cli/cloud.py"]).generated_projects
    assert not select_pull_request_jobs(["src/cayu/server/app.py"]).generated_projects


@pytest.mark.parametrize(
    "path",
    [
        "scripts/docker-coding-test.Dockerfile",
        "src/cayu/environments/docker_coding.py",
        "src/cayu/workspaces/local.py",
        "src/cayu/runners/docker.py",
        "src/cayu/evals/workflow.py",
        "src/cayu/runtime/_environment_lifecycle.py",
        "src/cayu/sessions/recovery.py",
        "src/cayu/applications.py",
        "src/cayu/_coding_product_authority.py",
        "src/cayu/_filesystem_lock.py",
        "src/cayu/immutable_inputs.py",
        "tests/environments/test_docker_late_copy_back.py",
        "tests/environments/test_docker_coding_live.py",
        "tests/evals/test_workflow_eval_target_docker_live.py",
        "tests/docker_toolchain.py",
    ],
)
def test_docker_coding_changes_select_real_container_lane(path: str) -> None:
    assert select_pull_request_jobs([path]).docker_coding


@pytest.mark.parametrize(
    "path",
    [
        "docs/runtime-qualification.md",
        "src/cayu/providers/openai.py",
        "src/cayu/cli/cloud.py",
        "dashboard/src/api.ts",
    ],
)
def test_unrelated_changes_skip_real_container_lane(path: str) -> None:
    assert not select_pull_request_jobs([path]).docker_coding
