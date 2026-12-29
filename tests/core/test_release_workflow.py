from __future__ import annotations

import os
import re
import subprocess
import textwrap
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).parents[2]
_CI_WORKFLOW = _REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml"
_PYTHON_TESTS_WORKFLOW = _REPOSITORY_ROOT / ".github" / "workflows" / "python-tests.yml"
_NIGHTLY_WORKFLOW = _REPOSITORY_ROOT / ".github" / "workflows" / "nightly.yml"
_CI_RUNNER = _REPOSITORY_ROOT / "scripts" / "run_ci.py"
_PACKAGE_MANIFEST = _REPOSITORY_ROOT / "scripts" / "package_ci_steps.yml"
_TAG_VERIFIER = _REPOSITORY_ROOT / ".github" / "actions" / "verify-release-tag" / "action.yml"
_SYSTEM_PACKAGES = (
    _REPOSITORY_ROOT / ".github" / "actions" / "install-system-packages" / "action.yml"
)
_RELEASE_RUNBOOK = _REPOSITORY_ROOT / "docs" / "releasing.md"
_SIDECAR_VERIFIER = _REPOSITORY_ROOT / "scripts" / "verify_release_sidecar_artifacts.sh"
_COMMIT_PIN = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def _job_block(workflow: str, job_name: str) -> str:
    lines = workflow.splitlines()
    marker = f"  {job_name}:"
    start = lines.index(marker)
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("  ")
            and not lines[index].startswith("    ")
            and lines[index].endswith(":")
        ),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _action_references(block: str) -> list[str]:
    return re.findall(r"^\s+(?:- )?uses: ([^\s#]+)", block, flags=re.MULTILINE)


def _job_ids(workflow: str) -> set[str]:
    jobs = workflow.split("jobs:\n", 1)[1]
    return set(re.findall(r"^  ([a-z0-9_-]+):$", jobs, flags=re.MULTILINE))


def test_release_jobs_pin_every_external_action_to_immutable_commit() -> None:
    workflow = _CI_WORKFLOW.read_text()
    tests = _PYTHON_TESTS_WORKFLOW.read_text()
    test_references = [
        reference
        for job_name in (
            "test-collection",
            "test_shards",
            "test_specialists",
            "postgres_18",
            "codex_sdk",
        )
        for reference in _action_references(_job_block(tests, job_name))
        if not reference.startswith("./")
    ]
    assert test_references
    assert all(_COMMIT_PIN.fullmatch(reference) for reference in test_references)
    references = [
        reference
        for job_name in (
            "verification-scope",
            "static",
            "python-tests",
            "sqlite-cancellation",
            "fault-injection",
            "docker-coding",
            "package-build",
            "package",
            "release-qualification",
            "dashboard",
            "generated-projects",
            "publish",
            "github-release",
            "scaffold-check",
        )
        for reference in _action_references(_job_block(workflow, job_name))
        if not reference.startswith("./")
    ]

    assert references
    assert all(_COMMIT_PIN.fullmatch(reference) for reference in references), references


def test_pull_requests_and_manual_runs_keep_selected_high_value_gates() -> None:
    workflow = _CI_WORKFLOW.read_text()

    assert _job_ids(workflow) == {
        "verification-scope",
        "static",
        "python-tests",
        "sqlite-cancellation",
        "fault-injection",
        "docker-coding",
        "package-build",
        "package",
        "release-qualification",
        "dashboard",
        "generated-projects",
        "publish",
        "github-release",
        "scaffold-check",
    }
    for core_job in ("static", "python-tests"):
        assert "startsWith(github.ref, 'refs/tags/v')" not in _job_block(workflow, core_job)
    tests = _job_block(workflow, "python-tests")
    assert "uses: ./.github/workflows/python-tests.yml" in tests
    assert "&& 'sqlite' || 'all' }}" in tests
    scope = _job_block(workflow, "verification-scope")
    assert "python3 scripts/select_ci_jobs.py" in scope
    assert 'test "$EVENT_NAME" != "pull_request"' in scope
    for output in (
        "dashboard",
        "release_artifacts",
        "sqlite_cancellation",
        "fault_injection",
        "generated_projects",
        "docker_coding",
    ):
        assert f'echo "{output}=true"' in scope
        assert f"{output}: ${{{{ steps.scope.outputs.{output} }}}}" in scope


def test_core_ci_uses_balanced_required_shards_without_coverage() -> None:
    workflow = _PYTHON_TESTS_WORKFLOW.read_text()
    runner = _CI_RUNNER.read_text()
    plan = (_REPOSITORY_ROOT / "scripts" / "ci_shard_plan.py").read_text()
    shards = _job_block(workflow, "test_shards")
    specialists = _job_block(workflow, "test_specialists")

    qualification = _job_block(
        (_REPOSITORY_ROOT / ".github/workflows/qualification.yml").read_text(), "qualification"
    )

    mcp = _job_block(
        (_REPOSITORY_ROOT / ".github/workflows/mcp-conformance.yml").read_text(),
        "conformance-subset",
    )
    for job in (shards, specialists, qualification, mcp):
        assert "continue-on-error" not in job
    for job in (shards, specialists, qualification):
        # Only measured durations leave a test job.
        assert job.count("actions/upload-artifact@") == 1
        assert "name: test-durations-" in job
    assert "actions/upload-artifact@" not in mcp

    for job, packages in (
        (shards, "packages: ripgrep ffmpeg\n          commands: rg ffmpeg"),
        (specialists, "packages: ripgrep\n          commands: rg"),
        (qualification, "packages: ripgrep\n          commands: rg"),
    ):
        assert packages in job
        assert job.index(packages) < job.index("scripts/run_ci.py")

    # Matrices follow the caller's store mode; scripts/ci_shard_plan.py owns counts.
    matrix = shards.split("      matrix:", 1)[1].split("    env:", 1)[0]
    assert "github.event_name" not in matrix
    assert "timeout-minutes: 30" in shards
    assert "shard: ${{ fromJSON(inputs.stores == 'sqlite' && '[1, 2, 3," in shards
    assert "CAYU_TEST_STORES: ${{ inputs.stores }}" in shards
    assert "needs:" not in shards
    assert 'scripts/run_ci.py --lane general --shard "${{ matrix.shard }}"' in shards
    assert (
        '"not (stress or qualification or postgres or browser_docker or host_journey or fault_injection)"'
        in plan
    )
    assert '"postgres and not (stress or qualification or host_journey)"' in plan
    assert '"host_journey and not (stress or qualification)"' in plan
    assert '"stress or qualification"' in plan
    assert "-n 2" not in runner
    assert "--cov" not in runner
    assert "COVERAGE_FILE" not in runner

    assert "github.event_name == 'pull_request'" not in specialists
    assert "timeout-minutes: 30" in specialists
    assert "stress-process" not in specialists
    assert '"postgres-conformance-12"' in specialists
    assert '"postgres-conformance-13"' not in specialists
    assert "scripts/run_ci.py --lane specialist" in specialists
    assert '--specialist-lane "${{ matrix.lane }}"' in specialists
    assert '"host-journey"' in specialists
    assert "--cov" not in specialists
    assert "COVERAGE_FILE" not in specialists

    nightly = _NIGHTLY_WORKFLOW.read_text()
    assert "schedule:" in nightly and "workflow_dispatch:" in nightly
    assert "uses: ./.github/workflows/python-tests.yml" in nightly
    assert "stores: all" in nightly
    nightly_py311 = _job_block(nightly, "python-311-unit-tests")
    assert "continue-on-error" not in nightly_py311
    assert "vars.CI_RUNNER_GENERAL" in nightly_py311
    assert "vars.CI_RUNNER_SHARED" not in nightly_py311
    assert "timeout-minutes: 30" in nightly_py311
    assert "CAYU_TEST_STORES: sqlite" in nightly_py311
    assert "packages: ripgrep ffmpeg\n          commands: rg ffmpeg" in nightly_py311
    assert nightly_py311.index("packages: ripgrep ffmpeg") < nightly_py311.index(
        "scripts/run_ci.py"
    )
    assert 'scripts/run_ci.py --lane general --shard "${{ matrix.shard }}"' in nightly_py311
    assert "--python-version 3.11" in nightly_py311
    # Nightly Python 3.11 shards must not upload test-durations-* artifacts that would
    # collide with Python 3.14's full-store duration artifacts in the same workflow run.
    assert "actions/upload-artifact@" not in nightly_py311


def test_every_apt_install_uses_the_bounded_shared_mirror_step() -> None:
    step = "        timeout-minutes: 5\n        uses: ./.github/actions/install-system-packages\n"
    ci = _CI_WORKFLOW.read_text()
    tests = _PYTHON_TESTS_WORKFLOW.read_text()
    nightly = _NIGHTLY_WORKFLOW.read_text()
    qualification = (_REPOSITORY_ROOT / ".github/workflows/qualification.yml").read_text()
    for workflow, job in (
        (tests, "test_shards"),
        (tests, "test_specialists"),
        (nightly, "python-311-unit-tests"),
        (ci, "package-build"),
        (ci, "package"),
        (qualification, "qualification"),
    ):
        assert step in _job_block(workflow, job), job
    for path in (_REPOSITORY_ROOT / ".github/workflows").glob("*.yml"):
        assert "apt-get" not in path.read_text(), path.name


def test_every_dockerfile_download_retries_within_a_bound() -> None:
    dockerfiles = [
        path
        for path in _REPOSITORY_ROOT.glob("examples/**/Dockerfile*")
        if "curl " in path.read_text()
    ]
    assert dockerfiles
    for path in dockerfiles:
        text = path.read_text()
        downloads = re.findall(r"[^\n]*curl -fsSL[^\n]*", text)
        assert downloads, path
        for download in downloads:
            for option in (
                "timeout 300 curl",
                "--retry 5",
                "--retry-all-errors",
                "--max-time 50",
            ):
                assert option in download, (path, download)


def test_shared_apt_step_stops_downloading_before_every_callers_step_limit() -> None:
    action = _SYSTEM_PACKAGES.read_text()
    [stop_after] = re.findall(r'cayu-system-packages-started"\) \+ (\d+) \)\)', action)
    limits = set()
    for path in (_REPOSITORY_ROOT / ".github/workflows").glob("*.yml"):
        for step in path.read_text().split("      - ")[1:]:
            if "uses: ./.github/actions/install-system-packages" in step:
                limits.update(re.findall(r"timeout-minutes: (\d+)", step))
    # Each attempt is bounded and stopped before the caller's own limit, so a
    # stalled mirror ends in a retry or a reported error, not a step timeout.
    assert limits == {"5"}
    assert int(stop_after) < 5 * 60
    assert 'timeout --kill-after=5 "$budget"' in action
    assert "--download-only" in action


def test_shared_apt_step_rewrites_cloud_mirrors_in_all_ubuntu_source_formats() -> None:
    action = _SYSTEM_PACKAGES.read_text()
    [loop] = re.findall(r"for source in \\\n(.*?); do", action, flags=re.DOTALL)
    assert loop.split() == [
        "/etc/apt/sources.list",
        "\\",
        "/etc/apt/sources.list.d/ubuntu.sources",
        "\\",
        "/etc/apt/apt-mirrors.txt",
        "\\",
        "/etc/apt/apt-security-mirrors.txt",
    ]
    [rewrite] = re.findall(r"sudo sed -i -E '([^']+)' \"\$source\"", action)
    sources = (
        "deb http://us-west2.gce.archive.ubuntu.com/ubuntu noble main\n"
        "URIs: https://europe-west1.gce.archive.ubuntu.com/ubuntu\n"
        "URIs: http://azure.archive.ubuntu.com/ubuntu\n"
        "URIs: http://eastus2.azure.archive.ubuntu.com/ubuntu\n"
        "http://azure.archive.ubuntu.com/ubuntu\tpriority:1\n"
        "https://westeurope.azure.archive.ubuntu.com/ubuntu\tpriority:2\n"
        "URIs: http://azure.ports.ubuntu.com/ubuntu-ports\n"
        "URIs: https://packages.microsoft.com/ubuntu/24.04/prod\n"
    )
    rewritten = subprocess.run(
        ["sed", "-E", rewrite],
        input=sources,
        capture_output=True,
        text=True,
        check=True,
    )
    assert rewritten.stdout == (
        "deb https://archive.ubuntu.com/ubuntu noble main\n"
        "URIs: https://archive.ubuntu.com/ubuntu\n"
        "URIs: https://archive.ubuntu.com/ubuntu\n"
        "URIs: https://archive.ubuntu.com/ubuntu\n"
        "https://archive.ubuntu.com/ubuntu\tpriority:1\n"
        "https://archive.ubuntu.com/ubuntu\tpriority:2\n"
        "URIs: http://azure.ports.ubuntu.com/ubuntu-ports\n"
        "URIs: https://packages.microsoft.com/ubuntu/24.04/prod\n"
    )


def test_privileged_jobs_share_release_tag_verifier() -> None:
    workflow = _CI_WORKFLOW.read_text()
    publish = _job_block(workflow, "publish")
    github_release = _job_block(workflow, "github-release")

    for job, operation in (
        (publish, "uses: pypa/gh-action-pypi-publish@"),
        (github_release, "name: Create release with the published artifacts"),
    ):
        checkout = job.index("uses: actions/checkout@")
        download = job.index("uses: actions/download-artifact@")
        verifier = job.index("uses: ./.github/actions/verify-release-tag")
        privileged_operation = job.index(operation)
        assert checkout < download < verifier < privileged_operation
        assert "persist-credentials: false" in job[checkout:download]
        assert "uses: ./.github/actions/verify-release-tag" in job
        assert "gh api" not in job

    verifier = _TAG_VERIFIER.read_text()
    assert 'gh api "repos/$GITHUB_REPOSITORY/commits/$GITHUB_REF_NAME"' in verifier
    assert 'if test "$resolved" != "$GITHUB_SHA"' in verifier


def test_release_runbook_records_external_security_prerequisites() -> None:
    contributing = (_REPOSITORY_ROOT / "CONTRIBUTING.md").read_text()
    runbook = _RELEASE_RUNBOOK.read_text()
    runbook_words = " ".join(runbook.split())

    assert "docs/releasing.md" in contributing
    assert "`ci.yml`" in runbook
    assert "required reviewer" in runbook
    assert "self-approval disabled" in runbook
    assert "`v*` tag ruleset" in runbook
    assert "updates, deletion, and non-fast-forward changes" in runbook_words
    assert "Leave PR merges and release tags to a maintainer" in runbook
    assert "PYPI_PUBLISH_ENABLED" in runbook
    assert "matching, non-empty `## vX.Y.Z` section" in runbook
    assert "matching release-note section verbatim" in runbook_words
    assert "`## Unreleased`" in runbook
    assert "Never reuse a published version, move its tag, or edit its tagged release notes" in (
        runbook_words
    )
    assert "scripts/verify_release_state.py" in runbook
    assert "0.1.0a1" not in runbook


def test_release_workflow_gates_publish_and_reuses_validated_artifact() -> None:
    workflow = _CI_WORKFLOW.read_text()
    package_manifest = _PACKAGE_MANIFEST.read_text()
    package = _job_block(workflow, "package-build")
    publish = _job_block(workflow, "publish")
    github_release = _job_block(workflow, "github-release")

    assert package_manifest.count("scripts/smoke_built_wheel_doctor.py") == 1

    assert "timeout-minutes: 10" in package

    assert 'tags: ["v*"]' in workflow
    assert "!cancelled()" in publish
    assert "!failure()" in publish
    assert "startsWith(github.ref, 'refs/tags/v')" in publish
    assert "vars.PYPI_PUBLISH_ENABLED == 'true'" in publish
    assert (
        "needs: [static, python-tests, sqlite-cancellation, fault-injection, docker-coding, "
        "package-build, package, dashboard, generated-projects, release-qualification]" in publish
    )
    assert (
        "if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')" in github_release
    )
    assert "needs: [publish, package-build]" in github_release

    assert "prerelease: ${{ steps.release-package.outputs.prerelease }}" in package
    assert "id: release-package" in package
    assert "python3 scripts/run_ci.py --lane package" in package
    assert "publishing=(--publishing)" in package
    assert "Version(version).is_prerelease" in package_manifest
    assert "publishing: true\n    run: |\n      uv run --group nightly" in package_manifest
    upload = package.index("name: Upload release distribution")
    assert package.index("python3 scripts/run_ci.py --lane package") < upload
    assert "if:" not in package[upload:]
    assert "name: release-dist" in package[upload:]
    assert "path: dist/first/" in package[upload:]
    assert "continue-on-error" not in package[upload:]
    assert "retention-days: 3" in package[upload:]

    assert "name: release-dist" in publish
    assert "path: dist/" in publish
    assert "uv build" not in publish
    assert "pypa/gh-action-pypi-publish@" in publish

    assert "needs.package-build.outputs.prerelease" in github_release
    assert "--verify-tag" in github_release
    assert "--prerelease" in github_release
    assert "--latest=false" in github_release


def test_github_release_uses_curated_notes_for_the_exact_tag() -> None:
    github_release = _job_block(_CI_WORKFLOW.read_text(), "github-release")

    assert "python3 scripts/extract_release_notes.py" in github_release
    assert "--notes docs/release-notes.md" in github_release
    assert '--version "$GITHUB_REF_NAME"' in github_release
    assert '--output "$RUNNER_TEMP/release-notes.md"' in github_release
    assert '--notes-file "$RUNNER_TEMP/release-notes.md"' in github_release
    assert "--generate-notes" not in github_release


def test_release_artifact_job_enforces_tagged_note_immutability() -> None:
    package = _job_block(_CI_WORKFLOW.read_text(), "package-build")
    package_manifest = _PACKAGE_MANIFEST.read_text()

    checkout = package.index("uses: actions/checkout@")
    setup = package.index("uses: astral-sh/setup-uv@")
    # Tag publishing verifies immutable release state from full history.
    assert (
        "fetch-depth: ${{ (startsWith(github.ref, 'refs/tags/v') || env.PRIVATE_RELEASE_PR == 'true') && '0' || '1' }}"
        in package[checkout:setup]
    )
    assert "python3 scripts/run_ci.py --lane package" in package
    assert "uv run --no-project" in package_manifest
    assert "--offline" in package_manifest
    assert "--no-python-downloads" in package_manifest
    assert "--python 3.11" in package_manifest
    assert "python scripts/verify_release_state.py" in package_manifest
    assert "--notes docs/release-notes.md" in package_manifest


def test_selected_high_value_jobs_preserve_premerge_and_manual_contracts() -> None:
    workflow = _CI_WORKFLOW.read_text()
    runner = _CI_RUNNER.read_text()
    package_manifest = _PACKAGE_MANIFEST.read_text()
    sqlite = _job_block(workflow, "sqlite-cancellation")
    fault_injection = _job_block(workflow, "fault-injection")
    docker_coding = _job_block(workflow, "docker-coding")
    package = _job_block(workflow, "package-build")
    dashboard = _job_block(workflow, "dashboard")

    assert "needs: verification-scope" in sqlite
    assert "needs.verification-scope.outputs.sqlite_cancellation == 'true'" in sqlite
    assert "needs: verification-scope" in fault_injection
    assert "needs.verification-scope.outputs.fault_injection == 'true'" in fault_injection
    assert "scripts/run_ci.py --lane fault-injection" in fault_injection
    assert "needs: verification-scope" in docker_coding
    assert "needs.verification-scope.outputs.docker_coding == 'true'" in docker_coding
    assert "vars.CI_RUNNER_GENERAL" in docker_coding
    assert "timeout-minutes: 30" in docker_coding
    assert "scripts/run_ci.py --lane docker-coding" in docker_coding
    assert "--docker-coding-image" in docker_coding
    run_label = "cayu.docker_coding_run=${{ github.run_id }}-${{ github.run_attempt }}"
    assert f'--docker-coding-label "{run_label}"' in docker_coding
    cleanup = docker_coding.split("if: always()", 1)[1]
    assert f'docker ps -aq --filter "label={run_label}"' in cleanup
    assert "docker rm -f" in cleanup
    assert "docker image rm -f" in cleanup
    assert cleanup.index("docker rm -f") < cleanup.index("docker image rm -f")
    # Pull requests run the sample; every other event and release PRs every point.
    assert (
        "(github.event_name != 'pull_request' || "
        "needs.verification-scope.outputs.release_candidate == 'true') && "
        "'--exhaustive-fault-injection' || ''"
    ) in fault_injection
    assert (
        "timeout-minutes: ${{ (github.event_name != 'pull_request' || "
        "needs.verification-scope.outputs.release_candidate == 'true') && 90 || 40 }}"
    ) in fault_injection
    # The archives build beside the scope; the contracts consuming them wait for it.
    assert "needs:" not in package
    assert "needs: verification-scope" in dashboard
    assert "needs.verification-scope.outputs.dashboard == 'true'" in dashboard

    assert "scripts/run_ci.py --lane sqlite-cancellation" in sqlite
    assert "test_final_workspace_observer_restores_caller_cancellation_requests" in runner
    assert "test_delegated_stream_close_counts_checkpoint_cancellation_once" in runner
    assert "test_delegated_stream_close_distinguishes_restored_and_late_cancellation" in runner
    sidecar_verifier_command = "bash scripts/verify_release_sidecar_artifacts.sh"
    assert package_manifest.count(sidecar_verifier_command) == 1
    checks = _job_block(workflow, "package")
    assert "needs: [verification-scope, package-build]" in checks
    assert "needs.verification-scope.outputs.release_artifacts == 'true'" in checks
    assert (
        "group: [core, layout, server, evals, eval-authoring, campaign, dashboard, authoring, coding, docker, service]"
        in checks
    )
    assert "matrix.group == 'core'" in checks
    assert "vars.CI_RUNNER_ARM64" in checks
    assert "ubuntu-24.04-arm" in checks
    assert "name: release-dist" in checks
    assert "--package-artifacts" in checks
    assert "python3 scripts/run_ci.py --lane package" in package

    sidecar_verifier = _SIDECAR_VERIFIER.read_text()
    assert sidecar_verifier.startswith("#!/usr/bin/env bash\nset -euo pipefail\n")
    assert 'mktemp -d "$RUNNER_TEMP/sidecar.XXXXXX"' in sidecar_verifier
    assert "lambda-microvm sidecar export" in sidecar_verifier
    assert "docker build --platform linux/arm64" in sidecar_verifier
    assert "docker run --rm --platform linux/arm64" in sidecar_verifier
    assert "mktemp -d)" not in package_manifest

    for preserved_check in (
        "Verify the installed-wheel dashboard-to-local eval journey",
        "Check built-wheel generated Docker coding contract",
        "Check built-wheel secure public-service contract",
    ):
        check_offset = package_manifest.index(preserved_check)
        assert "publishing: true" not in package_manifest[check_offset : check_offset + 180]

    sidecar_offset = package_manifest.index(
        "Verify installed wheel and source-distribution sidecar exports"
    )
    assert "publishing: true" not in package_manifest[sidecar_offset : sidecar_offset + 180]


def test_ci_triggers_cover_main_pushes_and_draft_transitions() -> None:
    workflow = _CI_WORKFLOW.read_text()
    triggers = workflow.split("on:\n", 1)[1].split("\npermissions:", 1)[0]
    assert "branches: [main]" in triggers
    assert 'tags: ["v*"]' in triggers
    assert "workflow_dispatch:" in triggers
    assert (
        "types: [opened, synchronize, reopened, ready_for_review, converted_to_draft]" in triggers
    )
    # Main pushes must not cancel manual runs, which cover every store.
    assert "group: ci-${{ github.event_name }}-${{ github.ref }}" in workflow
    # Only a pull request's newer commit cancels its run; a main run in progress
    # finishes, so main is verified even while merges keep arriving.
    assert "cancel-in-progress: ${{ github.event_name == 'pull_request' }}" in workflow


def test_main_pushes_run_all_retained_gates() -> None:
    workflow = _CI_WORKFLOW.read_text()
    main_push = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    python_tests = _job_block(workflow, "python-tests")
    assert f"(github.event_name == 'pull_request' || {main_push}) && 'sqlite' || 'all'" in (
        python_tests
    )
    scope = _job_block(workflow, "verification-scope")
    assert "if: github.event_name == 'pull_request'" in scope
    assert "BASE_SHA: ${{ github.event.pull_request.base.sha }}" in scope
    assert "HEAD_SHA: ${{ github.event.pull_request.head.sha || github.sha }}" in scope
    # Main pushes never select a diff, so force pushes and cancelled earlier
    # runs cannot omit a gate from the replacement run.
    assert (
        'if test "$EVENT_NAME" != "pull_request" || test "$PRIVATE_RELEASE_PR" = "true"; then'
        in scope
    )
    assert "main_push=" not in scope


def test_only_the_first_attempt_on_main_may_reuse_a_pull_request_result() -> None:
    workflow = _CI_WORKFLOW.read_text()
    scope = _job_block(workflow, "verification-scope")
    record, find = scope.split("id: same-tree\n")
    assert (
        "        if: github.event_name == 'push' && github.ref == 'refs/heads/main'"
        " && github.run_attempt == 1\n"
    ) in find
    assert "ci_same_tree.py find" in find and "ci_same_tree.py find" not in record
    # A pull request run must not fail, and main must not skip, when the record is missing.
    assert scope.count("continue-on-error: true") == 4
    assert "same_tree: ${{ steps.same-tree.outputs.same_tree }}" in scope
    # The jobs whose pull request run is narrower than main's never use it.
    assert workflow.count("needs.verification-scope.outputs.same_tree") == 1
    assert "outputs.same_tree" in _job_block(workflow, "python-tests")


def test_draft_prs_skip_every_independent_worker_before_allocation() -> None:
    workflow = _CI_WORKFLOW.read_text()
    draft_guard = "    if: github.event_name != 'pull_request' || !github.event.pull_request.draft"
    tests_guard = (
        "    if: (github.event_name != 'pull_request' || !github.event.pull_request.draft)"
        " && needs.verification-scope.outputs.same_tree != 'true'"
    )
    for name, guard in (
        ("verification-scope", draft_guard),
        ("static", draft_guard),
        ("python-tests", tests_guard),
        ("package-build", draft_guard),
    ):
        block = _job_block(workflow, name)
        assert f"{guard}\n" in block
        start = block.index("runs-on:") if "runs-on:" in block else block.index("uses:")
        assert block.index(guard) < start
    for name in ("sqlite-cancellation", "fault-injection", "docker-coding", "dashboard"):
        assert "needs: verification-scope" in _job_block(workflow, name)
    assert "needs: [verification-scope, package-build]" in _job_block(workflow, "package")


def test_a_release_reruns_the_scaffold_check_where_it_was_published_or_mirrored() -> None:
    block = _job_block(_CI_WORKFLOW.read_text(), "scaffold-check")
    condition = block.split("needs:", 1)[0]
    assert "github.event_name == 'push'" in condition
    assert "startsWith(github.ref, 'refs/tags/v')" in condition
    assert "needs.package-build.outputs.prerelease == 'false'" in condition
    assert "needs.github-release.result == 'success'" in condition
    assert (
        "github.event.repository.private && needs.github-release.result == 'skipped'" in condition
    )
    assert "continue-on-error: true" in block
    assert "actions: write" in block
    assert "contents:" not in block
    assert "gh workflow run scaffold-release.yml" in block
    assert "--ref main" in block
    assert "actions: write" not in _job_block(_CI_WORKFLOW.read_text(), "github-release")


def test_manual_tag_validation_cannot_publish() -> None:
    workflow = _CI_WORKFLOW.read_text()
    for name in ("publish", "github-release"):
        condition = _job_block(workflow, name).split("needs:", 1)[0]
        assert "github.event_name == 'push'" in condition
        assert "startsWith(github.ref, 'refs/tags/v')" in condition


def test_ci_retry_runner_is_optional_and_preserves_arm_builds() -> None:
    for workflow in (_CI_WORKFLOW, _PYTHON_TESTS_WORKFLOW, _NIGHTLY_WORKFLOW):
        for line in workflow.read_text().splitlines():
            if "runs-on:" not in line:
                continue
            retry = "github.run_attempt > 1 && vars.CI_RUNNER_RETRY || "
            assert retry in line
            if "CI_RUNNER_ARM64" in line:
                assert line.index("CI_RUNNER_ARM64") < line.index(retry)
            else:
                assert "fromJSON(" + retry in line
            assert "CI_RUNNER_" in line.split(retry)[1]


def test_shared_test_workers_cannot_host_release_or_nightly_jobs() -> None:
    shards = _job_block(_PYTHON_TESTS_WORKFLOW.read_text(), "test_shards")
    assert (
        "fromJSON(github.run_attempt > 1 && vars.CI_RUNNER_RETRY || "
        "inputs.stores == 'sqlite' && github.event_name == 'pull_request' && vars.CI_RUNNER_SHARED "
        "|| vars.CI_RUNNER_GENERAL || '[\"ubuntu-latest\"]')"
    ) in shards
    specialists = _job_block(_PYTHON_TESTS_WORKFLOW.read_text(), "test_specialists")
    assert "CI_RUNNER_SHARED" not in specialists


def test_private_release_prs_force_validation_without_enabling_publication(tmp_path: Path) -> None:
    workflow = _CI_WORKFLOW.read_text()
    policy = next(
        line for line in workflow.splitlines() if line.startswith("  PRIVATE_RELEASE_PR:")
    )
    for guard in (
        "github.event_name == 'pull_request'",
        "github.event.repository.private",
        "github.event.pull_request.head.repo.full_name == github.repository",
        "github.base_ref == 'main'",
        "startsWith(github.head_ref, 'release/')",
    ):
        assert guard in policy
    scope = _job_block(workflow, "verification-scope")
    script = textwrap.dedent(scope.split("        run: |\n", 1)[1])
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "select_ci_jobs.py").write_text(
        'print("dashboard=false\\nrelease_artifacts=false\\nsqlite_cancellation=false'
        '\\nfault_injection=false\\ngenerated_projects=false\\ndocker_coding=false")\n'
    )
    for event, candidate, forced in (
        ("pull_request", "true", True),
        ("pull_request", "false", False),
        ("push", "false", True),
    ):
        output = tmp_path / f"{event}-{candidate}"
        subprocess.run(
            ["bash", "-eo", "pipefail", "-c", script],
            cwd=tmp_path,
            env=os.environ
            | {
                "EVENT_NAME": event,
                "PRIVATE_RELEASE_PR": candidate,
                "GITHUB_OUTPUT": str(output),
                "BASE_SHA": "base",
                "HEAD_SHA": "head",
            },
            check=True,
        )
        selected = dict(line.split("=", 1) for line in output.read_text().splitlines())
        assert selected == {
            "release_candidate": candidate,
            "dashboard": str(forced).lower(),
            "release_artifacts": str(forced).lower(),
            "sqlite_cancellation": str(forced).lower(),
            "fault_injection": str(forced).lower(),
            "generated_projects": str(forced).lower(),
            "docker_coding": str(forced).lower(),
        }
    tests = _job_block(workflow, "python-tests")
    assert "needs: verification-scope" in tests
    assert "release_candidate == 'true' && 'all'" in tests
    qualification = _job_block(workflow, "release-qualification")
    assert "needs: verification-scope" in qualification
    assert "release_candidate == 'true'" in qualification
    package = _job_block(workflow, "package-build")
    assert "if: env.PRIVATE_RELEASE_PR == 'true'" in package
    assert "scripts/verify_release_state.py --notes docs/release-notes.md" in package
    assert "uv run python -m maintenance.model_catalog.check" in package
    assert "scripts/extract_release_notes.py" in package
    assert '--version "v$release_version"' in package
    for name in ("publish", "github-release"):
        condition = _job_block(workflow, name).split("needs:", 1)[0]
        assert "github.event_name == 'push'" in condition
        assert "startsWith(github.ref, 'refs/tags/v')" in condition
        assert "release_candidate" not in condition
        assert "PRIVATE_RELEASE_PR" not in condition
