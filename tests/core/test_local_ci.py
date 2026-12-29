from __future__ import annotations

import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from tests.worker_thread_waits import WORKER_WAIT_LIMIT_S

_ROOT = Path(__file__).parents[2]
_RUNNER = runpy.run_path(str(_ROOT / "scripts" / "run_ci.py"))
CommandEvidence = _RUNNER["CommandEvidence"]
LocalCiRunner = _RUNNER["LocalCiRunner"]
StepFailed = _RUNNER["StepFailed"]
VerificationScope = _RUNNER["VerificationScope"]
PackageStep = _RUNNER["PackageStep"]
_ensure_exact_head = _RUNNER["_ensure_exact_head"]
_install_playwright_chromium = _RUNNER["_install_playwright_chromium"]
_isolated_execution_worktree = _RUNNER["_isolated_execution_worktree"]
_load_package_steps = _RUNNER["_load_package_steps"]
_package_temporary_parent = _RUNNER["_package_temporary_parent"]
_run_test_collection = _RUNNER["_run_test_collection"]
_run_python_suite = _RUNNER["_run_python_suite"]
_run_general_shard = _RUNNER["_run_general_shard"]
_run_general_shards = _RUNNER["_run_general_shards"]
_run_release_artifacts = _RUNNER["_run_release_artifacts"]
_run_specialist_lane = _RUNNER["_run_specialist_lane"]
_run_sqlite_cancellation_version = _RUNNER["_run_sqlite_cancellation_version"]
_validate_node_environment = _RUNNER["_validate_node_environment"]
_write_proof = _RUNNER["_write_proof"]


def _dry_runner() -> object:
    return LocalCiRunner(root=_ROOT, dry_run=True, keep_going=False)


def test_workflow_routes_canonical_lanes_and_keeps_release_state_tag_only() -> None:
    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    workflow += (_ROOT / ".github" / "workflows" / "python-tests.yml").read_text()

    for command in (
        "python3 scripts/run_ci.py --lane static",
        "python3 scripts/run_ci.py --lane collection",
        'python3 scripts/run_ci.py --lane general --shard "${{ matrix.shard }}"',
        "python3 scripts/run_ci.py --lane specialist",
        "python3 scripts/run_ci.py --lane postgres-18",
        "python3 scripts/run_ci.py --lane codex-sdk",
        "python3 scripts/run_ci.py --lane sqlite-cancellation",
        "python3 scripts/run_ci.py --lane docker-coding",
        "python3 scripts/run_ci.py --lane package",
        "python3 scripts/run_ci.py --lane dashboard",
        "python3 scripts/run_ci.py --lane generated-project",
    ):
        assert command in workflow

    assert "vars.CI_RUNNER_ARM64" in workflow
    package_steps = _load_package_steps(_ROOT / "scripts" / "package_ci_steps.yml")
    immutable = next(
        step for step in package_steps if step.name == "Verify immutable release state"
    )
    assert immutable.publishing_only is True
    assert all("uses:" not in step.command for step in package_steps)


def test_collection_gate_runs_alongside_hosted_test_matrices() -> None:
    for name in ("python-tests.yml", "qualification.yml"):
        workflow = (_ROOT / ".github/workflows" / name).read_text()
        assert "needs:" not in workflow
        assert "manifest" not in workflow
        assert "python3 scripts/run_ci.py --lane collection" in workflow

    runner = _dry_runner()
    assert _run_test_collection(runner, collected=Path("/tmp/ids.txt")) is True
    assert len(runner.evidence) == 1
    command = runner.evidence[0].command
    assert "CAYU_REQUIRE_CURRENT_TEST_DURATIONS=report" in command
    assert "CAYU_TEST_STORES=sqlite" in command
    assert "--collect-only -qq -n 0" in command
    assert "-p scripts.ci_test_shards --ci-check-plan --ci-collected /tmp/ids.txt" in command
    assert "--splits" not in command

    # Every pull request inherits a stale snapshot, so only the run that refreshes it fails.
    nightly = LocalCiRunner(root=_ROOT, dry_run=True, keep_going=False, stores="all")
    assert _run_test_collection(nightly) is True
    assert "CAYU_REQUIRE_CURRENT_TEST_DURATIONS=1" in nightly.evidence[0].command


def test_static_lane_checks_source_size_with_the_committed_policy() -> None:
    runner = _dry_runner()
    _RUNNER["_run_static"](runner)
    (command,) = [
        item.command for item in runner.evidence if item.label == "Source file size limits"
    ]
    assert command == (
        "uv run --no-sync python scripts/size_report.py "
        "--check-source-size scripts/source_size_limits.json"
    )
    (schema_command,) = [
        item.command for item in runner.evidence if item.label == "SQLite schema snapshot drift"
    ]
    assert schema_command == ("uv run --no-sync python scripts/generate_sqlite_schema.py --check")


def test_collection_failure_prevents_local_fanout_even_with_keep_going(monkeypatch) -> None:
    phases = []
    namespace = _run_python_suite.__globals__
    monkeypatch.setitem(
        namespace, "_sync_python_test_environment", lambda *_args, **_kwargs: phases.append("sync")
    )

    def failed_collection(_runner, **_kwargs):
        phases.append("collection")
        return False

    def unexpected_fanout(*_args, **_kwargs):
        pytest.fail("test work started after collection failed")

    monkeypatch.setitem(namespace, "_run_test_collection", failed_collection)
    monkeypatch.setitem(namespace, "_run_docker_prerequisite", unexpected_fanout)
    monkeypatch.setitem(namespace, "_run_general_shards", unexpected_fanout)
    monkeypatch.setitem(namespace, "_run_specialist_lane", unexpected_fanout)
    runner = LocalCiRunner(root=_ROOT, dry_run=False, keep_going=True)

    _run_python_suite(runner, jobs=2)

    assert phases == ["sync", "collection"]


def test_general_and_specialist_lane_plans_own_the_pytest_topology() -> None:
    runner = _dry_runner()
    _run_general_shard(runner, 4)
    assert len(runner.evidence) == 2
    assert runner.evidence[0].command == "ffmpeg -version"
    assert "general shard 4/43" in runner.evidence[-1].label
    assert "-p scripts.ci_test_shards --ci-shard general-4" in runner.evidence[-1].command

    every = LocalCiRunner(root=_ROOT, dry_run=True, keep_going=False, stores="all")
    _run_general_shard(every, 32)
    assert "CAYU_TEST_STORES=all" in every.evidence[-1].command
    _run_specialist_lane(every, "postgres-conformance-12")
    assert "--ci-shard postgres-conformance-12" in every.evidence[-1].command

    journey = _dry_runner()
    _run_specialist_lane(journey, "host-journey")
    command = journey.evidence[0].command
    assert "--ci-shard host-journey " in command
    assert "-n 1" in command

    with pytest.raises(ValueError, match="between 1 and 43"):
        _run_general_shard(_dry_runner(), 44)
    with pytest.raises(ValueError, match="unknown specialist lane"):
        _run_specialist_lane(_dry_runner(), "postgres-conformance-7")
    with pytest.raises(ValueError, match="unknown specialist lane"):
        _run_specialist_lane(_dry_runner(), "unknown")
    with pytest.raises(ValueError, match="stores must be one of"):
        LocalCiRunner(root=_ROOT, dry_run=True, keep_going=False, stores="memory")


def test_general_lane_supports_python_version_override(capsys) -> None:
    sync = _RUNNER["_sync_python_test_environment"]
    runner = _dry_runner()
    sync(runner, browser=False, python_version="3.11")
    _run_general_shard(runner, 4, python_version="3.11")
    assert runner.evidence[0].command == "uv python install 3.11"
    assert "--python 3.11" in runner.evidence[1].command
    assert "Python 3.11 general shard 4/43" in runner.evidence[-1].label
    assert "-p scripts.ci_test_shards --ci-shard general-4" in runner.evidence[-1].command
    assert "CAYU_TEST_STORES=sqlite" in runner.evidence[-1].command

    with pytest.raises(ValueError, match="unsupported Python version"):
        sync(_dry_runner(), browser=False, python_version="3.10")

    for stores, expected_shard in (("sqlite", "4/43"), ("all", "4/32")):
        capsys.readouterr()
        args = _RUNNER["_parse_args"](
            [
                "--lane",
                "general",
                "--shard",
                "4",
                "--stores",
                stores,
                "--python-version",
                "3.11",
                "--dry-run",
            ]
        )
        assert _RUNNER["_run_ci_lane"](args) == 0
        output = capsys.readouterr().out
        assert "uv python install 3.11" in output
        assert "--python 3.11" in output
        assert f"Python 3.11 general shard {expected_shard}" in output
        assert f"CAYU_TEST_STORES={stores}" in output
        assert "Python 3.14" not in output

    capsys.readouterr()
    default_args = _RUNNER["_parse_args"](
        ["--lane", "general", "--shard", "4", "--stores", "sqlite", "--dry-run"]
    )
    assert _RUNNER["_run_ci_lane"](default_args) == 0
    default_output = capsys.readouterr().out
    assert "uv python install 3.14" in default_output
    assert "Python 3.14 general shard 4/43" in default_output
    assert "Python 3.11" not in default_output


def test_shards_select_their_own_files_with_required_environment(tmp_path):
    for lane, workers, distribution in (
        ("general-4", 4, "worksteal"),
        ("postgres-conformance-2", 4, "worksteal"),
        ("qualification-1", 1, "worksteal"),
        ("host-journey", 1, "worksteal"),
        # One module fixture builds the browser image tag; keep its file together.
        ("browser-docker", 4, "loadfile"),
    ):
        runner = LocalCiRunner(
            root=_ROOT, dry_run=True, keep_going=False, durations_output=tmp_path
        )
        if lane == "general-4":
            _run_general_shard(runner, 4)
        else:
            _run_specialist_lane(runner, lane)
        command = runner.evidence[-1].command
        assert (
            f"--rootdir . -c pyproject.toml -p scripts.ci_test_shards --ci-shard {lane}" in command
        )
        assert f"-n {workers} --dist {distribution}" in command
        assert f"--ci-durations {tmp_path / (lane + '.json')}" in command
        assert "CAYU_REQUIRE_POSTGRES_TESTS=1" in command
        assert "CAYU_TEST_STORES=sqlite" in command
        assert "--splits" not in command
        assert "manifest" not in command


@pytest.mark.parametrize("workers", [2, 4, 8])
def test_worker_override_and_optional_profile_preserve_capacity_lane_limits(tmp_path, workers):
    for lane, expected in (
        ("general-1", workers),
        ("postgres-conformance-1", workers),
        ("browser-docker", workers),
        ("qualification-1", 1),
        ("host-journey", 1),
    ):
        runner = LocalCiRunner(
            root=_ROOT,
            dry_run=True,
            keep_going=False,
            test_workers=workers,
            profile_tests=tmp_path,
        )
        if lane == "general-1":
            _run_general_shard(runner, 1)
        else:
            _run_specialist_lane(runner, lane)
        command = runner.evidence[-1].command
        distribution = "loadfile" if lane == "browser-docker" else "worksteal"
        assert f"-n {expected} --dist {distribution}" in command
        assert f"--ci-profile {tmp_path / (lane + '.json')}" in command
        assert "--rootdir . -c pyproject.toml -p scripts.ci_test_profile" in command
        assert "CAYU_REQUIRE_POSTGRES_TESTS=1" in command
    assert _dry_runner().profile_tests is None
    assert _dry_runner().test_workers == 4


def test_profile_paths_survive_the_isolated_local_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = _RUNNER["_parse_args"](["--profile-tests", "profiles", "--test-workers", "4"])
    assert args.profile_tests == tmp_path / "profiles"
    assert args.test_workers == 4
    for workers in (0, 9):
        with pytest.raises(ValueError, match="test workers must be between 1 and 8"):
            LocalCiRunner(root=_ROOT, dry_run=True, keep_going=False, test_workers=workers)


def test_hosted_test_jobs_share_measured_durations_and_collected_ids():
    import re

    for filename, consumers in (
        ("python-tests.yml", ("test_shards", "test_specialists")),
        ("qualification.yml", ("qualification",)),
    ):
        workflow = (_ROOT / ".github/workflows" / filename).read_text()
        jobs = dict(
            re.findall(
                r"^  ([a-z_-]+):\n(.*?)(?=^  [a-z_-]+:|\Z)", workflow, re.MULTILINE | re.DOTALL
            )
        )
        for consumer in consumers:
            job = jobs[consumer]
            assert '--test-durations "$RUNNER_TEMP/test-durations"' in job
            upload = job.split("Share measured test durations", 1)[1]
            assert "if: always()" in upload
            assert "actions/upload-artifact@" in upload
            assert "name: test-durations-" in upload
            assert "path: ${{ runner.temp }}/test-durations\n" in upload
    collection = (_ROOT / ".github/workflows/python-tests.yml").read_text().split("test_shards:")[0]
    assert '--test-collected "$RUNNER_TEMP/ci-tests/collected-test-ids.txt"' in collection
    assert "if: inputs.stores == 'all'" in collection
    assert "name: collected-test-ids\n" in collection


def test_local_general_shards_use_bounded_parallel_workers(monkeypatch, tmp_path) -> None:
    from threading import Barrier

    rendezvous = Barrier(2)

    def fake_shard(runner, shard: int) -> None:
        assert runner.test_workers == 4
        assert runner.profile_tests == tmp_path
        # The first two shards meet, which proves they run concurrently.
        if shard <= 2:
            rendezvous.wait(timeout=2)
        runner.evidence.append(
            CommandEvidence(
                label=f"shard {shard}",
                command=f"pytest shard {shard}",
                cwd=".",
                status="PASS",
                returncode=0,
                duration_seconds=0.0,
                output_tail=(),
            )
        )

    monkeypatch.setitem(_run_general_shards.__globals__, "_run_general_shard", fake_shard)
    runner = LocalCiRunner(
        root=_ROOT,
        dry_run=False,
        keep_going=False,
        test_workers=4,
        profile_tests=tmp_path,
    )
    _run_general_shards(runner, jobs=2)

    assert [item.label for item in runner.evidence] == [f"shard {n}" for n in range(1, 44)]
    with pytest.raises(ValueError, match="between 1 and 43"):
        _run_general_shards(_dry_runner(), jobs=44)


def test_postgres_18_lane_runs_the_postgres_store_and_migration_tests() -> None:
    runner = _dry_runner()
    _RUNNER["_run_postgres_18"](runner)

    (command,) = [item.command for item in runner.evidence]
    assert command.startswith(
        "env CAYU_REQUIRE_POSTGRES_TESTS=1 CAYU_TEST_POSTGRES_VERSION=18 CAYU_TEST_STORES=all "
    )
    assert "-m 'postgres and not (stress or qualification or host_journey)'" in command
    files = command.split(" host_journey)' ", 1)[1].split()
    assert "tests/core/test_postgres_migrations.py" in files
    assert "tests/core/test_postgres_schema_owners.py" in files
    assert "tests/core/test_postgres_knowledge_store.py" in files
    assert "tests/evals/test_postgres_eval_store.py" in files
    assert not any(path.startswith("tests/qualification/") for path in files)


def test_sqlite_lane_repeats_the_canonical_nodes_three_times() -> None:
    runner = _dry_runner()
    _run_sqlite_cancellation_version(runner, "3.12")

    assert [item.status for item in runner.evidence] == ["PLANNED"] * 6
    assert runner.evidence[0].command == "uv python install 3.12"
    assert "--python 3.12" in runner.evidence[1].command
    attempts = runner.evidence[2:5]
    assert len(attempts) == 3
    assert len({item.command for item in attempts}) == 1
    assert "<10 canonical SQLite cancellation nodes>" in attempts[0].command
    assert (
        "tests/runtime/test_runtime_environment_cleanup.py::"
        "test_cancelled_sqlite_factory_checkpoint_preserves_committed_allocation"
    ) in _RUNNER["_SQLITE_CANCELLATION_TESTS"]
    # Version-sensitive cancellation tests run once more on each supported Python.
    assert runner.evidence[5].command == shlex.join(
        (*_RUNNER["_SQLITE_CANCELLATION_PYTEST"], *_RUNNER["_VERSIONED_CANCELLATION_TESTS"])
    )
    assert "tests/core/test_task_wait.py" in runner.evidence[5].command


def test_a_hang_in_the_sqlite_lane_prints_its_stack_before_the_job_stops() -> None:
    workflow = (_ROOT / ".github" / "workflows" / "ci.yml").read_text()
    job = workflow.split("\n  sqlite-cancellation:\n")[1]
    limit = re.search(r"^    timeout-minutes: (\d+)$", job, re.MULTILINE)
    assert limit is not None
    job_limit_s = int(limit[1]) * 60
    stacks_after_s = _RUNNER["_SQLITE_CANCELLATION_STACKS_AFTER_S"]

    # A failing test may use up both waits: for its worker, and in the worker it holds.
    assert 2 * WORKER_WAIT_LIMIT_S < stacks_after_s < job_limit_s
    assert {"-v", f"faulthandler_timeout={stacks_after_s}"} <= set(
        _RUNNER["_SQLITE_CANCELLATION_PYTEST"]
    )


def test_fault_injection_lane_runs_the_sample_unless_exhaustive() -> None:
    sample = _dry_runner()
    _RUNNER["_run_fault_injection"](sample, exhaustive=False)
    exhaustive = _dry_runner()
    _RUNNER["_run_fault_injection"](exhaustive, exhaustive=True)

    assert [item.status for item in sample.evidence] == ["PLANNED"] * 3
    assert [item.status for item in exhaustive.evidence] == ["PLANNED"] * 3
    assert (
        "-m 'fault_injection and not fault_injection_exhaustive' tests/fault_injection"
        in sample.evidence[-1].command
    )
    assert "-m fault_injection tests/fault_injection" in exhaustive.evidence[-1].command
    assert f"-n {sample.test_workers}" in sample.evidence[-1].command
    assert not _RUNNER["_parse_args"]([]).exhaustive_fault_injection
    assert _RUNNER["_parse_args"](
        ["--lane", "fault-injection", "--exhaustive-fault-injection"]
    ).exhaustive_fault_injection


def test_package_plan_skips_publication_policy_unless_explicit(
    tmp_path: Path,
) -> None:
    ordinary = _dry_runner()
    _run_release_artifacts(ordinary, tmp_path / "ordinary", publishing=False)
    skipped = [item.label for item in ordinary.evidence if item.status == "SKIP"]
    assert skipped == [
        "Publishing only: Verify immutable release state",
        "Publishing only: Enforce freshness for release artifacts",
        "Publishing only: Check tag matches project version",
    ]

    publishing = _dry_runner()
    _run_release_artifacts(publishing, tmp_path / "publishing", publishing=True)
    assert all(item.status == "PLANNED" for item in publishing.evidence)
    labels = {item.label for item in publishing.evidence}
    assert "Release artifacts: Verify immutable release state" in labels
    assert "Release artifacts: Enforce freshness for release artifacts" in labels
    assert "Release artifacts: Check tag matches project version" in labels

    lane_choices = _RUNNER["_parse_args"](["--lane", "package", "--dry-run"])
    assert lane_choices.lane == "package"


def test_package_environment_resolves_macos_temporary_aliases(tmp_path: Path, monkeypatch) -> None:
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(canonical, target_is_directory=True)
    observed: dict[str, str] = {}

    class RecordingRunner:
        root = tmp_path
        dry_run = False

        def run(self, label, command, **kwargs) -> bool:
            del label, command
            if env := kwargs.get("env"):
                observed.update(env)
            return True

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    system_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda command: "/usr/bin/rg" if command == "rg" else system_which(command),
    )
    monkeypatch.setitem(
        _run_release_artifacts.__globals__,
        "_load_package_steps",
        lambda _path: [PackageStep(name="Safe step", command="true", publishing_only=False)],
    )
    monkeypatch.setitem(
        _run_release_artifacts.__globals__, "_prepare_package_environment", lambda _runner: None
    )

    _run_release_artifacts(RecordingRunner(), alias, publishing=False)

    assert Path(observed["RUNNER_TEMP"]) == canonical.resolve()
    assert Path(observed["TMPDIR"]) == canonical.resolve()


def test_package_shell_can_allocate_below_the_canonical_temporary_root(
    tmp_path: Path, monkeypatch
) -> None:
    runner = LocalCiRunner(root=tmp_path, dry_run=False, keep_going=False)

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    system_which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda command: "/usr/bin/rg" if command == "rg" else system_which(command),
    )
    monkeypatch.setitem(
        _run_release_artifacts.__globals__,
        "_load_package_steps",
        lambda _path: [
            PackageStep(
                name="Inspect temporary root",
                command=('printf "%s\\n" "$RUNNER_TEMP"; mktemp -d "$RUNNER_TEMP/proof.XXXXXX"'),
                publishing_only=False,
            )
        ],
    )
    monkeypatch.setitem(
        _run_release_artifacts.__globals__, "_prepare_package_environment", lambda _runner: None
    )

    with TemporaryDirectory(
        prefix="cayu-package-test-",
        dir=_package_temporary_parent(),
    ) as temporary:
        canonical = Path(temporary).resolve()
        _run_release_artifacts(runner, canonical, publishing=False)

    observed_root, created = runner.evidence[-1].output_tail
    assert Path(observed_root) == canonical
    assert Path(created).parent == canonical
    assert Path(created) == Path(created).resolve()


def test_exact_head_allows_untracked_evidence_but_rejects_tracked_drift(
    tmp_path: Path,
) -> None:
    subprocess.run(("git", "init", "-q"), cwd=tmp_path, check=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("committed\n")
    subprocess.run(("git", "add", "tracked.txt"), cwd=tmp_path, check=True)
    subprocess.run(
        (
            "git",
            "-c",
            "user.name=Cayu CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "initial",
        ),
        cwd=tmp_path,
        check=True,
    )

    (tmp_path / "proof.txt").write_text("untracked\n")
    head, untracked = _ensure_exact_head(tmp_path, "HEAD")
    assert len(head) == 40
    assert untracked == ("?? proof.txt",)

    tracked.write_text("changed\n")
    with pytest.raises(RuntimeError, match="tracked worktree or index changes"):
        _ensure_exact_head(tmp_path, "HEAD")


def test_isolated_execution_excludes_source_untracked_files_and_pins_head(
    tmp_path: Path,
) -> None:
    subprocess.run(("git", "init", "-q"), cwd=tmp_path, check=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("committed\n")
    subprocess.run(("git", "add", "tracked.txt"), cwd=tmp_path, check=True)
    subprocess.run(
        (
            "git",
            "-c",
            "user.name=Cayu CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "initial",
        ),
        cwd=tmp_path,
        check=True,
    )
    original = subprocess.check_output(
        ("git", "rev-parse", "HEAD"), cwd=tmp_path, text=True
    ).strip()
    (tmp_path / "conftest.py").write_text("raise RuntimeError('must not load')\n")

    with _isolated_execution_worktree(tmp_path, original) as checkout:
        assert not (checkout / "conftest.py").exists()
        assert _ensure_exact_head(checkout, original) == (original, ())


def test_release_preflight_preserves_a_dangling_owned_symlink(tmp_path: Path) -> None:
    dangling = tmp_path / ".release-venv"
    dangling.symlink_to(tmp_path / "missing", target_is_directory=True)
    runner = LocalCiRunner(root=tmp_path, dry_run=False, keep_going=False)

    with pytest.raises(RuntimeError, match=".release-venv"):
        _run_release_artifacts(runner, tmp_path / "temporary", publishing=False)

    assert dangling.is_symlink()


def test_system_node_is_accepted_without_mise() -> None:
    runner = _dry_runner()
    observed: list[tuple[str, ...]] = []

    def record(_label, command, **_kwargs) -> bool:
        observed.append(tuple(command))
        return True

    runner.run = record
    _validate_node_environment(runner)

    assert observed == [("node", "--version"), ("npm", "--version")]


def _attempt_failing_launcher(tmp_path: Path, failures: int) -> tuple[str, ...]:
    # Exit like apt does on a held dpkg lock for the first ``failures`` attempts.
    attempts = tmp_path / "attempts"
    script = (
        f"printf x >> {shlex.quote(str(attempts))}; "
        f'test "$(wc -c < {shlex.quote(str(attempts))})" -gt {failures} || exit 100'
    )
    return ("sh", "-c", script, "sh")


@pytest.mark.parametrize("failures", [1, 2])
def test_playwright_install_retries_a_failed_attempt(
    tmp_path: Path, monkeypatch, failures: int
) -> None:
    monkeypatch.setitem(
        _install_playwright_chromium.__globals__, "_PLAYWRIGHT_INSTALL_RETRY_DELAYS_S", (0.0, 0.0)
    )
    runner = LocalCiRunner(root=tmp_path, dry_run=False, keep_going=False)

    _install_playwright_chromium(
        runner, launcher=_attempt_failing_launcher(tmp_path, failures), label="Browser"
    )

    statuses = [(item.label, item.status) for item in runner.evidence]
    assert statuses == [
        ("Browser", "RETRY"),
        *([("Browser (attempt 2/3)", "RETRY")] if failures == 2 else []),
        (f"Browser (attempt {failures + 1}/3)", "PASS"),
    ]
    assert not runner.failed


def test_playwright_install_fails_after_its_last_attempt(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(
        _install_playwright_chromium.__globals__, "_PLAYWRIGHT_INSTALL_RETRY_DELAYS_S", (0.0, 0.0)
    )
    runner = LocalCiRunner(root=tmp_path, dry_run=False, keep_going=False)

    with pytest.raises(StepFailed, match="Browser \\(attempt 3/3\\) failed with exit code 100"):
        _install_playwright_chromium(
            runner, launcher=_attempt_failing_launcher(tmp_path, 3), label="Browser"
        )

    assert [item.status for item in runner.evidence] == ["RETRY", "RETRY", "FAIL"]
    assert runner.failed


def test_proof_distinguishes_publication_policy_and_skipped_commands(
    tmp_path: Path,
) -> None:
    proof = tmp_path / "proof.md"
    now = datetime(2026, 8, 28, tzinfo=UTC)
    _write_proof(
        proof,
        status="PASS",
        started_at=now,
        finished_at=now,
        root=_ROOT,
        base_sha="a" * 40,
        head_sha="b" * 40,
        merge_base="a" * 40,
        changed_paths=("src/cayu/tasks/base.py",),
        scope=VerificationScope(True, True, True, True, True, True),
        source_untracked=("?? local-proof.md",),
        execution_untracked=("?? generated-output.txt",),
        open_file_limits=(256, 8192),
        jobs=2,
        stores="all",
        publishing=False,
        exhaustive_fault_injection=False,
        evidence=(
            CommandEvidence(
                label="Publishing only: Verify immutable release state",
                command="python scripts/verify_release_state.py",
                cwd=".",
                status="SKIP",
                returncode=None,
                duration_seconds=0.0,
                output_tail=("pass --publishing only when preparing a publication",),
            ),
        ),
        error=None,
    )

    rendered = proof.read_text()
    assert "Status: **PASS**" in rendered
    assert "`0 passed`, `0 failed`, `1 skipped`, `0 planned`" in rendered
    assert "`publishing=false`" in rendered
    assert "`fault_injection_points=sample`" in rendered
    assert "32 general Python shards (all stores)" in rendered
    assert "### SKIP: Publishing only: Verify immutable release state" in rendered
    assert "Commit tested: `bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb`" in rendered
    assert "`local-proof.md`" in rendered
    assert "`generated-output.txt`" in rendered


def test_package_groups_cover_the_serial_plan_without_rebuilding_shared_archives(tmp_path):
    steps = _load_package_steps(_ROOT / "scripts" / "package_ci_steps.yml")
    covered = set()
    for group in _RUNNER["_PACKAGE_GROUPS"]:
        runner = _dry_runner()
        _run_release_artifacts(
            runner,
            tmp_path / group,
            publishing=True,
            group=group,
            artifacts=None if group == "build" else tmp_path / "archives",
        )
        labels = {item.label for item in runner.evidence}
        selected = {step.name for step in steps if f"Release artifacts: {step.name}" in labels}
        covered.update(selected)
        if group != "build":
            assert "Build first release archive" not in selected
            assert "Build second release archive" not in selected
            assert "Install built wheel" in selected
    assert covered == {step.name for step in steps}


def test_package_group_checks_copied_archive_bytes_and_preserves_input(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    archives = tmp_path / "archives"
    archives.mkdir()
    wheel = archives / "cayu.whl"
    source = archives / "cayu.tar.gz"
    wheel.write_bytes(b"exact wheel bytes")
    source.write_bytes(b"exact source bytes")
    checked = []

    class RecordingRunner:
        dry_run = False

        def __init__(self):
            self.root = root

        def run(self, label, command, **kwargs):
            checked.append(label)
            assert (root / "dist/first/cayu.whl").read_bytes() == wheel.read_bytes()
            assert (root / "dist/first/cayu.tar.gz").read_bytes() == source.read_bytes()

    monkeypatch.setattr(shutil, "which", lambda command: "/usr/bin/rg")
    monkeypatch.setitem(
        _run_release_artifacts.__globals__, "_prepare_package_environment", lambda runner: None
    )
    monkeypatch.setitem(
        _run_release_artifacts.__globals__,
        "_load_package_steps",
        lambda path: [PackageStep("Verify bytes", "true", False, ("core",))],
    )
    _run_release_artifacts(
        RecordingRunner(), tmp_path / "scratch", publishing=False, group="core", artifacts=archives
    )
    assert checked == ["Release artifacts: Verify bytes"]
    assert not (root / "dist").exists()
    assert wheel.read_bytes() == b"exact wheel bytes"
    assert source.read_bytes() == b"exact source bytes"


def test_pr_gate_keeps_process_regressions_and_release_waits_for_qualification():
    general = _dry_runner()
    _run_general_shard(general, 1)
    assert "--ci-shard general-1" in general.evidence[-1].command
    assert _RUNNER["ci_shard_plan"].family("general").marker == (
        "not (stress or qualification or postgres or browser_docker or host_journey or fault_injection)"
    )
    qualification = _dry_runner()
    _run_specialist_lane(qualification, "qualification-1")
    assert "--ci-shard qualification-1" in qualification.evidence[0].command
    assert "-n 1" in qualification.evidence[0].command
    assert "-n 4" in general.evidence[-1].command
    workflow = (_ROOT / ".github/workflows/ci.yml").read_text()
    assert "uses: ./.github/workflows/qualification.yml" in workflow
    publish = workflow.split("  publish:", 1)[1].split("  github-release:", 1)[0]
    assert "release-qualification]" in publish
    nightly = (_ROOT / ".github/workflows/qualification.yml").read_text()
    assert "workflow_dispatch:" in nightly
    assert "workflow_call:" in nightly
    assert "schedule:" in nightly


@pytest.mark.parametrize(
    ("value", "expected"), [(" SQLite ", "sqlite"), ("ALL", "all"), ("", "sqlite")]
)
def test_store_mode_default_is_normalized_like_pytest(monkeypatch, value, expected):
    monkeypatch.setenv("CAYU_TEST_STORES", value)
    assert _RUNNER["_parse_args"]([]).stores == expected


def test_docker_coding_lane_builds_pinned_image_and_requires_live_containers() -> None:
    runner = _dry_runner()
    _RUNNER["_run_docker_coding"](runner)

    dockerfile = _ROOT / "scripts" / "docker-coding-test.Dockerfile"
    assert dockerfile.is_file()
    dockerfile_text = dockerfile.read_text(encoding="utf-8")
    assert "FROM python:3.13-slim-bookworm@sha256:" in dockerfile_text
    assert "git" in dockerfile_text
    assert "uv==" in dockerfile_text

    commands = [item.command for item in runner.evidence]
    assert any(
        "docker build --file scripts/docker-coding-test.Dockerfile "
        "--tag cayu-docker-coding-test:local scripts" in cmd
        for cmd in commands
    )
    parallel_cmd, fanout_cmd = commands[-2], commands[-1]
    assert "CAYU_DOCKER_CODING_IMAGE=cayu-docker-coding-test:local" in parallel_cmd
    assert "CAYU_REQUIRE_DOCKER_CODING=1" in parallel_cmd
    assert (
        f"-n {runner.test_workers} --dist worksteal -m process "
        "-k 'not test_100_real_docker_environments_share_one_immutable_input'"
    ) in parallel_cmd
    for path in (
        "tests/environments/test_docker_abandoned_session_live.py",
        "tests/environments/test_docker_allocation_lifetime_live.py",
        "tests/environments/test_docker_binding_rejection_live.py",
        "tests/environments/test_docker_coding_cleanup_live.py",
        "tests/environments/test_docker_coding_live.py",
        "tests/environments/test_docker_coding_workspace_setup_live.py",
        "tests/environments/test_docker_finalization_scope_live.py",
        "tests/environments/test_docker_fork_live.py",
        "tests/environments/test_docker_late_copy_back.py",
        "tests/environments/test_docker_orphan_cleanup_live.py",
        "tests/environments/test_terminal_disposal_retirement_live.py",
        "tests/evals/test_workflow_eval_target_docker_live.py",
    ):
        assert path in parallel_cmd
    assert "CAYU_DOCKER_CODING_IMAGE=cayu-docker-coding-test:local" in fanout_cmd
    assert "CAYU_REQUIRE_DOCKER_CODING=1" in fanout_cmd
    assert (
        "-n 0 tests/environments/test_docker_coding_live.py::"
        "test_100_real_docker_environments_share_one_immutable_input"
    ) in fanout_cmd

    labeled = _dry_runner()
    _RUNNER["_run_docker_coding"](
        labeled,
        image="cayu-docker-coding-test:42-1",
        label="cayu.docker_coding_run=42-1",
    )
    assert any(
        "docker build --file scripts/docker-coding-test.Dockerfile "
        "--tag cayu-docker-coding-test:42-1 --label cayu.docker_coding_run=42-1 scripts" in cmd
        for cmd in (item.command for item in labeled.evidence)
    )
    with pytest.raises(ValueError, match="KEY=VALUE"):
        _RUNNER["_run_docker_coding"](_dry_runner(), label="missing-value")

    parsed = _RUNNER["_parse_args"](
        [
            "--lane",
            "docker-coding",
            "--docker-coding-image",
            "cayu-docker-coding-test:42-1",
            "--docker-coding-label",
            "cayu.docker_coding_run=42-1",
        ]
    )
    assert parsed.lane == "docker-coding"
    assert parsed.docker_coding_image == "cayu-docker-coding-test:42-1"
    assert parsed.docker_coding_label == "cayu.docker_coding_run=42-1"


def test_docker_coding_lane_covers_every_docker_coding_image_test_module() -> None:
    excluded = {
        # Runs in package and nightly verification against the generated scaffold image.
        "tests/cli/test_scaffold_docker_live.py",
        "tests/core/test_local_ci.py",
    }
    discovered = {
        path.relative_to(_ROOT).as_posix()
        for path in (_ROOT / "tests").rglob("*.py")
        if path.relative_to(_ROOT).as_posix() not in excluded
        and any(
            token in path.read_text(encoding="utf-8")
            for token in ("CAYU_DOCKER_CODING_IMAGE", "_configuration_or_skip")
        )
    }
    assert discovered == set(_RUNNER["_DOCKER_CODING_TESTS"])


def test_codex_sdk_lane_installs_codex_extra_and_requires_the_sdk() -> None:
    runner = _dry_runner()
    _RUNNER["_run_codex_sdk"](runner)

    commands = [item.command for item in runner.evidence]
    assert commands[0] == "uv python install 3.14"
    assert commands[1] == (
        "uv sync --frozen --extra dev --extra server --extra codex --python 3.14"
    )
    pytest_cmd = commands[2]
    assert pytest_cmd.startswith("env CAYU_REQUIRE_CODEX_SDK=1 uv run --no-sync pytest ")
    assert f"-n {runner.test_workers} --dist worksteal -rs" in pytest_cmd
    for path in _RUNNER["_CODEX_SDK_TESTS"]:
        assert path in pytest_cmd

    parsed = _RUNNER["_parse_args"](["--lane", "codex-sdk"])
    assert parsed.lane == "codex-sdk"

    workflow = (_ROOT / ".github" / "workflows" / "python-tests.yml").read_text(encoding="utf-8")
    assert "\n  codex_sdk:\n" in workflow
    codex_job = workflow.split("\n  codex_sdk:\n", 1)[1]
    assert "vars.CI_RUNNER_ANCILLARY" in codex_job
    assert "python3 scripts/run_ci.py --lane codex-sdk" in codex_job


def test_codex_sdk_lane_covers_every_codex_sdk_test_module() -> None:
    excluded = {
        "tests/conftest.py",
        "tests/external_agent_sdk.py",
        # Injects a fake openai_codex.client module to confirm Codex runs cannot be kept.
        "tests/core/test_external_agent_rejoin.py",
        "tests/core/test_local_ci.py",
    }
    tokens = (
        "openai_codex",
        "codex_sdk_required",
        "require_or_skip_codex_sdk",
        "require_or_skip_vendor_sdk",
    )
    discovered = {
        path.relative_to(_ROOT).as_posix()
        for path in (_ROOT / "tests").rglob("*.py")
        if path.relative_to(_ROOT).as_posix() not in excluded
        and any(token in path.read_text(encoding="utf-8") for token in tokens)
    }
    assert discovered == set(_RUNNER["_CODEX_SDK_TESTS"])


def _run_pytest_with_blocked_codex_sdk(
    tmp_path: Path,
    pytest_args: tuple[str, ...],
    *,
    basetemp_name: str,
) -> subprocess.CompletedProcess[str]:
    blocker = tmp_path / "block_codex_sdk"
    blocker.mkdir(exist_ok=True)
    (blocker / "sitecustomize.py").write_text(
        "import sys\n"
        "sys.modules['openai_codex'] = None\n"
        "sys.modules['openai_codex.client'] = None\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    for name in ("CAYU_REQUIRE_CURRENT_TEST_DURATIONS", "CAYU_TEST_STORES", "PYTEST_ADDOPTS"):
        env.pop(name, None)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(blocker), str(_ROOT), existing_pythonpath) if part
    )
    env["CAYU_REQUIRE_CODEX_SDK"] = "1"
    basetemp = tmp_path / basetemp_name
    return subprocess.run(
        (
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:split",
            "-p",
            "no:cacheprovider",
            "-rs",
            "--basetemp",
            str(basetemp),
            *pytest_args,
        ),
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_require_codex_sdk_fails_direct_import_and_transport_fallback_when_absent(
    tmp_path: Path,
) -> None:
    collection = _run_pytest_with_blocked_codex_sdk(
        tmp_path,
        ("-n", "0", "tests/core/test_external_agent_codex_answers.py"),
        basetemp_name="bt-direct-collect",
    )
    assert collection.returncode != 0
    assert collection.returncode != pytest.ExitCode.NO_TESTS_COLLECTED
    assert "openai_codex" in (collection.stdout + collection.stderr)

    call_time = _run_pytest_with_blocked_codex_sdk(
        tmp_path,
        (
            "-n",
            "0",
            "tests/core/test_external_agent_process_exit.py::"
            "test_a_cli_its_host_stopped_after_the_result_says_so[codex]",
        ),
        basetemp_name="bt-direct-call",
    )
    assert call_time.returncode == pytest.ExitCode.TESTS_FAILED
    assert "openai_codex" in (call_time.stdout + call_time.stderr)

    transport = _run_pytest_with_blocked_codex_sdk(
        tmp_path,
        (
            "-n",
            "0",
            "tests/core/test_external_transports.py::"
            "test_the_next_frame_is_read_once_the_adapter_is_done_with_the_last",
        ),
        basetemp_name="bt-direct-transport",
    )
    assert transport.returncode == pytest.ExitCode.TESTS_FAILED
    assert "openai_codex" in (transport.stdout + transport.stderr)


@pytest.mark.parametrize("workers", ["0", "2"])
def test_require_codex_sdk_session_hook_rejects_raw_codex_skips_but_allows_claude_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: str
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_CURRENT_TEST_DURATIONS", "1")
    raw_collect = tmp_path / "test_raw_codex_collect.py"
    raw_collect.write_text(
        "import pytest\n"
        'pytest.importorskip("openai_codex.client")\n'
        "def test_never_runs():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    collect_result = _run_pytest_with_blocked_codex_sdk(
        tmp_path,
        ("-n", workers, "-p", "tests.conftest", str(raw_collect)),
        basetemp_name=f"bt-raw-collect-{workers}",
    )
    assert collect_result.returncode == pytest.ExitCode.TESTS_FAILED
    assert "CAYU_REQUIRE_CODEX_SDK=1 rejected skipped Codex SDK test(s)" in collect_result.stdout

    raw_call = tmp_path / "test_raw_codex_call.py"
    raw_call.write_text(
        "import pytest\n"
        "def test_codex_skip():\n"
        '    pytest.importorskip("openai_codex.client")\n'
        "def test_claude_skip():\n"
        '    pytest.skip("could not import claude_agent_sdk")\n'
        "def test_ok():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    call_result = _run_pytest_with_blocked_codex_sdk(
        tmp_path,
        ("-n", workers, "-p", "tests.conftest", str(raw_call)),
        basetemp_name=f"bt-raw-call-{workers}",
    )
    assert call_result.returncode == pytest.ExitCode.TESTS_FAILED
    assert "CAYU_REQUIRE_CODEX_SDK=1 rejected skipped Codex SDK test(s)" in call_result.stdout
    assert "test_codex_skip" in call_result.stdout
    summary = call_result.stdout.split(
        "CAYU_REQUIRE_CODEX_SDK=1 rejected skipped Codex SDK test(s)", 1
    )[1]
    assert "test_claude_skip" not in summary

    claude_only = tmp_path / "test_claude_only_skip.py"
    claude_only.write_text(
        "import pytest\n"
        "def test_claude_skip():\n"
        '    pytest.skip("could not import claude_agent_sdk")\n'
        '@pytest.mark.xfail(reason="known openai_codex edge case")\n'
        "def test_xfail_mentioning_codex():\n"
        "    assert False\n"
        "def test_ok():\n"
        "    assert True\n",
        encoding="utf-8",
    )
    claude_result = _run_pytest_with_blocked_codex_sdk(
        tmp_path,
        ("-n", workers, "-p", "tests.conftest", str(claude_only)),
        basetemp_name=f"bt-claude-only-{workers}",
    )
    assert claude_result.returncode == pytest.ExitCode.OK


def test_package_coding_step_stages_external_agent_sdk_helper_for_isolated_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CAYU_REQUIRE_CURRENT_TEST_DURATIONS", "1")
    steps = _load_package_steps(_ROOT / "scripts" / "package_ci_steps.yml")
    step = next(
        item
        for item in steps
        if item.name
        == "Check built-wheel external-agent adapter with the newest allowed Claude Agent SDK"
    )
    assert 'cp tests/external_agent_sdk.py "$external_root/tests/"' in step.command

    external_root = tmp_path / "external-agents"
    (external_root / "tests" / "core").mkdir(parents=True)
    shutil.copy2(_ROOT / "tests" / "external_agent_sdk.py", external_root / "tests")
    for name in (
        "test_external_agent_rejoin.py",
        "test_external_agent_budget_ordering.py",
        "external_agent_rejoin_support.py",
    ):
        shutil.copy2(_ROOT / "tests" / "core" / name, external_root / "tests" / "core")

    env = os.environ.copy()
    for name in (
        "PYTHONPATH",
        "CAYU_REQUIRE_CURRENT_TEST_DURATIONS",
        "CAYU_TEST_STORES",
        "PYTEST_ADDOPTS",
    ):
        env.pop(name, None)
    result = subprocess.run(
        (
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-n",
            "0",
            "-p",
            "no:split",
            "-p",
            "no:cacheprovider",
            "--basetemp",
            str(tmp_path / "bt-package-collect"),
            "tests/core/test_external_agent_budget_ordering.py",
        ),
        cwd=external_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test_codex_" in result.stdout
