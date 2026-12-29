#!/usr/bin/env python3
"""Run Cayu's canonical CI lanes or orchestrate them locally with proof.

This helper never calls GitHub, fetches or pushes remotes, posts comments, or
mutates remote repository state. GitHub Actions invokes its individual lanes;
local verification invokes the same lane functions serially.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

_GENERAL_TEST_ENV = {
    "CAYU_REQUIRE_POSTGRES_TESTS": "1",
    "CAYU_REQUIRE_DOCKER_RUNNER": "1",
    "CAYU_REQUIRE_DOCKER_EGRESS": "1",
    "CAYU_REQUIRE_CURRENT_TEST_DURATIONS": "1",
}
_SPECIALIST_TEST_ENV = {
    **_GENERAL_TEST_ENV,
    "CAYU_REQUIRE_PLAYWRIGHT_CONTAINMENT": "1",
}
# Run as a script, the scripts directory is already the import root. Loaded with
# runpy by tests it is not, so append it rather than shadow other modules.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parent))
import ci_shard_plan  # noqa: E402

_STORE_MODES = ci_shard_plan.STORE_MODES
# The other lanes test on PostgreSQL 16. This lane runs the Postgres store, schema and
# migration tests on 18 as well, which records NOT NULL constraints in pg_constraint.
_POSTGRES_18_TEST_ENV = {
    "CAYU_REQUIRE_POSTGRES_TESTS": "1",
    "CAYU_TEST_POSTGRES_VERSION": "18",
    ci_shard_plan.STORES_ENV: "all",
}
_CODEX_SDK_TEST_ENV = {"CAYU_REQUIRE_CODEX_SDK": "1"}
_CODEX_SDK_TESTS = (
    "tests/core/test_external_agent_budget_ordering.py",
    "tests/core/test_external_agent_codex_answers.py",
    "tests/core/test_external_agent_process_exit.py",
    "tests/core/test_external_agent_raw_events.py",
    "tests/core/test_external_agent_task_cancellation.py",
    "tests/core/test_external_transports.py",
    "tests/sandbox_broker/test_external_agent_handover.py",
)
# Pull request CI runs SQLite store variants; nightly and release runs pass all.
_DEFAULT_STORES = "sqlite"
_DEFAULT_TEST_WORKERS = ci_shard_plan.DEFAULT_WORKERS
_CI_SPECIALIST_FAMILIES = tuple(name for name in ci_shard_plan.CI_FAMILIES if name != "general")
_MAX_GENERAL_SHARDS = max(ci_shard_plan.family("general").shards.values())


def _general_shards(stores: str) -> int:
    return ci_shard_plan.family("general").shards[stores]


def _specialist_lanes(
    stores: str, families: Sequence[str] = _CI_SPECIALIST_FAMILIES
) -> tuple[str, ...]:
    return tuple(lane for name in families for lane in ci_shard_plan.family(name).lanes(stores))


_ALL_SPECIALIST_LANES = tuple(
    lane for lane in ci_shard_plan.all_lanes() if not lane.startswith("general-")
)
_SQLITE_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")
_MINIMUM_NODE_VERSION = (22, 18, 0)
# On Linux, `playwright install --with-deps` runs apt, which exits 100 when
# another apt process (such as unattended-upgrades on a fresh runner) holds the
# dpkg lock. Retry after these delays so the lock holder can finish.
_PLAYWRIGHT_INSTALL_RETRY_DELAYS_S = (30.0, 90.0)

# Run once on every supported Python after the canonical nodes. The general lanes run
# 3.14 only, and these depend on each version's Task.uncancel() and cancellation delivery.
_VERSIONED_CANCELLATION_TESTS = (
    "tests/core/test_task_wait.py",
    "tests/core/test_verified_task_worker.py::"
    "test_worker_close_cancellation_preserves_settled_callback_failure",
)

_SQLITE_CANCELLATION_TESTS = (
    "tests/core/test_sqlite_session_store.py::"
    "test_sqlite_off_thread_writer_retains_connection_ownership_during_cancellation",
    "tests/core/test_sqlite_session_store.py::"
    "test_sqlite_pending_cancellation_retains_off_thread_connection_ownership",
    "tests/core/test_sqlite_session_store.py::"
    "test_sqlite_task_sweep_cannot_end_off_thread_connection_ownership",
    "tests/core/test_sqlite_session_store.py::"
    "test_sqlite_off_thread_reader_retains_connection_ownership_during_cancellation",
    "tests/core/test_sqlite_session_store.py::"
    "test_sqlite_off_thread_worker_failure_and_cancellation_remain_observable",
    "tests/core/test_sqlite_session_store.py::"
    "test_sqlite_in_memory_read_cancellation_serializes_shared_writer_connection",
    "tests/runtime/test_runtime_environment_cleanup.py::"
    "test_cancelled_sqlite_factory_checkpoint_preserves_committed_allocation",
    "tests/core/test_workspace_mutation_receipts.py::"
    "test_final_workspace_observer_restores_caller_cancellation_requests",
    "tests/core/test_workspace_mutation_receipts.py::"
    "test_delegated_stream_close_counts_checkpoint_cancellation_once",
    "tests/core/test_workspace_mutation_receipts.py::"
    "test_delegated_stream_close_distinguishes_restored_and_late_cancellation",
)

_RELEASE_OWNED_PATHS = (
    "dist",
    ".release-venv",
    ".release-all-venv",
    ".release-server-venv",
    ".release-sdist-venv",
)


@dataclass(frozen=True)
class VerificationScope:
    dashboard: bool
    release_artifacts: bool
    sqlite_cancellation: bool
    fault_injection: bool
    generated_projects: bool
    docker_coding: bool


_PACKAGE_VERIFICATION_GROUPS = (
    "core",
    "layout",
    "server",
    "evals",
    "eval-authoring",
    "campaign",
    "dashboard",
    "authoring",
    "coding",
    "docker",
    "service",
)
_PACKAGE_GROUPS = ("build", *_PACKAGE_VERIFICATION_GROUPS)


@dataclass(frozen=True)
class PackageStep:
    name: str
    command: str
    publishing_only: bool
    groups: tuple[str, ...] = _PACKAGE_VERIFICATION_GROUPS


@dataclass(frozen=True)
class CommandEvidence:
    label: str
    command: str
    cwd: str
    status: str
    returncode: int | None
    duration_seconds: float
    output_tail: tuple[str, ...]


class StepFailed(RuntimeError):
    pass


def _raise_open_file_limit(minimum: int = 8192) -> tuple[int, int]:
    """Give macOS test shards the descriptor headroom available in hosted CI."""

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = max(soft, minimum)
    if hard != resource.RLIM_INFINITY:
        target = min(target, hard)
    if target > soft:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    return soft, resource.getrlimit(resource.RLIMIT_NOFILE)[0]


def _package_temporary_parent() -> Path | None:
    """Avoid the /var and /tmp symlink aliases rejected by macOS path guards."""

    if platform.system() == "Darwin":
        return Path("/private/tmp")
    return None


def _validate_node_environment(runner: LocalCiRunner) -> None:
    if not runner.dry_run:
        for command in ("node", "npm"):
            if shutil.which(command) is None:
                raise RuntimeError(f"local CI requires {command} on PATH")
        raw_version = _capture(("node", "--version"), cwd=runner.root)
        match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", raw_version)
        if match is None:
            raise RuntimeError(f"could not parse Node.js version: {raw_version!r}")
        version = tuple(int(part) for part in match.groups())
        if version < _MINIMUM_NODE_VERSION:
            minimum = ".".join(str(part) for part in _MINIMUM_NODE_VERSION)
            raise RuntimeError(f"local CI requires Node.js >= {minimum}; found {raw_version}")
    runner.run("Node.js version", ("node", "--version"))
    runner.run("npm version", ("npm", "--version"))


class LocalCiRunner:
    def __init__(
        self,
        *,
        root: Path,
        dry_run: bool,
        keep_going: bool,
        test_workers: int = _DEFAULT_TEST_WORKERS,
        profile_tests: Path | None = None,
        stores: str = _DEFAULT_STORES,
        durations_output: Path | None = None,
    ) -> None:
        if test_workers not in range(1, 9):
            raise ValueError("test workers must be between 1 and 8")
        if stores not in _STORE_MODES:
            raise ValueError(f"stores must be one of {', '.join(_STORE_MODES)}")
        self.root = root
        self.dry_run = dry_run
        self.keep_going = keep_going
        self.test_workers = test_workers
        self.profile_tests = profile_tests
        self.stores = stores
        self.durations_output = durations_output
        self.evidence: list[CommandEvidence] = []
        self.failed = False

    def skip(self, label: str, command: str, *, reason: str) -> None:
        print(f"\n==> {label}")
        print(f"<== SKIP ({reason})")
        self.evidence.append(
            CommandEvidence(
                label=label,
                command=command,
                cwd=".",
                status="SKIP",
                returncode=None,
                duration_seconds=0.0,
                output_tail=(reason,),
            )
        )

    def run(
        self,
        label: str,
        command: Sequence[str] | str,
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        shell: bool = False,
        show_env: bool = True,
        proof_command: str | None = None,
        output_tail_lines: int = 80,
        retryable: bool = False,
    ) -> bool:
        """Run one command and record its evidence.

        A failed ``retryable`` command is recorded as ``RETRY`` and returns
        False without failing the run; the caller runs it again.
        """
        cwd = cwd or self.root
        command_text = command if isinstance(command, str) else shlex.join(command)
        recorded_command = proof_command or command_text
        if env and show_env:
            assignments = " ".join(
                f"{name}={shlex.quote(value)}" for name, value in sorted(env.items())
            )
            recorded_command = f"env {assignments} {recorded_command}"

        relative_cwd = _display_path(cwd, self.root)
        print(f"\n==> {label}")
        print(f"[{relative_cwd}] $ {recorded_command}")
        if self.dry_run:
            self.evidence.append(
                CommandEvidence(
                    label=label,
                    command=recorded_command,
                    cwd=relative_cwd,
                    status="PLANNED",
                    returncode=None,
                    duration_seconds=0.0,
                    output_tail=(),
                )
            )
            return True

        process_env = os.environ.copy()
        if env:
            process_env.update(env)
        argv: Sequence[str]
        if shell:
            argv = ("/bin/bash", "-eo", "pipefail", "-c", command_text)
        elif isinstance(command, str):
            raise TypeError("string commands require shell=True")
        else:
            argv = command

        started = time.monotonic()
        output_tail: deque[str] = deque(maxlen=output_tail_lines)
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=process_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            output_tail.append(line.rstrip("\n"))
        returncode = process.wait()
        duration = time.monotonic() - started
        status = "PASS" if returncode == 0 else "RETRY" if retryable else "FAIL"
        self.evidence.append(
            CommandEvidence(
                label=label,
                command=recorded_command,
                cwd=relative_cwd,
                status=status,
                returncode=returncode,
                duration_seconds=duration,
                output_tail=tuple(output_tail),
            )
        )
        print(f"<== {status} ({duration:.1f}s)")
        if returncode != 0:
            if retryable:
                return False
            self.failed = True
            if not self.keep_going:
                raise StepFailed(f"{label} failed with exit code {returncode}")
            return False
        return True


def _display_path(path: Path, root: Path) -> str:
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return str(path)
    return "." if relative == Path(".") else str(relative)


def _capture(argv: Sequence[str], *, cwd: Path) -> str:
    completed = subprocess.run(
        argv,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _git(root: Path, *args: str) -> str:
    return _capture(("git", *args), cwd=root)


@contextmanager
def _isolated_execution_worktree(source_root: Path, head_sha: str) -> Iterator[Path]:
    with tempfile.TemporaryDirectory(
        prefix="cayu-local-ci-worktree-",
        dir=_package_temporary_parent(),
    ) as parent:
        checkout = Path(parent) / "checkout"
        _capture(
            ("git", "worktree", "add", "--detach", str(checkout), head_sha),
            cwd=source_root,
        )
        try:
            yield checkout
        finally:
            completed = subprocess.run(
                ("git", "worktree", "remove", "--force", str(checkout)),
                cwd=source_root,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "could not remove isolated CI worktree: "
                    + (completed.stderr.strip() or completed.stdout.strip())
                )


def _resolve_scope(root: Path, base_sha: str, head_sha: str) -> VerificationScope:
    output = _capture(
        (
            sys.executable,
            "scripts/select_ci_jobs.py",
            "--base-sha",
            base_sha,
            "--head-sha",
            head_sha,
        ),
        cwd=root,
    )
    values: dict[str, bool] = {}
    for line in output.splitlines():
        name, separator, raw_value = line.partition("=")
        if not separator or raw_value not in {"true", "false"}:
            raise RuntimeError(f"unexpected CI scope output: {line!r}")
        values[name] = raw_value == "true"
    expected = {
        "dashboard",
        "release_artifacts",
        "sqlite_cancellation",
        "fault_injection",
        "generated_projects",
        "docker_coding",
    }
    if values.keys() != expected:
        raise RuntimeError(f"unexpected CI scope keys: {sorted(values)}")
    return VerificationScope(**values)


def _load_package_steps(manifest_path: Path) -> list[PackageStep]:
    """Load the canonical package lane without depending on a YAML package."""

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    if lines[:2] != ["version: 1", "steps:"]:
        raise RuntimeError("package CI manifest must start with version 1 and steps")
    step_lines = lines[2:]
    step_starts = [index for index, line in enumerate(step_lines) if line.startswith("  - ")]
    if not step_starts:
        raise RuntimeError("package CI manifest contains no steps")
    steps: list[PackageStep] = []
    for position, step_start in enumerate(step_starts):
        step_end = step_starts[position + 1] if position + 1 < len(step_starts) else len(step_lines)
        segment = step_lines[step_start:step_end]
        name = _manifest_scalar(segment[0], "name", list_item=True)
        command = _extract_manifest_run_scalar(segment)
        raw_publishing = next(
            (
                value
                for line in segment
                if (value := _manifest_scalar(line, "publishing")) is not None
            ),
            "false",
        )
        if not name or command is None:
            raise RuntimeError("every package CI step requires name and run")
        if raw_publishing not in {"true", "false"}:
            raise RuntimeError(
                f"package CI step {name!r} has invalid publishing value {raw_publishing!r}"
            )
        raw_groups = next(
            (value for line in segment if (value := _manifest_scalar(line, "groups")) is not None),
            "",
        )
        groups = tuple(value.strip() for value in raw_groups.split(",") if value.strip())
        if not groups or set(groups) - set(_PACKAGE_GROUPS):
            raise RuntimeError(f"package CI step {name!r} requires valid groups")
        steps.append(
            PackageStep(
                name=name,
                command=command,
                publishing_only=raw_publishing == "true",
                groups=groups,
            )
        )

    required_names = {
        "Verify immutable release state",
        "Check reproducible archives",
        "Check built-wheel authoring contract",
        "Check built-wheel secure public-service contract",
        "Check installed CLI version",
    }
    missing = required_names - {step.name for step in steps}
    if missing:
        raise RuntimeError(f"package CI manifest missed required steps: {sorted(missing)}")
    return steps


def _manifest_scalar(line: str, key: str, *, list_item: bool = False) -> str | None:
    prefix = f"  - {key}:" if list_item else f"    {key}:"
    if line.startswith(prefix):
        return line[len(prefix) :].strip().strip("\"'")
    return None


def _extract_manifest_run_scalar(segment: Sequence[str]) -> str | None:
    for index, line in enumerate(segment):
        raw_value = _manifest_scalar(line, "run")
        if raw_value is None:
            continue
        if raw_value not in {"|", "|-", ">", ">-"}:
            return raw_value
        key_indent = len(line) - len(line.lstrip())
        content_indent = key_indent + 2
        block_lines: list[str] = []
        for block_line in segment[index + 1 :]:
            if not block_line.strip():
                block_lines.append("")
                continue
            indentation = len(block_line) - len(block_line.lstrip())
            if indentation < content_indent:
                break
            block_lines.append(block_line[content_indent:])
        block = "\n".join(block_lines).rstrip()
        if raw_value.startswith(">"):
            return " ".join(part.strip() for part in block.splitlines() if part.strip())
        return block
    return None


def _ensure_exact_head(root: Path, requested_head: str) -> tuple[str, tuple[str, ...]]:
    current_sha = _git(root, "rev-parse", "HEAD")
    head_sha = _git(root, "rev-parse", requested_head)
    if current_sha != head_sha:
        raise RuntimeError(
            f"requested head {head_sha} is not checked out; current HEAD is {current_sha}"
        )
    unstaged = subprocess.run(("git", "diff", "--quiet"), cwd=root).returncode
    staged = subprocess.run(("git", "diff", "--cached", "--quiet"), cwd=root).returncode
    if unstaged != 0 or staged != 0:
        raise RuntimeError("tracked worktree or index changes exist; commit or isolate them first")
    status = _git(root, "status", "--short")
    untracked = tuple(line for line in status.splitlines() if line.startswith("?? "))
    return head_sha, untracked


def _run_static(runner: LocalCiRunner) -> None:
    runner.run("Install Python 3.11", ("uv", "python", "install", "3.11"))
    runner.run(
        "Sync static-check environment",
        (
            "uv",
            "sync",
            "--frozen",
            "--extra",
            "dev",
            "--extra",
            "server",
            "--extra",
            "browser",
            "--python",
            "3.11",
        ),
    )
    for label, command in (
        (
            "Source file size limits",
            (
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/size_report.py",
                "--check-source-size",
                "scripts/source_size_limits.json",
            ),
        ),
        (
            "Ruff lint",
            (
                "uv",
                "run",
                "--no-sync",
                "ruff",
                "check",
                "src/",
                "tests/",
                "examples/",
                "scripts/",
                "maintenance/",
            ),
        ),
        (
            "Ruff format",
            (
                "uv",
                "run",
                "--no-sync",
                "ruff",
                "format",
                "--check",
                "src/",
                "tests/",
                "examples/",
                "scripts/",
                "maintenance/",
            ),
        ),
        (
            "Ty type check",
            ("uv", "run", "--no-sync", "ty", "check", "src/cayu", "examples", "maintenance"),
        ),
        (
            "Sidecar manifest drift",
            (
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/generate_sidecar_manifest.py",
                "--check",
            ),
        ),
        (
            "SQLite schema snapshot drift",
            (
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/generate_sqlite_schema.py",
                "--check",
            ),
        ),
        (
            "Dashboard source-bundle drift",
            (
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/build_dashboard_source_bundle.py",
                "--check",
            ),
        ),
        ("Lockfile consistency", ("uv", "lock", "--check")),
    ):
        runner.run(label, command)


def _run_docker_prerequisite(runner: LocalCiRunner) -> None:
    runner.run(
        "Docker prerequisite",
        ("docker", "info", "--format", "{{.ServerVersion}} {{.OSType}}/{{.Architecture}}"),
    )


def _sync_python_test_environment(
    runner: LocalCiRunner, *, browser: bool, python_version: str = "3.14"
) -> None:
    if python_version not in _SQLITE_PYTHON_VERSIONS:
        raise ValueError(f"unsupported Python version: {python_version}")
    runner.run(f"Install Python {python_version}", ("uv", "python", "install", python_version))
    # General example contract tests import Playwright without launching a browser.
    # The aws extra lets lifecycle and client-token tests drive real botocore
    # signing, retry, and event hooks against a simulated HTTP transport.
    extras = ["--extra", "dev", "--extra", "server", "--extra", "browser", "--extra", "aws"]
    runner.run(
        f"Sync Python {python_version} test environment"
        + (" with browser support" if browser else ""),
        (
            "uv",
            "sync",
            "--frozen",
            *extras,
            "--python",
            python_version,
        ),
    )


_SHARD_PLUGIN = ("--rootdir", ".", "-c", "pyproject.toml", "-p", "scripts.ci_test_shards")


def _store_env(runner: LocalCiRunner, env: dict[str, str]) -> dict[str, str]:
    return {**env, ci_shard_plan.STORES_ENV: runner.stores}


def _run_test_collection(
    runner: LocalCiRunner, *, collected: Path | None = None, lanes: Path | None = None
) -> bool:
    # Serial full collection gates import errors, the duration snapshot and the
    # shard plan. Keep it off xdist: a worker can mask a UsageError as an
    # internal worker-finished assertion before any test has executed.
    # A test without a timing only makes the shards less even, and enough of them pile
    # up from changes that each passed. So a pull request or a push to main, which run
    # the SQLite stores, only reports it. The nightly, whose artifacts are what
    # refreshes the snapshot, runs every store and fails.
    current_durations = "1" if runner.stores == "all" else "report"
    return runner.run(
        f"Python 3.14 test collection, duration snapshot and shard plan ({runner.stores} stores)",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "--collect-only",
            "-qq",
            "-n",
            "0",
            *_SHARD_PLUGIN,
            "--ci-check-plan",
            *(("--ci-collected", str(collected)) if collected is not None else ()),
            *(("--ci-lanes", str(lanes)) if lanes is not None else ()),
        ),
        env=_store_env(runner, {"CAYU_REQUIRE_CURRENT_TEST_DURATIONS": current_durations}),
    )


def _test_selection(lane: str) -> tuple[str, ...]:
    return (*_SHARD_PLUGIN, "--ci-shard", lane)


def _test_execution_options(runner: LocalCiRunner, lane: str) -> tuple[str, ...]:
    family, _ = ci_shard_plan.lane_family(lane)
    # Work stealing lets idle workers take tests from a large file, which the
    # planner assumes when it predicts a lane as seconds / workers.
    # Capacity fixtures already create their own concurrent workers.
    workers = family.workers or runner.test_workers
    options: tuple[str, ...] = (
        "-n",
        str(workers),
        "--dist",
        family.distribution,
        "--durations=20",
    )
    if runner.durations_output is not None:
        options += ("--ci-durations", str(runner.durations_output / f"{lane}.json"))
    if runner.profile_tests is not None:
        options += (
            "--rootdir",
            ".",
            "-c",
            "pyproject.toml",
            "-p",
            "scripts.ci_test_profile",
            "--ci-profile",
            str(runner.profile_tests / f"{lane}.json"),
        )
    return options


def _run_general_shard(runner: LocalCiRunner, shard: int, *, python_version: str = "3.14") -> None:
    shards = _general_shards(runner.stores)
    if shard not in range(1, shards + 1):
        raise ValueError(f"general shard must be between 1 and {shards}")
    lane = f"general-{shard}"
    runner.run("Verify recording encoder prerequisite", ("ffmpeg", "-version"))
    runner.run(
        f"Python {python_version} general shard {shard}/{shards}",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            *_test_selection(lane),
            *_test_execution_options(runner, lane),
        ),
        env=_store_env(runner, _GENERAL_TEST_ENV),
    )


def _install_playwright_chromium(
    runner: LocalCiRunner,
    *,
    launcher: tuple[str, ...] = ("uv", "run", "--no-sync"),
    label: str = "Install Playwright Chromium",
    cwd: Path | None = None,
) -> None:
    playwright_command = [*launcher, "playwright", "install"]
    if platform.system() == "Linux":
        playwright_command.append("--with-deps")
    playwright_command.append("chromium")
    attempts = len(_PLAYWRIGHT_INSTALL_RETRY_DELAYS_S) + 1
    for attempt, delay_s in enumerate((*_PLAYWRIGHT_INSTALL_RETRY_DELAYS_S, None), start=1):
        attempt_label = label if attempt == 1 else f"{label} (attempt {attempt}/{attempts})"
        if (
            runner.run(
                attempt_label, tuple(playwright_command), cwd=cwd, retryable=delay_s is not None
            )
            or delay_s is None
        ):
            return
        print(f"{label} failed; retrying in {delay_s:g}s.")
        time.sleep(delay_s)


def _run_specialist_lane(runner: LocalCiRunner, lane: str) -> None:
    if lane.startswith("general-") or lane not in _specialist_lanes(
        runner.stores, (*_CI_SPECIALIST_FAMILIES, "qualification")
    ):
        raise ValueError(f"unknown specialist lane for {runner.stores} stores: {lane}")
    runner.run(
        f"Python 3.14 specialist lane {lane}",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            *_test_selection(lane),
            *_test_execution_options(runner, lane),
        ),
        env=_store_env(runner, _SPECIALIST_TEST_ENV),
    )


def _postgres_store_test_files(root: Path) -> tuple[str, ...]:
    tests = root / "tests"
    return tuple(
        sorted(
            path.relative_to(root).as_posix()
            for path in tests.rglob("test_*postgres*.py")
            if "qualification" not in path.relative_to(tests).parts
        )
    )


def _run_postgres_18(runner: LocalCiRunner) -> None:
    command = (
        "uv",
        "run",
        "--no-sync",
        "pytest",
        "-q",
        "-n",
        str(runner.test_workers),
        "--dist",
        "worksteal",
        "-m",
        ci_shard_plan.POSTGRES_MARKER,
        *_postgres_store_test_files(runner.root),
    )
    runner.run(
        "Python 3.14 Postgres store and migration tests on PostgreSQL 18",
        command,
        env=_POSTGRES_18_TEST_ENV,
    )


def _run_codex_sdk(runner: LocalCiRunner) -> None:
    runner.run("Install Python 3.14 for Codex SDK tests", ("uv", "python", "install", "3.14"))
    runner.run(
        "Sync Python 3.14 Codex SDK test environment",
        (
            "uv",
            "sync",
            "--frozen",
            "--extra",
            "dev",
            "--extra",
            "server",
            "--extra",
            "codex",
            "--python",
            "3.14",
        ),
    )
    runner.run(
        "Python 3.14 Codex SDK tests",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            "-n",
            str(runner.test_workers),
            "--dist",
            "worksteal",
            "-rs",
            *_CODEX_SDK_TESTS,
        ),
        env=_CODEX_SDK_TEST_ENV,
    )


def _run_general_shards(runner: LocalCiRunner, *, jobs: int) -> None:
    shards = _general_shards(runner.stores)
    if jobs not in range(1, _MAX_GENERAL_SHARDS + 1):
        raise ValueError(f"local general-shard jobs must be between 1 and {_MAX_GENERAL_SHARDS}")
    if runner.dry_run or jobs == 1:
        for shard in range(1, shards + 1):
            _run_general_shard(runner, shard)
        return

    shard_runners = {
        shard: LocalCiRunner(
            root=runner.root,
            dry_run=False,
            keep_going=False,
            test_workers=runner.test_workers,
            profile_tests=runner.profile_tests,
            stores=runner.stores,
            durations_output=runner.durations_output,
        )
        for shard in range(1, shards + 1)
    }
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="cayu-ci-shard") as executor:
        futures = {
            shard: executor.submit(_run_general_shard, shard_runner, shard)
            for shard, shard_runner in shard_runners.items()
        }
        for shard, future in futures.items():
            try:
                future.result()
            except (OSError, RuntimeError, ValueError) as exc:
                failures.append(f"shard {shard}: {exc}")

    for shard_runner in shard_runners.values():
        runner.evidence.extend(shard_runner.evidence)
        runner.failed = runner.failed or shard_runner.failed
    if failures:
        runner.failed = True
        if not runner.keep_going:
            raise StepFailed("general shard failures: " + "; ".join(failures))


def _run_python_suite(runner: LocalCiRunner, *, jobs: int) -> None:
    _sync_python_test_environment(runner, browser=False)
    # Hosted shards start alongside collection; locally a failed gate stops fan-out.
    if not _run_test_collection(runner):
        return
    _run_docker_prerequisite(runner)
    _run_general_shards(runner, jobs=jobs)
    _sync_python_test_environment(runner, browser=True)
    _install_playwright_chromium(runner)
    for lane in _specialist_lanes(runner.stores, (*_CI_SPECIALIST_FAMILIES, "qualification")):
        _run_specialist_lane(runner, lane)
    _run_postgres_18(runner)
    _run_codex_sdk(runner)


# The job stops after 5 minutes, so the 10 minutes pytest is set to wait before it prints every
# thread's stack never pass there. This leaves 3 minutes for the rest of the job, whose slowest
# green runs take under 2 in all, so even a hang in its last test prints its stack in time. It
# is also longer than a healthy test (about a second) and than a test that fails after both
# waits tests/worker_thread_waits.py limits, for its worker and in the worker it holds.
_SQLITE_CANCELLATION_STACKS_AFTER_S = (5 - 3) * 60
# -v prints a test's name before it runs, so a hang has a name as well.
_SQLITE_CANCELLATION_PYTEST = (
    "uv",
    "run",
    "--no-sync",
    "pytest",
    "-v",
    "-o",
    f"faulthandler_timeout={_SQLITE_CANCELLATION_STACKS_AFTER_S}",
)


def _run_sqlite_cancellation_version(runner: LocalCiRunner, python_version: str) -> None:
    if python_version not in _SQLITE_PYTHON_VERSIONS:
        raise ValueError(f"unsupported SQLite cancellation Python: {python_version}")
    runner.run(
        f"Install Python {python_version} for SQLite cancellation",
        ("uv", "python", "install", python_version),
    )
    runner.run(
        f"Sync Python {python_version} SQLite environment",
        (
            "uv",
            "sync",
            "--frozen",
            "--extra",
            "dev",
            "--extra",
            "server",
            "--python",
            python_version,
        ),
    )
    for attempt in range(1, 4):
        command = (*_SQLITE_CANCELLATION_PYTEST, *_SQLITE_CANCELLATION_TESTS)
        runner.run(
            f"SQLite cancellation Python {python_version}, attempt {attempt}/3",
            command,
            proof_command=(
                f"{shlex.join(_SQLITE_CANCELLATION_PYTEST)} "
                "<10 canonical SQLite cancellation nodes> "
                f"# sha256={hashlib.sha256(shlex.join(command).encode()).hexdigest()}"
            ),
        )
    runner.run(
        f"Cancellation semantics Python {python_version}",
        (*_SQLITE_CANCELLATION_PYTEST, *_VERSIONED_CANCELLATION_TESTS),
    )


def _run_sqlite_cancellation(runner: LocalCiRunner) -> None:
    for python_version in _SQLITE_PYTHON_VERSIONS:
        _run_sqlite_cancellation_version(runner, python_version)


# Pull requests inject at one point per distinct Runtime call site; main, tags
# and release PRs add every other point.
_FAULT_INJECTION_SAMPLE_MARKER = "fault_injection and not fault_injection_exhaustive"
_FAULT_INJECTION_EXHAUSTIVE_MARKER = "fault_injection"


_DOCKER_CODING_DOCKERFILE = "scripts/docker-coding-test.Dockerfile"
_DOCKER_CODING_TEST_IMAGE = "cayu-docker-coding-test:local"
_DOCKER_CODING_FANOUT_TEST = (
    "tests/environments/test_docker_coding_live.py::"
    "test_100_real_docker_environments_share_one_immutable_input"
)
_DOCKER_CODING_TESTS = (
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
    "tests/environments/test_external_agent_sandbox_keep_live.py",
    "tests/environments/test_terminal_disposal_retirement_live.py",
    "tests/evals/test_workflow_eval_target_docker_live.py",
)


def _run_docker_coding(
    runner: LocalCiRunner,
    *,
    image: str = _DOCKER_CODING_TEST_IMAGE,
    label: str | None = None,
) -> None:
    if label is not None:
        key, sep, _value = label.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--docker-coding-label must be KEY=VALUE: {label!r}")
    _run_docker_prerequisite(runner)
    _sync_python_test_environment(runner, browser=False)
    build_command: list[str] = [
        "docker",
        "build",
        "--file",
        _DOCKER_CODING_DOCKERFILE,
        "--tag",
        image,
    ]
    if label is not None:
        build_command.extend(("--label", label))
    build_command.append("scripts")
    runner.run(
        "Build pinned Docker coding test image",
        tuple(build_command),
    )
    docker_env = {
        "CAYU_DOCKER_CODING_IMAGE": image,
        "CAYU_REQUIRE_DOCKER_CODING": "1",
    }
    runner.run(
        "Real-container Docker coding tests",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            "-n",
            str(runner.test_workers),
            "--dist",
            "worksteal",
            "-m",
            "process",
            "-k",
            "not test_100_real_docker_environments_share_one_immutable_input",
            *_DOCKER_CODING_TESTS,
        ),
        env=docker_env,
    )
    # Run the 100-container fan-out test alone so it cannot starve concurrent
    # workers' Docker timeouts.
    runner.run(
        "Real-container Docker coding 100-container fan-out",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            "-n",
            "0",
            _DOCKER_CODING_FANOUT_TEST,
        ),
        env=docker_env,
    )


def _run_fault_injection(runner: LocalCiRunner, *, exhaustive: bool) -> None:
    _sync_python_test_environment(runner, browser=False)
    runner.run(
        f"Fault injection over Runtime scenarios ({'every point' if exhaustive else 'sample'})",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            "-n",
            str(runner.test_workers),
            "-m",
            _FAULT_INJECTION_EXHAUSTIVE_MARKER if exhaustive else _FAULT_INJECTION_SAMPLE_MARKER,
            "tests/fault_injection",
        ),
    )


def _run_dashboard(runner: LocalCiRunner) -> None:
    runner.run("Install Python 3.11 for dashboard", ("uv", "python", "install", "3.11"))
    runner.run(
        "Sync dashboard Python environment",
        (
            "uv",
            "sync",
            "--frozen",
            "--extra",
            "dev",
            "--extra",
            "server",
            "--python",
            "3.11",
        ),
    )
    dashboard = runner.root / "dashboard"
    _validate_node_environment(runner)
    for label, npm_args in (
        ("Dashboard install", ("ci",)),
        ("Dashboard lint", ("run", "lint")),
        ("Dashboard format", ("run", "format:check")),
        ("Dashboard tests", ("run", "test")),
        ("Dashboard typecheck", ("run", "typecheck")),
        ("Dashboard API drift", ("run", "check:api:repo")),
        ("Dashboard package build", ("run", "build:package")),
        (
            "Dashboard parts package",
            ("run", "build:parts", "--", "../src/cayu/data/dashboard_parts"),
        ),
    ):
        runner.run(label, ("npm", *npm_args), cwd=dashboard)
    # The prototype (the design reference) opens every page in a browser.
    _install_playwright_chromium(
        runner, launcher=("npx",), label="Dashboard prototype browser", cwd=dashboard
    )
    runner.run("Dashboard prototype pages", ("npm", "run", "test:prototype"), cwd=dashboard)
    # An app installs the packed parts with the generator's kit, builds, and drives them.
    runner.run("Dashboard parts consumer", ("node", "tests/dashboard_parts_consumer/run.mjs"))
    runner.run("Web app templates", ("python3", "scripts/build_app_web.py", "--check"))
    # The browser client served by mount_cayu is plain JavaScript outside the
    # dashboard package; its behavior tests need only Node's built-in runner.
    runner.run("Browser client tests", ("node", "--test", "tests/browser_client/*.test.mjs"))
    runner.run(
        "Served browser client contract",
        (
            "uv",
            "run",
            "--no-sync",
            "pytest",
            "-q",
            "tests/server/test_browser_client.py::test_served_browser_client_connects_to_real_contract",
            "tests/server/test_browser_client.py::test_watch_inbox_reports_what_changed_in_real_answers_and_nothing_else",
        ),
    )
    runner.run(
        "Packaged dashboard assets unchanged",
        """
status="$(git status --porcelain -- src/cayu/server/dashboard src/cayu/data/dashboard_parts)"
if test -n "$status"; then
  echo "$status"
  git diff --stat -- src/cayu/server/dashboard src/cayu/data/dashboard_parts
  exit 1
fi
""".strip(),
        shell=True,
    )


def _run_generated_projects(runner: LocalCiRunner, case: str | None = None) -> None:
    """Generate each preset case's project from this checkout and run what its own CI runs.

    Without a case, every case, one after another (scripts/check_generated_project.py).
    """

    runner.run("Sync generator environment", ("uv", "sync", "--frozen"))
    _validate_node_environment(runner)
    runner.run(
        f"Generated project {case}" if case else "Generated projects",
        (
            "uv",
            "run",
            "--no-sync",
            "python",
            "scripts/check_generated_project.py",
            *((case,) if case else ()),
        ),
    )


def _prepare_package_environment(runner: LocalCiRunner) -> None:
    runner.run("Install Python 3.11 for package checks", ("uv", "python", "install", "3.11"))
    runner.run(
        "Sync Python 3.11 package environment",
        (
            "uv",
            "sync",
            "--frozen",
            "--extra",
            "dev",
            "--extra",
            "server",
            "--extra",
            "browser",
            "--python",
            "3.11",
        ),
    )
    _validate_node_environment(runner)
    runner.run("Verify ripgrep prerequisite", ("rg", "--version"))
    _run_docker_prerequisite(runner)


def _run_release_artifacts(
    runner: LocalCiRunner,
    temporary_root: Path,
    *,
    publishing: bool,
    group: str | None = None,
    artifacts: Path | None = None,
) -> None:
    # macOS exposes /tmp and /var as symlinks. Package security checks reject
    # traversing either alias, so pass their canonical /private/... destination.
    temporary_root = temporary_root.resolve()
    existing = [
        name
        for name in _RELEASE_OWNED_PATHS
        if (runner.root / name).exists() or (runner.root / name).is_symlink()
    ]
    if existing and not runner.dry_run:
        raise RuntimeError(
            "release checks require these script-owned paths to be absent: " + ", ".join(existing)
        )
    if not runner.dry_run and shutil.which("rg") is None:
        raise RuntimeError("release checks require rg on PATH")

    if group not in (None, *_PACKAGE_GROUPS):
        raise ValueError("unknown package group")
    if group in _PACKAGE_VERIFICATION_GROUPS:
        if artifacts is None:
            raise ValueError("package verification groups require --package-artifacts")
        if not runner.dry_run:
            archives = list(artifacts.iterdir())
            if (
                len(archives) != 2
                or any(not path.is_file() or path.is_symlink() for path in archives)
                or sum(path.name.endswith(".whl") for path in archives) != 1
                or sum(path.name.endswith(".tar.gz") for path in archives) != 1
            ):
                raise ValueError("package artifacts require exactly one wheel and source archive")
            shutil.copytree(artifacts, runner.root / "dist" / "first")
    elif artifacts is not None:
        raise ValueError("package artifacts are only accepted by verification groups")

    github_ref = "refs/heads/local-pr"
    github_ref_name = "local-pr"
    if publishing and not runner.dry_run:
        tags = tuple(
            tag
            for tag in _git(runner.root, "tag", "--points-at", "HEAD", "--list", "v*").splitlines()
            if tag
        )
        if len(tags) != 1:
            raise RuntimeError(
                "publishing verification requires HEAD to have exactly one v* tag; "
                f"found {len(tags)}"
            )
        github_ref_name = tags[0]
        github_ref = f"refs/tags/{github_ref_name}"
    github_output = str(temporary_root / "github-output")
    if os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_OUTPUT"):
        github_output = os.environ["GITHUB_OUTPUT"]
    release_env = {
        "GITHUB_WORKSPACE": str(runner.root),
        "GITHUB_REF": github_ref,
        "GITHUB_REF_NAME": github_ref_name,
        "GITHUB_OUTPUT": github_output,
        "RUNNER_TEMP": str(temporary_root),
        "TMPDIR": str(temporary_root),
        "PATH": os.environ["PATH"],
        # Release environments get their own copies, so no step can change uv's cache
        # through a hardlinked installed file.
        "UV_LINK_MODE": "copy",
    }
    steps = _load_package_steps(runner.root / "scripts/package_ci_steps.yml")
    preserve_distribution = group == "build" or (
        publishing and os.environ.get("GITHUB_ACTIONS") == "true"
    )
    try:
        _prepare_package_environment(runner)
        for step in steps:
            if group is not None and group not in step.groups:
                continue
            command = step.command
            if platform.system() != "Linux":
                command = command.replace(
                    "playwright install --with-deps chromium",
                    "playwright install chromium",
                )
            proof_command = (
                "bash -eo pipefail <canonical package step "
                f"{shlex.quote(step.name)}> # sha256="
                f"{hashlib.sha256(command.encode()).hexdigest()}"
            )
            if step.publishing_only and not publishing:
                runner.skip(
                    f"Publishing only: {step.name}",
                    proof_command,
                    reason="pass --publishing only when preparing a publication",
                )
                continue
            runner.run(
                f"Release artifacts: {step.name}",
                command,
                shell=True,
                env=release_env,
                show_env=False,
                proof_command=proof_command,
                output_tail_lines=12,
            )
    finally:
        if not runner.dry_run:
            for name in _RELEASE_OWNED_PATHS:
                if preserve_distribution and name == "dist":
                    continue
                path = runner.root / name
                if path.is_symlink() or path.is_file():
                    path.unlink(missing_ok=True)
                elif path.is_dir():
                    shutil.rmtree(path)


def _write_proof(
    path: Path,
    *,
    status: str,
    started_at: datetime,
    finished_at: datetime,
    root: Path,
    base_sha: str,
    head_sha: str,
    merge_base: str,
    changed_paths: Sequence[str],
    scope: VerificationScope,
    source_untracked: Sequence[str],
    execution_untracked: Sequence[str],
    open_file_limits: tuple[int, int],
    jobs: int,
    stores: str,
    publishing: bool,
    exhaustive_fault_injection: bool,
    evidence: Sequence[CommandEvidence],
    error: str | None,
) -> None:
    status_counts = {
        status_name: sum(item.status == status_name for item in evidence)
        for status_name in ("PASS", "FAIL", "RETRY", "SKIP", "PLANNED")
    }
    lines = [
        "# Local PR CI proof",
        "",
        f"- Status: **{status}**",
        f"- Commit tested: `{head_sha}`",
        f"- Requested base: `{base_sha}`",
        f"- Merge base: `{merge_base}`",
        f"- Source repository: `{root}`",
        "- Execution checkout: fresh detached worktree at the tested commit",
        f"- Platform: `{platform.system()} {platform.machine()}`",
        "- Open-file soft limit: "
        f"`{open_file_limits[0]}` before runner setup; `{open_file_limits[1]}` during tests",
        f"- Started: `{started_at.isoformat()}`",
        f"- Finished: `{finished_at.isoformat()}`",
        f"- Execution: GitHub's {_general_shards(stores)} general Python shards "
        f"({stores} stores) run with `{jobs}` local "
        "worker(s); specialist lanes remain serial; this does not claim the Ubuntu "
        "runner or its separate-machine topology",
        "- Command counts: "
        f"`{status_counts['PASS']} passed`, `{status_counts['FAIL']} failed`, "
        f"`{status_counts['SKIP']} skipped`, `{status_counts['PLANNED']} planned`, "
        f"`{status_counts['RETRY']} retried`",
        "",
        "## Selected scope",
        "",
        f"- `dashboard={str(scope.dashboard).lower()}`",
        f"- `release_artifacts={str(scope.release_artifacts).lower()}`",
        f"- `sqlite_cancellation={str(scope.sqlite_cancellation).lower()}`",
        f"- `fault_injection={str(scope.fault_injection).lower()}`",
        f"- `generated_projects={str(scope.generated_projects).lower()}`",
        f"- `docker_coding={str(scope.docker_coding).lower()}`",
        f"- `fault_injection_points={'every' if exhaustive_fault_injection else 'sample'}`",
        f"- `publishing={str(publishing).lower()}`",
        "",
        "## Changed paths",
        "",
    ]
    lines.extend(f"- `{path_name}`" for path_name in changed_paths)
    if not changed_paths:
        lines.append("- None")
    lines.extend(("", "## Working-tree evidence", ""))
    lines.append("- Source tracked worktree and index were clean before execution.")
    if source_untracked:
        lines.append(
            "- Source untracked paths were recorded but absent from the isolated execution checkout:"
        )
        lines.extend(f"  - `{item[3:]}`" for item in source_untracked)
    else:
        lines.append("- No source untracked paths were present.")
    if execution_untracked:
        lines.append("- Untracked paths generated inside the isolated checkout during execution:")
        lines.extend(f"  - `{item[3:]}`" for item in execution_untracked)
    else:
        lines.append("- No non-ignored untracked paths were generated during execution.")
    if error:
        lines.extend(("", "## Failure", "", f"`{error}`"))
    lines.extend(("", "## Command results", ""))
    for item in evidence:
        lines.extend(
            (
                f"### {item.status}: {item.label}",
                "",
                f"- Working directory: `{item.cwd}`",
                f"- Exit code: `{item.returncode}`"
                if item.returncode is not None
                else "- Exit code: not run",
                f"- Duration: `{item.duration_seconds:.1f}s`",
                "",
                "```bash",
                item.command,
                "```",
            )
        )
        if item.output_tail:
            lines.extend(("", "Output tail:", "", "````text", *item.output_tail, "````"))
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lane",
        choices=(
            "static",
            "collection",
            "plan",
            "general",
            "specialist",
            "postgres-18",
            "codex-sdk",
            "sqlite-cancellation",
            "fault-injection",
            "docker-coding",
            "dashboard",
            "generated-project",
            "package",
        ),
        help="run one canonical lane (used by GitHub Actions); plan prints the shard plan",
    )
    parser.add_argument(
        "--shard",
        type=int,
        help="general lane shard, from 1 through the general shard count for --stores",
    )
    parser.add_argument(
        "--specialist-lane",
        choices=_ALL_SPECIALIST_LANES,
        help="specialist lane identity",
    )
    parser.add_argument(
        "--generated-project",
        help="generated-project lane: the case (scripts/check_generated_project.py --list)",
    )
    parser.add_argument(
        "--docker-coding-image",
        default=_DOCKER_CODING_TEST_IMAGE,
        help=(
            "docker-coding lane: image tag to build and test "
            f"(default: {_DOCKER_CODING_TEST_IMAGE})"
        ),
    )
    parser.add_argument(
        "--docker-coding-label",
        default=None,
        help="docker-coding lane: optional KEY=VALUE label applied to the built image",
    )
    parser.add_argument("--package-group", choices=_PACKAGE_GROUPS)
    parser.add_argument("--package-artifacts", type=Path)
    parser.add_argument(
        "--stores",
        choices=_STORE_MODES,
        # Normalized like ci_shard_plan.store_mode(); argparse skips choices for defaults.
        default=(os.environ.get(ci_shard_plan.STORES_ENV) or "").strip().lower() or _DEFAULT_STORES,
        help=(
            "store variants to test: sqlite (pull requests) or all (nightly and releases); "
            f"default: ${ci_shard_plan.STORES_ENV} or {_DEFAULT_STORES}"
        ),
    )
    parser.add_argument(
        "--test-collected",
        type=Path,
        help="collection lane: write every collected node ID to this file",
    )
    parser.add_argument(
        "--test-lanes",
        type=Path,
        help="collection lane: write each collected test's lane family to this JSON file",
    )
    parser.add_argument(
        "--test-durations",
        type=Path,
        help="test lanes: write measured per-test seconds to DIRECTORY/<lane>.json",
    )
    parser.add_argument(
        "--test-workers",
        type=int,
        choices=range(1, 9),
        default=_DEFAULT_TEST_WORKERS,
        help=(
            f"workers per general/parallel specialist job (default: {_DEFAULT_TEST_WORKERS}; "
            "capacity lanes stay at 1)"
        ),
    )
    parser.add_argument(
        "--profile-tests",
        type=Path,
        help="write per-lane pytest resource/timing JSON to this directory and print it in the log",
    )
    parser.add_argument(
        "--python-version",
        choices=_SQLITE_PYTHON_VERSIONS,
        help="Python version for the sqlite-cancellation or general lane (default 3.14 for general)",
    )
    parser.add_argument(
        "--exhaustive-fault-injection",
        action="store_true",
        help="inject faults at every point instead of the pull-request sample",
    )
    parser.add_argument(
        "--base",
        default="origin/main",
        help="PR base ref or SHA (default: origin/main; this script never fetches it)",
    )
    parser.add_argument("--head", default="HEAD", help="checked-out PR head ref or SHA")
    parser.add_argument(
        "--proof",
        type=Path,
        help="Markdown proof path (default: /tmp/cayu-local-ci-proof-<sha>.md)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="run every retained PR lane instead of using changed-path selection",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve scope and print commands without executing them",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="continue after command failures and report all observed failures",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        choices=range(1, _MAX_GENERAL_SHARDS + 1),
        default=2,
        help="concurrent local general shards (default: 2; specialist lanes stay serial)",
    )
    parser.add_argument(
        "--publishing",
        action="store_true",
        help="include immutable release-note and published-version checks",
    )
    args = parser.parse_args(argv)
    for name in ("profile_tests", "test_collected", "test_lanes", "test_durations"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    return args


def _fatal(message: str) -> NoReturn:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def _run_ci_lane(args: argparse.Namespace) -> int:
    root = Path(_capture(("git", "rev-parse", "--show-toplevel"), cwd=Path.cwd()))
    _raise_open_file_limit()
    runner = LocalCiRunner(
        root=root,
        dry_run=args.dry_run,
        keep_going=False,
        test_workers=args.test_workers,
        profile_tests=args.profile_tests,
        stores=args.stores,
        durations_output=args.test_durations,
    )
    try:
        if args.lane == "static":
            _run_static(runner)
        elif args.lane == "collection":
            _sync_python_test_environment(runner, browser=False)
            _run_test_collection(runner, collected=args.test_collected, lanes=args.test_lanes)
        elif args.lane == "plan":
            plan = ci_shard_plan.build_plan(root, args.stores)
            print("\n".join(ci_shard_plan.describe(plan, ci_shard_plan.CI_FAMILIES)))
        elif args.lane == "general":
            if args.shard is None:
                raise ValueError("--lane general requires --shard")
            python_version = args.python_version or "3.14"
            _run_docker_prerequisite(runner)
            _sync_python_test_environment(runner, browser=False, python_version=python_version)
            _run_general_shard(runner, args.shard, python_version=python_version)
        elif args.lane == "specialist":
            if args.specialist_lane is None:
                raise ValueError("--lane specialist requires --specialist-lane")
            _run_docker_prerequisite(runner)
            _sync_python_test_environment(runner, browser=True)
            if args.specialist_lane.startswith("qualification-"):
                _install_playwright_chromium(runner)
            _run_specialist_lane(runner, args.specialist_lane)
        elif args.lane == "postgres-18":
            _run_docker_prerequisite(runner)
            _sync_python_test_environment(runner, browser=False)
            _run_postgres_18(runner)
        elif args.lane == "codex-sdk":
            _run_codex_sdk(runner)
        elif args.lane == "sqlite-cancellation":
            if args.python_version is None:
                raise ValueError("--lane sqlite-cancellation requires --python-version")
            _run_sqlite_cancellation_version(runner, args.python_version)
        elif args.lane == "fault-injection":
            _run_fault_injection(runner, exhaustive=args.exhaustive_fault_injection)
        elif args.lane == "docker-coding":
            _run_docker_coding(
                runner,
                image=args.docker_coding_image,
                label=args.docker_coding_label,
            )
        elif args.lane == "dashboard":
            _run_dashboard(runner)
        elif args.lane == "generated-project":
            if args.generated_project is None:
                raise ValueError("--lane generated-project requires --generated-project")
            _run_generated_projects(runner, args.generated_project)
        elif args.lane == "package":
            with tempfile.TemporaryDirectory(
                prefix="cayu-local-package-ci-",
                dir=_package_temporary_parent(),
            ) as temporary:
                _run_release_artifacts(
                    runner,
                    Path(temporary),
                    publishing=args.publishing,
                    group=args.package_group,
                    artifacts=args.package_artifacts,
                )
        else:  # pragma: no cover - argparse owns the closed choice set
            raise ValueError(f"unknown CI lane: {args.lane}")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 1 if runner.failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = _parse_args(argv)
    if args.lane is not None:
        return _run_ci_lane(args)
    try:
        source_root = Path(_capture(("git", "rev-parse", "--show-toplevel"), cwd=Path.cwd()))
        head_sha, source_untracked = _ensure_exact_head(source_root, args.head)
        base_sha = _git(source_root, "rev-parse", args.base)
        merge_base = _git(source_root, "merge-base", base_sha, head_sha)
        changed_output = _git(
            source_root,
            "diff",
            "--name-only",
            "--no-renames",
            f"{base_sha}...{head_sha}",
        )
        changed_paths = tuple(line for line in changed_output.splitlines() if line)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        _fatal(str(exc))

    proof_path = args.proof
    if proof_path is None:
        proof_path = Path("/tmp") / f"cayu-local-ci-proof-{head_sha[:12]}.md"
    elif not proof_path.is_absolute():
        proof_path = source_root / proof_path

    try:
        open_file_limits = _raise_open_file_limit()
    except (OSError, ValueError) as exc:
        _fatal(f"could not raise the open-file limit for CI parity: {exc}")

    started_at = datetime.now(timezone.utc)  # noqa: UP017 - system Python 3.9
    try:
        with _isolated_execution_worktree(source_root, head_sha) as execution_root:
            _, initial_execution_untracked = _ensure_exact_head(execution_root, head_sha)
            if initial_execution_untracked:
                raise RuntimeError("isolated CI worktree unexpectedly contains untracked paths")
            scope = (
                VerificationScope(True, True, True, True, True, True)
                if args.all
                else _resolve_scope(execution_root, base_sha, head_sha)
            )
            # A release runs every fault-injection point and the live Docker coding lane, as tag CI does.
            if args.publishing:
                scope = replace(
                    scope, release_artifacts=True, fault_injection=True, docker_coding=True
                )
            exhaustive_fault_injection = args.exhaustive_fault_injection or args.publishing

            print(f"Repository: {source_root}")
            print(f"Execution:  isolated detached worktree at {head_sha}")
            print(f"Head:       {head_sha}")
            print(f"Base:       {base_sha}")
            print(
                "Scope:      "
                f"dashboard={scope.dashboard} "
                f"release_artifacts={scope.release_artifacts} "
                f"sqlite_cancellation={scope.sqlite_cancellation} "
                f"fault_injection={scope.fault_injection} "
                f"generated_projects={scope.generated_projects} "
                f"docker_coding={scope.docker_coding} "
                f"fault_injection_points={'every' if exhaustive_fault_injection else 'sample'} "
                f"publishing={args.publishing} jobs={args.jobs}"
            )
            print(f"Open files: soft limit {open_file_limits[0]} -> {open_file_limits[1]}")
            if source_untracked:
                print("Source untracked paths (excluded by isolated execution):")
                for item in source_untracked:
                    print(f"  {item}")

            runner = LocalCiRunner(
                root=execution_root,
                dry_run=args.dry_run,
                keep_going=args.keep_going,
                test_workers=args.test_workers,
                profile_tests=args.profile_tests,
                stores=args.stores,
            )
            error: str | None = None
            interrupted = False
            execution_untracked: tuple[str, ...] = ()
            with tempfile.TemporaryDirectory(
                prefix="cayu-local-pr-ci-",
                dir=_package_temporary_parent(),
            ) as temporary_directory:
                try:
                    _run_static(runner)
                    _run_python_suite(runner, jobs=args.jobs)
                    if scope.sqlite_cancellation:
                        _run_sqlite_cancellation(runner)
                    if scope.fault_injection:
                        _run_fault_injection(runner, exhaustive=exhaustive_fault_injection)
                    if scope.docker_coding:
                        _run_docker_coding(runner)
                    if scope.dashboard:
                        _run_dashboard(runner)
                    if scope.generated_projects:
                        _run_generated_projects(runner)
                    if scope.release_artifacts:
                        _run_release_artifacts(
                            runner,
                            Path(temporary_directory),
                            publishing=args.publishing,
                        )
                    runner.run(
                        "Exact head and tracked tree remain clean",
                        (
                            f'test "$(git rev-parse HEAD)" = "{head_sha}"\n'
                            "git diff --exit-code\n"
                            "git diff --cached --exit-code"
                        ),
                        shell=True,
                    )
                    _, execution_untracked = _ensure_exact_head(execution_root, head_sha)
                except KeyboardInterrupt:
                    interrupted = True
                    error = "interrupted by user"
                except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                    runner.failed = True
                    error = str(exc)

            if interrupted:
                status = "INTERRUPTED"
            elif args.dry_run:
                status = "DRY RUN"
            elif runner.failed:
                status = "FAIL"
            else:
                status = "PASS"
            finished_at = datetime.now(timezone.utc)  # noqa: UP017 - system Python 3.9
            _write_proof(
                proof_path,
                status=status,
                started_at=started_at,
                finished_at=finished_at,
                root=source_root,
                base_sha=base_sha,
                head_sha=head_sha,
                merge_base=merge_base,
                changed_paths=changed_paths,
                scope=scope,
                source_untracked=source_untracked,
                execution_untracked=execution_untracked,
                open_file_limits=open_file_limits,
                jobs=args.jobs,
                stores=runner.stores,
                publishing=args.publishing,
                exhaustive_fault_injection=exhaustive_fault_injection,
                evidence=runner.evidence,
                error=error,
            )
            print(f"\nProof: {proof_path}")
            print(f"Result: {status}")
            if interrupted:
                return 130
            return 1 if runner.failed else 0
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        _fatal(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
