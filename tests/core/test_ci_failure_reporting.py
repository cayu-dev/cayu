"""Failed phases remain diagnosable without the final summary or artifacts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests import conftest as reporting


@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
def test_ci_failure_evidence_is_bounded_and_emitted_once(tmp_path, monkeypatch, capsys, phase):
    monkeypatch.setattr(reporting, "_CI_FAILURE_LOGGING", True)
    report = SimpleNamespace(
        nodeid="test_example.py::test_failed",
        when=phase,
        duration=0.1,
        outcome="failed",
        failed=True,
        longreprtext="x" * 20000,
    )
    reporting.pytest_runtest_logreport(report)
    assert capsys.readouterr().err == (f"\nCI failure: {report.nodeid} [{phase}]\n{'x' * 16384}\n")
    # Workers/non-CI runs neither emit duplicate diagnostics nor write reports.
    monkeypatch.setattr(reporting, "_CI_FAILURE_LOGGING", False)
    reporting.pytest_runtest_logreport(report)
    assert not capsys.readouterr().err
    assert not (tmp_path / ".ci-test-reports.jsonl").exists()


def test_ci_controller_prints_failure_before_summary_with_xdist(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "conftest.py").write_text('pytest_plugins = ["tests.conftest"]\n')
    (tmp_path / "test_sample.py").write_text(
        "def test_failure():\n    assert False, 'ci-immediate-evidence'\n"
        "def test_success():\n    assert True\n"
    )
    env = os.environ.copy()
    env.pop("CAYU_CI_REPORT_OWNER_PID", None)
    env.pop("CAYU_REQUIRE_CURRENT_TEST_DURATIONS", None)
    env["GITHUB_ACTIONS"] = "true"
    env["PYTHONPATH"] = os.pathsep.join((str(root), str(root / "src")))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", "2", "--splits", "1", "--group", "1"],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1, result.stdout
    assert result.stdout.count("CI failure: test_sample.py::test_failure [call]") == 1
    assert result.stdout.index("CI failure:") < result.stdout.index("FAILURES")
    assert "ci-immediate-evidence" in result.stdout
    for name in ("test_failure", "test_success"):
        started = f"CI test started: test_sample.py::{name}"
        finished = f"CI test finished: test_sample.py::{name}"
        assert result.stdout.count(started) == 1
        assert result.stdout.count(finished) == 1
        assert result.stdout.index(started) < result.stdout.index(finished)
    assert not (tmp_path / ".ci-test-reports.jsonl").exists()


def test_ci_progress_is_silent_outside_controller(monkeypatch, capsys):
    monkeypatch.setattr(reporting, "_CI_FAILURE_LOGGING", False)
    reporting.pytest_runtest_logstart("test_example.py::test_ok", ("test_example.py", 1, "test_ok"))
    reporting.pytest_runtest_logfinish(
        "test_example.py::test_ok", ("test_example.py", 1, "test_ok")
    )
    assert not capsys.readouterr().err


def test_ci_progress_bounds_a_long_node_id(monkeypatch, capsys):
    monkeypatch.setattr(reporting, "_CI_FAILURE_LOGGING", True)
    limit = reporting._CI_LOG_TEXT_CHARS
    nodeid = f"test_example.py::test_long[{'x' * limit * 4}]"
    location = ("test_example.py", 1, "test_long")
    reporting.pytest_runtest_logstart(nodeid, location)
    reporting.pytest_runtest_logfinish(nodeid, location)
    reporting.pytest_runtest_logreport(
        SimpleNamespace(nodeid=nodeid, when="call", failed=True, longreprtext="boom")
    )
    lines = [line for line in capsys.readouterr().err.splitlines() if line]
    assert [line.split(":", 1)[0] for line in lines] == [
        "CI test started",
        "CI test finished",
        "CI failure",
        "boom",
    ]
    for line in lines[:3]:
        assert nodeid[:limit] in line
        assert nodeid not in line
        assert len(line) < 2 * limit
    # Distinct long ids with the same start stay distinguishable.
    other = nodeid[:-1] + "y]"
    assert reporting._ci_node_label(other) != reporting._ci_node_label(nodeid)
    assert reporting._ci_node_label("test_example.py::test_ok") == "test_example.py::test_ok"
