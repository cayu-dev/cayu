"""Unit-test when a push to main may reuse a pull request run's Python tests."""

from __future__ import annotations

import copy

import pytest
from scripts import ci_same_tree
from scripts.ci_same_tree import artifact_name, find_tested_run

_REPOSITORY = "example/app"
_RUN = f"repos/{_REPOSITORY}/actions/runs/7"
_JOBS = f"{_RUN}/jobs?filter=latest&per_page=100"
_ARTIFACTS = f"repos/{_REPOSITORY}/actions/artifacts?name=tested-tree-abc&per_page=100"
_RESPONSES = {
    f"repos/{_REPOSITORY}/git/commits/merged": {"tree": {"sha": "abc"}},
    _ARTIFACTS: {"artifacts": [{"expired": False, "workflow_run": {"id": 7}}]},
    _RUN: {
        "path": ".github/workflows/ci.yml",
        "event": "pull_request",
        "head_repository": {"full_name": _REPOSITORY},
        "status": "completed",
        "conclusion": "success",
    },
    _JOBS: {
        "total_count": 3,
        "jobs": [
            {"name": "Static checks", "conclusion": "success"},
            {"name": "Dashboard", "conclusion": "skipped"},
            {"name": "Python tests / Test shard 1", "conclusion": "success"},
        ],
    },
}


def _find(path=None, change=None):
    responses = copy.deepcopy(_RESPONSES)
    if path is not None:
        responses[path].update(change)
    return find_tested_run(responses.__getitem__, _REPOSITORY, "merged")


def test_a_passed_pull_request_run_on_the_same_tree_is_found():
    run_id, reason = _find()
    assert run_id == 7
    assert "tree abc" in reason


@pytest.mark.parametrize(
    ("path", "change", "reason"),
    [
        (_ARTIFACTS, {"artifacts": []}, "no pull request run tested"),
        (
            _ARTIFACTS,
            {"artifacts": [{"expired": True, "workflow_run": {"id": 7}}]},
            "no pull request run tested",
        ),
        (_RUN, {"path": ".github/workflows/other.yml"}, "not a pull request run"),
        (_RUN, {"event": "push"}, "not a pull request run"),
        (_RUN, {"head_repository": {"full_name": "someone/app"}}, "another repository"),
        (_RUN, {"head_repository": None}, "another repository"),
        (_RUN, {"status": "in_progress", "conclusion": None}, "in_progress"),
        (_RUN, {"conclusion": "failure"}, "failure"),
        (_JOBS, {"total_count": 101}, "more than 100 jobs"),
        # A skipped reusable workflow is listed as one job under its own name.
        (
            _JOBS,
            {"total_count": 1, "jobs": [{"name": "Python tests", "conclusion": "skipped"}]},
            "ran no Python test jobs",
        ),
        (
            _JOBS,
            {
                "total_count": 1,
                "jobs": [{"name": "Python tests / Test shard 1", "conclusion": "skipped"}],
            },
            "did not pass",
        ),
    ],
)
def test_anything_short_of_a_passed_run_tests_everything(path, change, reason):
    run_id, why = _find(path, change)
    assert run_id is None
    assert reason in why


def test_a_later_run_counts_when_an_earlier_one_does_not():
    responses = copy.deepcopy(_RESPONSES)
    responses[_ARTIFACTS]["artifacts"].append({"expired": False, "workflow_run": {"id": 9}})
    responses[_RUN]["conclusion"] = "cancelled"
    responses[_RUN.replace("/7", "/9")] = copy.deepcopy(_RESPONSES[_RUN])
    responses[_JOBS.replace("/7/", "/9/")] = copy.deepcopy(_RESPONSES[_JOBS])
    assert find_tested_run(responses.__getitem__, _REPOSITORY, "merged")[0] == 9


@pytest.fixture
def github_env(monkeypatch, tmp_path):
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_REPOSITORY", _REPOSITORY)
    monkeypatch.setenv("GITHUB_SHA", "merged")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    return output


def test_the_recorded_artifact_is_the_one_main_looks_for(github_env, tmp_path):
    written = tmp_path / "tree"
    arguments = ["record", "--file", str(written)]
    assert ci_same_tree.main(arguments, get=_RESPONSES.__getitem__) == 0
    assert github_env.read_text() == f"artifact={artifact_name('abc')}\n"
    assert written.read_text() == "abc\n"
    assert artifact_name("abc") in _ARTIFACTS


def test_find_reports_its_answer_and_a_failed_lookup_answers_no(github_env, capsys):
    assert ci_same_tree.main(["find"], get=_RESPONSES.__getitem__) == 0

    def unavailable(path):
        raise TimeoutError("no answer")

    assert ci_same_tree.main(["find"], get=unavailable) == 0
    assert github_env.read_text() == "same_tree=true\nsame_tree=false\n"
    assert "could not look: TimeoutError" in capsys.readouterr().out
