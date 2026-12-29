#!/usr/bin/env python3
"""Tell a push to main that a pull request run already tested exactly these files.

A pull request run tests the merge of its head into main as main was when the run started.
When nothing else landed before it merged, the merged commit has the same Git tree: every
file, workflows included, is byte for byte what that run tested. ``ci.yml`` then skips the
Python test jobs on main, which run the same way in both places. The other gates still run,
because a pull request runs only the ones its changed paths select, and a sample of the fault
injection points.

``record`` runs in a pull request's scope job and names the tree the run tests. The workflow
uploads it as an artifact named ``tested-tree-<tree>``. ``find`` runs on a push to main and
looks for that artifact. It answers yes only when the run that uploaded it is a pull request
run of this workflow from this repository, not a fork, and every one of its Python test jobs
passed. Anything else, an API error included, answers no, and main tests everything.

Keep this module stdlib-only and Python 3.9 compatible: the scope job runs it under the
runner's system interpreter.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

WORKFLOW_PATH = ".github/workflows/ci.yml"
# The jobs of the reusable workflow that ci.yml's python-tests job calls. When that job is
# skipped there is only a job called "Python tests", so a run that skipped them has none.
PYTHON_TEST_JOBS = "Python tests / "
_PAGE = 100

Get = Callable[[str], Any]


def artifact_name(tree: str) -> str:
    return f"tested-tree-{tree}"


def commit_tree(get: Get, repository: str, sha: str) -> str:
    return str(get(f"repos/{repository}/git/commits/{sha}")["tree"]["sha"])


def find_tested_run(get: Get, repository: str, sha: str) -> tuple[int | None, str]:
    """Return the run that tested this commit's tree, or None, and the reason."""

    tree = commit_tree(get, repository, sha)
    listed = get(
        f"repos/{repository}/actions/artifacts?name={artifact_name(tree)}&per_page={_PAGE}"
    )
    reasons = []
    # A pull request can be pushed without changing its files, so several runs can qualify.
    records = [item for item in listed["artifacts"] if item["expired"] is False]
    for run_id in sorted({int(item["workflow_run"]["id"]) for item in records}):
        reason = _why_not(get, repository, run_id)
        if reason is None:
            return run_id, f"run {run_id} passed every Python test job on tree {tree}"
        reasons.append(f"run {run_id} {reason}")
    return None, "; ".join(reasons) or f"no pull request run tested tree {tree}"


def _why_not(get: Get, repository: str, run_id: int) -> str | None:
    run = get(f"repos/{repository}/actions/runs/{run_id}")
    if run["path"].split("@", 1)[0] != WORKFLOW_PATH or run["event"] != "pull_request":
        return "is not a pull request run of this workflow"
    # A fork's run can upload an artifact of any name.
    if (run.get("head_repository") or {}).get("full_name") != repository:
        return "comes from another repository"
    if run["status"] != "completed" or run["conclusion"] != "success":
        return f"is {run['status']}, {run['conclusion']}"
    page = get(f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page={_PAGE}")
    if page["total_count"] != len(page["jobs"]):
        return f"has more than {_PAGE} jobs"
    tests = [job for job in page["jobs"] if job["name"].startswith(PYTHON_TEST_JOBS)]
    if not tests:
        return "ran no Python test jobs"
    if any(job["conclusion"] != "success" for job in tests):
        return "has a Python test job that did not pass"
    return None


def _api_get(path: str) -> Any:
    request = urllib.request.Request(
        f"{os.environ['GITHUB_API_URL']}/{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def _output(**values: str) -> None:
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
        handle.writelines(f"{name}={value}\n" for name, value in values.items())


def main(argv: Sequence[str] | None = None, *, get: Get = _api_get) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="name the tree a pull request run tests")
    record.add_argument("--file", type=Path, required=True, help="where to write the tree")
    commands.add_parser("find", help="look for a pull request run that tested this tree")
    args = parser.parse_args(argv)
    repository, sha = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"]
    if args.command == "record":
        tree = commit_tree(get, repository, sha)
        args.file.write_text(f"{tree}\n", encoding="utf-8")
        _output(artifact=artifact_name(tree))
        return 0
    try:
        run_id, reason = find_tested_run(get, repository, sha)
    except Exception as error:
        # Skipping needs proof, so a failure to look means main tests everything.
        run_id, reason = None, f"could not look: {type(error).__name__}: {error}"
    print(f"{'Skip' if run_id else 'Run'} the Python test jobs: {reason}")
    _output(same_tree="true" if run_id else "false")
    return 0


if __name__ == "__main__":
    sys.exit(main())
