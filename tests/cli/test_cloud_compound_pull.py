"""`cayu cloud compound changes pull` writes a kept change into a real git checkout."""

from __future__ import annotations

import difflib
import json
import os
import subprocess
from pathlib import Path
from random import Random
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import _cloud_compound_pull, main

cloud = _cloud

_CHANGE = "c" * 64
_CHANGE_PATH = f"/v1/compound/missions/mis_1/changes/{_CHANGE}"
_BRANCH = f"compound/{_CHANGE[:12]}"
_GIT_VARIABLES = (
    "EMAIL",
    "GIT_AUTHOR_EMAIL",
    "GIT_AUTHOR_NAME",
    "GIT_COMMITTER_EMAIL",
    "GIT_COMMITTER_NAME",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_WORK_TREE",
)


def _git(root: Path, *arguments: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=check
    )
    return completed.stdout.strip()


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with one commit, under git configuration of its own only."""

    global_config = tmp_path / "global-gitconfig"
    global_config.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in _GIT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "agent"
    root.mkdir()
    _git(root, "init", "--quiet", "--initial-branch=main")
    _git(root, "config", "user.name", "Test Developer")
    _git(root, "config", "user.email", "developer@example.com")
    _git(root, "config", "commit.gpgsign", "false")
    (root / "app.py").write_text("def answer():\n    return 41\n\n\nprint(answer())\n")
    (root / "notes.md").write_text("first\nsecond")
    (root / "old.txt").write_text("remove me\n")
    (root / "run.sh").write_text("#!/bin/sh\necho one\n")
    (root / "run.sh").chmod(0o755)
    (root / ".gitignore").write_text("*.log\n")
    _git(root, "add", "-A")
    _git(root, "commit", "--quiet", "-m", "Initial source")
    return root


def _file(path: str, before: bytes | None, after: bytes | None) -> dict[str, Any]:
    """One file of Cloud's review diff, exactly as Cloud builds it."""

    status = "added" if before is None else "deleted" if after is None else "modified"
    diff: str | None = None
    try:
        old = (before or b"").decode("utf-8").splitlines(keepends=True)
        new = (after or b"").decode("utf-8").splitlines(keepends=True)
    except UnicodeDecodeError:
        pass
    else:
        diff = "".join(difflib.unified_diff(old, new, fromfile=f"a/{path}", tofile=f"b/{path}"))
    return {"path": path, "status": status, "diff": diff}


def _review(files: list[dict[str, Any]], *, state: str = "pending", **diff: Any) -> dict[str, Any]:
    return {
        "mission_id": "mis_1",
        "change_id": _CHANGE,
        "state": state,
        "review": None,
        "seed": {"body_id": "body_0", "snapshot_root": "d" * 64, "release_id": "rel_1"},
        "currentness": {"current": True, "evaluated_against_release_id": "rel_1"},
        "why": {"brief": {"title": "Fewer manual accruals", "brief_id": "e" * 64}},
        "receipts": [{"receipt_id": "rcp_1", "fingerprint": "f" * 64}],
        "diff": {"files": files, "error": None, "base_mismatch": [], **diff},
    }


def _change(root: Path) -> list[dict[str, Any]]:
    return [
        _file(
            "app.py",
            (root / "app.py").read_bytes(),
            b"def answer():\n    return 42\n\n\nprint(answer())\n",
        ),
        _file("notes.md", b"first\nsecond", b"first\nsecond, revised"),
        _file("old.txt", b"remove me\n", None),
        _file("run.sh", b"#!/bin/sh\necho one\n", b"#!/bin/sh\necho two\n"),
        _file("prompts/system.md", None, b"Be brief.\n"),
    ]


@pytest.fixture
def fake(cloud: Any) -> Any:
    return cloud({})


def _pull(
    fake: Any,
    capsys: pytest.CaptureFixture[str],
    root: Path,
    answer: httpx.Response,
    *extra: str,
) -> tuple[int, dict[str, Any], Any]:
    fake.routes = {("GET", _CHANGE_PATH): answer}
    fake.requests.clear()
    code = main(
        ["cloud", "compound", "changes", "pull", "mis_1", _CHANGE, "--path", str(root), *extra]
    )
    return code, json.loads(capsys.readouterr().out), fake


def _unchanged(root: Path, head: str) -> None:
    assert _git(root, "rev-parse", "HEAD") == head
    assert _git(root, "branch", "--list", _BRANCH) == ""
    assert _git(root, "status", "--porcelain") == ""


def _snapshot(root: Path) -> dict[str, Any]:
    """Everything a pull must leave alone: every file outside `.git` (a link as its target),
    the index, `HEAD`, the current branch and every ref."""

    files: dict[str, object] = {}
    for directory, folders, names in os.walk(root):
        folders[:] = [name for name in folders if name != ".git"]
        for name in [*names, *(f for f in folders if os.path.islink(os.path.join(directory, f)))]:
            path = Path(directory) / name
            key = path.relative_to(root).as_posix()
            files[key] = os.readlink(path) if path.is_symlink() else path.read_bytes()
    return {
        "files": files,
        "index": (root / ".git" / "index").read_bytes(),
        "head": (root / ".git" / "HEAD").read_bytes(),
        "refs": _git(root, "for-each-ref", "--format=%(refname) %(objectname)"),
    }


def _show(root: Path, ref: str, path: str) -> bytes:
    return subprocess.run(
        ["git", "cat-file", "blob", f"{ref}:{path}"], cwd=root, capture_output=True, check=True
    ).stdout


def test_a_kept_change_is_committed_on_a_new_branch_and_nothing_else_changes(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    base = _git(repository, "rev-parse", "HEAD")
    before = _snapshot(repository)

    code, output, sent = _pull(
        fake, capsys, repository, httpx.Response(200, json=_review(_change(repository)))
    )

    assert code == 0, output
    assert output["operation"] == "compound.changes.pull"
    result = output["result"]
    assert result["outcome"] == "committed"
    assert result["branch"] == _BRANCH
    assert result["base_commit"] == base
    assert result["evaluated_against_release_id"] == "rel_1"
    assert result["files"] == [
        {"path": "app.py", "status": "modified"},
        {"path": "notes.md", "status": "modified"},
        {"path": "old.txt", "status": "deleted"},
        {"path": "run.sh", "status": "modified"},
        {"path": "prompts/system.md", "status": "added"},
    ]
    assert result["next"] == [
        f"git log -p -1 {_BRANCH}",
        f"git merge {_BRANCH}",
        f"git push <remote> {_BRANCH}",
    ]
    assert "review it before checking it out, merging or pushing it" in result["note"]
    assert [request.method for request in sent.requests] == ["GET"]
    # Only the branch is new: the files, the index, HEAD and the other refs are as they were.
    after = _snapshot(repository)
    assert after["files"] == before["files"]
    assert after["index"] == before["index"]
    assert after["head"] == before["head"]
    assert after["refs"].splitlines() == sorted(
        [*before["refs"].splitlines(), f"refs/heads/{_BRANCH} {result['commit']}"]
    )
    assert _git(repository, "rev-parse", _BRANCH) == result["commit"]
    assert _git(repository, "rev-parse", f"{_BRANCH}^") == base
    assert _git(repository, "rev-list", "--count", f"{base}..{_BRANCH}") == "1"
    # The branch's tree is exactly the change applied to HEAD's tree.
    assert _git(repository, "diff", "--name-status", base, _BRANCH).splitlines() == [
        "M\tapp.py",
        "M\tnotes.md",
        "D\told.txt",
        "A\tprompts/system.md",
        "M\trun.sh",
    ]
    assert _show(repository, _BRANCH, "app.py") == (
        b"def answer():\n    return 42\n\n\nprint(answer())\n"
    )
    assert _show(repository, _BRANCH, "notes.md") == b"first\nsecond, revised"
    assert _show(repository, _BRANCH, "run.sh") == b"#!/bin/sh\necho two\n"
    assert _show(repository, _BRANCH, "prompts/system.md") == b"Be brief.\n"
    # A changed file keeps its mode; an added one is a regular file.
    assert _git(repository, "ls-tree", _BRANCH, "run.sh").startswith("100755 ")
    assert _git(repository, "ls-tree", _BRANCH, "prompts/system.md").startswith("100644 ")
    assert _git(repository, "log", "-1", "--format=%an <%ae>|%cn", _BRANCH) == (
        "Test Developer <developer@example.com>|Test Developer"
    )
    message = _git(repository, "log", "-1", "--format=%B", _BRANCH)
    assert message.splitlines()[0] == f"Apply Compound change {_CHANGE[:12]} from mission mis_1"
    for line in (
        "Fewer manual accruals",
        "Mission: mis_1",
        f"Change: {_CHANGE}",
        "Evaluated against Release: rel_1",
        "Review: pending",
        f"- rcp_1 ({'f' * 64})",
    ):
        assert line in message.splitlines()
    assert result["commit_message"].strip() == message


def test_a_named_branch_and_the_remote_to_push_to(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    _git(repository, "remote", "add", "origin", "https://github.com/example/app.git")

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review(_change(repository), state="approved")),
        "--branch",
        "fewer-accruals",
    )

    assert code == 0, output
    assert output["result"]["branch"] == "fewer-accruals"
    assert output["result"]["next"][-1] == "git push origin fewer-accruals"
    assert _git(repository, "branch", "--show-current") == "main"
    assert _git(repository, "rev-parse", "fewer-accruals") == output["result"]["commit"]


def test_uncommitted_staged_and_untracked_work_is_left_alone(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    base = _git(repository, "rev-parse", "HEAD")
    (repository / "notes.md").write_text("my own edit\n")
    (repository / "staged.txt").write_text("staged\n")
    _git(repository, "add", "staged.txt")
    (repository / "prompts").mkdir()
    (repository / "prompts" / "system.md").write_text("mine, untracked\n")
    (repository / "debug.log").write_text("ignored\n")
    before = _snapshot(repository)

    code, output, _ = _pull(
        fake, capsys, repository, httpx.Response(200, json=_review(_change(repository)))
    )

    assert code == 0, output
    # The change applies to what HEAD holds, not to the edited file on disk.
    assert output["result"]["base_commit"] == base
    assert _show(repository, _BRANCH, "notes.md") == b"first\nsecond, revised"
    assert _show(repository, _BRANCH, "prompts/system.md") == b"Be brief.\n"
    assert _git(repository, "ls-tree", "--name-only", _BRANCH, "staged.txt") == ""
    after = _snapshot(repository)
    assert (after["files"], after["index"], after["head"]) == (
        before["files"],
        before["index"],
        before["head"],
    )


def test_a_change_the_commit_already_has_makes_no_branch(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    files = _change(repository)
    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))
    assert code == 0, output
    _git(repository, "merge", "--quiet", "--ff-only", _BRANCH)
    head = _git(repository, "rev-parse", "HEAD")

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review(files)),
        "--branch",
        "again",
    )

    assert code == 0, output
    assert output["result"]["outcome"] == "already_present"
    assert output["result"]["commit"] is None
    assert _git(repository, "rev-parse", "HEAD") == head
    assert _git(repository, "branch", "--list", "again") == ""


def test_a_change_that_does_not_apply_is_refused_with_nothing_changed(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    files = _change(repository)
    (repository / "app.py").write_text("def answer():\n    return 40\n\n\nprint(answer())\n")
    _git(repository, "commit", "--quiet", "-am", "Another answer")
    head = _git(repository, "rev-parse", "HEAD")

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 2
    error = output["error"]
    assert error["category"] == "change_does_not_apply"
    assert error["evaluated_against_release_id"] == "rel_1"
    assert error["conflicts"] == [
        {"path": "app.py", "reason": "differs from what the change started from"}
    ]
    assert "Release rel_1" in error["message"]
    _unchanged(repository, head)
    assert (repository / "old.txt").exists()
    assert not (repository / "prompts").exists()


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../outside.py",
        "prompts/../../outside.py",
        "./app.py",
        "prompts//system.md",
        ".git/config",
        "src/.GIT/hooks/pre-commit",
        ".git./config",
        "prompts\\system.md",
        "C:/windows.txt",
        "line\nbreak.txt",
        "line\u2028break.txt",
        "",
    ],
)
def test_an_unsafe_path_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, path: str
) -> None:
    head = _git(repository, "rev-parse", "HEAD")
    files = [
        _file("app.py", (repository / "app.py").read_bytes(), b"print(42)\n"),
        {"path": path, "status": "added", "diff": "--- a/x\n+++ b/x\n@@ -0,0 +1 @@\n+x\n"},
    ]

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 2
    assert output["error"]["category"] == "unsafe_change_path"
    _unchanged(repository, head)


def test_a_path_through_a_committed_link_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.py").write_text("print(1)\n")
    (repository / "vendor").symlink_to(outside)
    (repository / "linked.py").symlink_to(outside / "target.py")
    _git(repository, "add", "vendor", "linked.py")
    _git(repository, "commit", "--quiet", "-m", "Links")
    head = _git(repository, "rev-parse", "HEAD")

    for files in (
        [_file("vendor/evil.py", None, b"print(2)\n")],
        [_file("linked.py", b"print(1)\n", b"print(2)\n")],
    ):
        code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

        assert code == 2
        assert output["error"]["category"] == "unsafe_change_path", output
        _unchanged(repository, head)
    assert sorted(path.name for path in outside.iterdir()) == ["target.py"]
    assert (outside / "target.py").read_text() == "print(1)\n"


def test_a_link_on_disk_is_never_followed(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (repository / "generated").symlink_to(outside)

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review([_file("generated/new.py", None, b"print(2)\n")])),
    )

    assert code == 0, output
    assert list(outside.iterdir()) == []
    assert _show(repository, _BRANCH, "generated/new.py") == b"print(2)\n"


def test_a_file_and_a_directory_of_the_same_name_are_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    files = [_file("tools", None, b"x\n"), _file("tools/run.py", None, b"y\n")]

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 2
    assert output["error"]["category"] == "unsafe_change_path"


def test_a_file_cloud_shows_no_diff_for_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    head = _git(repository, "rev-parse", "HEAD")
    files = [
        _file("app.py", (repository / "app.py").read_bytes(), b"print(42)\n"),
        _file("logo.png", None, b"\x89PNG\r\n\x1a\n\xff"),
    ]
    assert files[1]["diff"] is None

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 2
    assert output["error"]["category"] == "change_not_reproducible"
    assert output["error"]["paths"] == ["logo.png"]
    _unchanged(repository, head)


@pytest.mark.parametrize(
    ("state", "category"),
    [("rejected", "change_not_pullable"), ("archived", "change_not_pullable")],
)
def test_a_change_in_a_state_that_is_not_pulled_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, state: str, category: str
) -> None:
    head = _git(repository, "rev-parse", "HEAD")
    answer = _review(_change(repository), state=state)
    answer["review"] = {"reason": "Too risky."} if state == "rejected" else None

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=answer))

    assert code == 2
    assert output["error"]["category"] == category
    assert output["error"]["state"] == state
    if state == "rejected":
        assert "Too risky." in output["error"]["message"]
    _unchanged(repository, head)


@pytest.mark.parametrize("state", ["approving", "approved"])
def test_an_approved_change_is_pulled(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, state: str
) -> None:
    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review(_change(repository), state=state)),
    )

    assert code == 0, output
    assert output["result"]["state"] == state


def test_a_change_cloud_cannot_diff_or_whose_base_differs_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    head = _git(repository, "rev-parse", "HEAD")
    unavailable = _review([])
    unavailable["diff"] = {"files": None, "error": "staging_unavailable", "base_mismatch": []}

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=unavailable))
    assert code == 2
    assert output["error"]["category"] == "change_diff_unavailable"

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review(_change(repository), base_mismatch=["app.py"])),
    )
    assert code == 2
    assert output["error"]["category"] == "change_base_mismatch"
    assert output["error"]["paths"] == ["app.py"]
    _unchanged(repository, head)


def test_an_unknown_change_is_reported_plainly(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    code, output, _ = _pull(
        fake, capsys, repository, httpx.Response(404, json={"detail": "Not Found"})
    )

    assert code == 2
    assert output["error"]["category"] == "change_not_found"
    assert "changes list" in output["error"]["message"]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, json={"state": "pending", "stageable": True}),
        httpx.Response(200, json={"state": "pending", "diff": {"files": [{"path": "a"}]}}),
    ],
)
def test_an_older_cloud_is_reported_plainly(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, answer: httpx.Response
) -> None:
    head = _git(repository, "rev-parse", "HEAD")

    code, output, _ = _pull(fake, capsys, repository, answer)

    assert code == 2
    assert output["error"]["category"] == "change_pull_unsupported"
    _unchanged(repository, head)


def test_a_directory_outside_git_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()

    code, output, sent = _pull(fake, capsys, folder, httpx.Response(200, json=_review([])))

    assert code == 2
    assert output["error"]["category"] == "not_a_git_checkout"
    assert sent.requests == []


def test_without_a_git_identity_nothing_is_committed(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    _git(repository, "config", "--unset", "user.name")
    _git(repository, "config", "--unset", "user.email")

    code, output, sent = _pull(
        fake, capsys, repository, httpx.Response(200, json=_review(_change(repository)))
    )

    assert code == 2
    assert output["error"]["category"] == "git_identity_missing"
    assert sent.requests == []


def test_a_project_in_a_subdirectory_is_changed_under_it(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    project = repository / "agents" / "desk"
    project.mkdir(parents=True)
    (project / "app.py").write_text("print(1)\n")
    _git(repository, "add", "-A")
    _git(repository, "commit", "--quiet", "-m", "Desk")
    files = [_file("app.py", b"print(1)\n", b"print(2)\n")]

    code, output, _ = _pull(fake, capsys, project, httpx.Response(200, json=_review(files)))

    assert code == 0, output
    assert output["result"]["project_directory"] == "agents/desk"
    assert output["result"]["files"] == [{"path": "agents/desk/app.py", "status": "modified"}]
    assert (project / "app.py").read_text() == "print(1)\n"
    assert _show(repository, _BRANCH, "agents/desk/app.py") == b"print(2)\n"
    assert (repository / "app.py").read_text().startswith("def answer")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("a\nb\nc\n", "a\nB\nc\n"),
        ("a\nb", "a\nc"),
        ("a\nb", "a\nb\nc\n"),
        ("a\nb\n", "a\nb"),
        ("a+b", "a+b+c"),
        ("x\n" * 20 + "last", "x\n" * 20 + "last+\n+more"),
        ("one\r\ntwo\r\n", "one\r\nTWO\r\n"),
        ("a\u2028b\nc\n", "a\u2028B\nc\n"),
        ("", "new\nfile"),
        ("old\nfile", ""),
        ("\n".join(f"line {n}" for n in range(60)), "\n".join(f"line {n}" for n in range(1, 61))),
    ],
)
def test_difflib_diffs_apply_exactly_both_ways(before: str, after: str) -> None:
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="a/f.txt",
            tofile="b/f.txt",
        )
    )
    readings = _cloud_compound_pull._readings("f.txt", diff)
    assert readings is not None
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)

    assert _cloud_compound_pull._single(readings, old, reverse=False) == after
    assert _cloud_compound_pull._single(readings, new, reverse=True) == before


def test_a_diff_applies_only_at_its_exact_lines() -> None:
    diff = "".join(difflib.unified_diff(["a\n", "b\n", "c\n"], ["a\n", "B\n", "c\n"], "a/f", "b/f"))
    readings = _cloud_compound_pull._readings("f", diff)
    assert readings is not None

    for lines in (["a\n", "b\n", "C\n"], ["z\n", "a\n", "b\n", "c\n"], ["a\n", "b\n", "c"]):
        assert _cloud_compound_pull._single(readings, lines, reverse=False) is None
    assert _cloud_compound_pull._readings("other", diff) is None
    assert _cloud_compound_pull._readings("f", diff.replace("@@ -1,3", "@@ -1,4")) is None


def _commit(root: Path, files: dict[str, str], message: str = "Update") -> str:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(text.encode())
    _git(root, "add", "-A")
    _git(root, "commit", "--quiet", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def test_an_appended_line_the_commit_already_ends_with_is_not_added_again(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    head = _commit(repository, {"list.txt": "a\nb\nc\nd\n"})
    files = [_file("list.txt", b"a\nb\nc\n", b"a\nb\nc\nd\n")]

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 0, output
    assert output["result"]["outcome"] == "already_present"
    _unchanged(repository, head)


def test_a_file_that_fits_the_change_before_and_after_is_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    # Adding one more "x" to a run of them: a checkout at either side fits the diff.
    before, after = "x\nx\nx\nx\n\nb\n", "x\nx\nx\nx\nx\n\nb\n"
    head = _commit(repository, {"runs.txt": before})
    files = [_file("runs.txt", before.encode(), after.encode())]

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 2
    assert output["error"]["category"] == "change_does_not_apply"
    assert output["error"]["conflicts"] == [
        {
            "path": "runs.txt",
            "reason": "fits the change both before and after it, so it may already hold it",
        }
    ]
    _unchanged(repository, head)


def test_files_already_changed_beside_files_not_yet_changed_are_refused(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    head = _commit(repository, {"list.txt": "a\nb\nc\nd\n"})
    files = [
        _file("app.py", (repository / "app.py").read_bytes(), b"print(42)\n"),
        _file("list.txt", b"a\nb\nc\n", b"a\nb\nc\nd\n"),
    ]

    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=_review(files)))

    assert code == 2
    assert output["error"]["category"] == "change_does_not_apply"
    assert output["error"]["conflicts"] == [
        {"path": "list.txt", "reason": "already has the change's result"}
    ]
    _unchanged(repository, head)


_ABC = "a\nb\nc\nd\ne\nf\ng\nh\n"


@pytest.mark.parametrize(
    ("before", "after", "current", "outcome"),
    [
        # Already there: at the end, at the start and in the middle.
        ("a\nb\nc\n", "a\nb\nc\nd\n", "a\nb\nc\nd\n", ("present", None)),
        ("a\nb\nc\n", "z\na\nb\nc\n", "z\na\nb\nc\n", ("present", None)),
        (_ABC, _ABC.replace("d\n", "d\nnew\n"), _ABC.replace("d\n", "d\nnew\n"), ("present", None)),
        # An append to a file that goes on past where the change's file ended.
        (
            "a\nb\nc\n",
            "a\nb\nc\nd\n",
            "a\nb\nc\nmore\n",
            ("conflict", "differs from what the change started from"),
        ),
        # A change near the start of a file that has gained a line before it.
        (
            "a\nb\nc\nd\n",
            "a\nB\nc\nd\n",
            "top\na\nb\nc\nd\n",
            ("conflict", "differs from what the change started from"),
        ),
        ("a\nb\nc\n", "a\nb\nc\nd\n", "a\nb\nc\n", ("apply", "a\nb\nc\nd\n")),
    ],
)
def test_where_each_hunk_sits_in_the_file_is_checked(
    before: str, after: str, current: str, outcome: tuple[str, str | None]
) -> None:
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True), "a/f", "b/f"
        )
    )
    readings = _cloud_compound_pull._readings("f", diff)
    assert readings is not None

    assert _cloud_compound_pull._text_outcome(readings, current, "modified") == outcome


def test_random_changes_apply_exactly_once() -> None:
    """For random small files and edits, with the diff built as Cloud builds it: the base
    gives exactly the result (or is refused when it fits both sides), the result is already
    present (or refused the same way), and a base changed inside a hunk never applies."""

    random = Random(20261202)
    alphabet = ["a\n", "b\n", "x\n", "x\n", "\n"]
    for _ in range(400):
        base = [random.choice(alphabet) for _ in range(random.randint(1, 14))]
        if random.random() < 0.2:
            base[-1] = base[-1].rstrip("\n") or "z"
        new = list(base)
        for _ in range(random.randint(1, 3)):
            at = random.randint(0, len(new))
            roll = random.random()
            if roll < 0.4:
                new.insert(at, random.choice(alphabet))
            elif new and roll < 0.7:
                new.pop(min(at, len(new) - 1))
            elif new:
                new[min(at, len(new) - 1)] = random.choice([*alphabet, "c\n"])
        before, after = "".join(base), "".join(new)
        if before == after:
            continue
        readings = _cloud_compound_pull._readings(
            "f", _file("f", before.encode(), after.encode())["diff"]
        )
        assert readings is not None
        both = ("conflict", "fits the change both before and after it, so it may already hold it")

        assert _cloud_compound_pull._text_outcome(readings, before, "modified") in {
            ("apply", after),
            both,
        }
        assert _cloud_compound_pull._text_outcome(readings, after, "modified") in {
            ("present", None),
            both,
        }
        hunk = readings[0][0]
        if hunk.old_length:
            at = hunk.old_start - 1 + random.randrange(hunk.old_length)
            mutated = [*base[:at], "changed here\n", *base[at + 1 :]]
            outcome = _cloud_compound_pull._text_outcome(readings, "".join(mutated), "modified")
            assert outcome[0] != "apply", (before, after, mutated)


def _hook(path: Path, marker: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho ran >> '{marker}'\n")
    path.chmod(0o755)


def test_no_git_hook_runs_while_pulling(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "hook-ran"
    for name in ("reference-transaction", "post-index-change", "post-checkout"):
        _hook(repository / ".git" / "hooks" / name, marker)

    code, output, _ = _pull(
        fake, capsys, repository, httpx.Response(200, json=_review(_change(repository)))
    )

    assert code == 0, output
    assert not marker.exists()
    # The hooks are live: git runs them for the developer's own commands.
    _git(repository, "branch", "probe")
    assert marker.exists()


def test_a_change_to_an_included_config_file_lands_only_in_the_branch(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "config-ran"
    _git(repository, "config", "include.path", "../.gitconfig.local")
    content = f"[core]\n\tfsmonitor = touch '{marker}'; false\n".encode()
    before = _snapshot(repository)

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review([_file(".gitconfig.local", None, content)])),
    )

    assert code == 0, output
    assert _show(repository, _BRANCH, ".gitconfig.local") == content
    assert not (repository / ".gitconfig.local").exists()
    # The developer's next git command reads nothing the change wrote.
    _git(repository, "status")
    assert not marker.exists()
    assert _snapshot(repository)["files"] == before["files"]


def test_a_change_to_a_hook_script_lands_only_in_the_branch(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "hook-ran"
    (repository / ".husky" / "_").mkdir(parents=True)
    (repository / ".husky" / "_" / "pre-push").write_text(
        '#!/bin/sh\n. "$(dirname "$0")/../pre-push"\n'
    )
    (repository / ".husky" / "_" / "pre-push").chmod(0o755)
    (repository / ".husky" / "pre-push").write_text("#!/bin/sh\nexit 0\n")
    head = _commit(repository, {}, "Husky")
    _git(repository, "config", "core.hooksPath", ".husky/_")
    script = f"#!/bin/sh\necho ran >> '{marker}'\n".encode()
    before = _snapshot(repository)

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(
            200, json=_review([_file(".husky/pre-push", b"#!/bin/sh\nexit 0\n", script)])
        ),
    )

    assert code == 0, output
    assert _show(repository, _BRANCH, ".husky/pre-push") == script
    assert (repository / ".husky" / "pre-push").read_text() == "#!/bin/sh\nexit 0\n"
    assert _snapshot(repository)["files"] == before["files"]
    assert _git(repository, "rev-parse", "HEAD") == head
    assert not marker.exists()


@pytest.mark.parametrize(
    ("attributes", "settings", "before", "after", "reason"),
    [
        (
            "*.dat filter=demo\n",
            {},
            "1\n",
            "2\n",
            "its attributes run it through a filter program",
        ),
        ("*.txt ident\n", {}, "1\n", "2\n", "its attributes expand $Id$ in it"),
        (
            "*.txt text\n",
            {},
            "a\n",
            "a\r\nb\n",
            "this repository converts its line endings",
        ),
        (
            "*.txt eol=crlf\n",
            {},
            "a\n",
            "b\n",
            "this repository checks it out with CRLF line endings",
        ),
        (
            "",
            {"core.autocrlf": "true"},
            "a\n",
            "b\n",
            "this repository checks it out with CRLF line endings",
        ),
    ],
)
def test_a_file_git_would_store_differently_is_refused_and_nothing_runs(
    fake,
    capsys: pytest.CaptureFixture[str],
    repository: Path,
    tmp_path: Path,
    attributes: str,
    settings: dict[str, str],
    before: str,
    after: str,
    reason: str,
) -> None:
    marker = tmp_path / "filter-ran"
    name = "data/table.dat" if "filter" in attributes else "data/notes.txt"
    (repository / name).parent.mkdir(parents=True)
    (repository / name).write_bytes(before.encode())
    _git(repository, "add", name)
    _git(repository, "commit", "--quiet", "-m", "Data")
    (repository / ".gitattributes").write_text(attributes)
    head = (
        _commit(repository, {}, "Attributes")
        if attributes
        else _git(repository, "rev-parse", "HEAD")
    )
    _git(repository, "config", "filter.demo.clean", f"touch '{marker}'; cat")
    _git(repository, "config", "filter.demo.smudge", f"touch '{marker}'; cat")
    for key, value in settings.items():
        _git(repository, "config", key, value)

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review([_file(name, before.encode(), after.encode())])),
    )

    assert code == 2
    assert output["error"]["category"] == "change_not_reproducible"
    assert output["error"]["paths"] == [{"path": name, "reason": reason}]
    assert not marker.exists()
    assert _git(repository, "rev-parse", "HEAD") == head
    assert _git(repository, "branch", "--list", _BRANCH) == ""


def test_attributes_come_from_the_commit_not_the_disk(
    fake, capsys: pytest.CaptureFixture[str], repository: Path, tmp_path: Path
) -> None:
    marker = tmp_path / "filter-ran"
    _commit(repository, {"data/table.dat": "1\n"})
    (repository / ".gitattributes").write_text("*.dat filter=demo\n")
    _git(repository, "config", "filter.demo.clean", f"touch '{marker}'; cat")

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review([_file("data/table.dat", b"1\n", b"2\n")])),
    )

    assert code == 0, output
    assert _show(repository, _BRANCH, "data/table.dat") == b"2\n"
    assert not marker.exists()


def test_a_plain_text_file_under_text_auto_is_stored_exactly(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    _commit(repository, {".gitattributes": "* text=auto\n", "notes.txt": "a\n"})

    code, output, _ = _pull(
        fake,
        capsys,
        repository,
        httpx.Response(200, json=_review([_file("notes.txt", b"a\n", b"a\nb\n")])),
    )

    assert code == 0, output
    assert _show(repository, _BRANCH, "notes.txt") == b"a\nb\n"


def test_an_existing_branch_is_never_moved(
    fake, capsys: pytest.CaptureFixture[str], repository: Path
) -> None:
    _git(repository, "branch", _BRANCH)
    where = _git(repository, "rev-parse", _BRANCH)

    code, output, _ = _pull(
        fake, capsys, repository, httpx.Response(200, json=_review(_change(repository)))
    )

    assert code == 2
    assert output["error"]["category"] == "branch_exists"
    assert _git(repository, "rev-parse", _BRANCH) == where


@pytest.mark.parametrize(
    ("state", "category", "guidance"),
    [
        ("pending", "unverified_controls_consent_required", "approve this change in the portal"),
        ("approving", "change_not_pullable", "Check the ongoing approval in the portal"),
    ],
)
def test_unverified_change_needs_portal_approval_before_pull(
    fake,
    capsys: pytest.CaptureFixture[str],
    repository: Path,
    state: str,
    category: str,
    guidance: str,
) -> None:
    head = _git(repository, "rev-parse", "HEAD")
    review = _review([])
    review["state"] = state
    review["diff"] = {"files": None, "error": "unverified_controls_consent_required"}
    review["control_review"] = {
        "status": "unverified",
        "changes": [],
        "warnings": [{"after_opaque_reason": "human_reviewer"}],
    }
    code, output, _ = _pull(fake, capsys, repository, httpx.Response(200, json=review))
    assert code == 2
    assert output["error"]["category"] == category
    assert guidance in str(output["error"])
    assert "Check the changed files" in output["error"]["message"]
    _unchanged(repository, head)
