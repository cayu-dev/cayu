"""``copy_back_pattern`` of ``SyncBinding``."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cayu.environments.bindings import (
    SyncBinding,
    SyncBindingSourceConflictError,
    WorkspaceSnapshot,
)
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

Work = Callable[[Path], None]


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    source, target = tmp_path / "source", tmp_path / "target"
    (source / "pkg").mkdir(parents=True)
    target.mkdir()
    for name in ("edited", "removed", "untouched", "pkg/a", "pkg/b"):
        (source / f"{name}.txt").write_text("given\n")
    return source, target


def _target(root: Path) -> RunnerWorkspace:
    return RunnerWorkspace(LocalRunner(root), cwd=None, workspace_id="target")


def _binding(target, **options: Any) -> SyncBinding:
    options.setdefault("source_conflict_policy", "overwrite")
    options.setdefault("preserve_git_modes", True)
    return SyncBinding(target_workspace=target, max_file_bytes=1024 * 1024, **options)


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _hand_back(
    tmp_path: Path,
    work: Work,
    meanwhile: Work = lambda source: None,
    *,
    workspace: type[LocalWorkspace] = LocalWorkspace,
    **options: Any,
) -> WorkspaceSnapshot:
    """One bind and copy-back: ``work`` on the target, ``meanwhile`` on the source."""

    source_root, target_root = tmp_path / "source", tmp_path / "target"

    async def run():
        binding = _binding(_target(target_root), **options)
        bound = await binding.bind(
            workspace(source_root, workspace_id="source"), None, session_id="session"
        )
        work(target_root)
        meanwhile(source_root)
        try:
            return await binding.finalize(bound, outcome="completed")
        except BaseException:
            binding.abandon(bound)
            raise

    snapshot = asyncio.run(run())
    assert snapshot is not None
    return snapshot


def _directory_to_file(root: Path) -> None:
    shutil.rmtree(root / "pkg")
    (root / "pkg").write_text("run\n")


def _nothing(root: Path) -> None:
    del root


@pytest.mark.parametrize("policy", ["overwrite", "writes_win", "require_revision"])
def test_only_the_copy_back_pattern_comes_back(tmp_path: Path, policy: str) -> None:
    source, _ = _tree(tmp_path)

    def work(root: Path) -> None:
        (root / "edited.txt").write_text("run\n")
        (root / "removed.txt").unlink()
        (root / "pkg/a.txt").write_text("run\n")
        (root / "pkg/b.txt").unlink()
        (root / "pkg/new.log").write_text("run\n")

    snapshot = _hand_back(
        tmp_path,
        work,
        source_conflict_policy=policy,
        pattern="**/*.txt",
        copy_back_pattern="pkg/**",
    )

    assert _files(source) == {
        "edited.txt": "given\n",
        "removed.txt": "given\n",
        "untouched.txt": "given\n",
        "pkg/a.txt": "run\n",
        "pkg/new.log": "run\n",
    }
    assert snapshot.metadata["deleted_files"] == 1
    # Of the files the run was given, the two outside the pattern it changed.
    assert snapshot.metadata["changed_outside_files"] == 2


@pytest.mark.parametrize("policy", ["overwrite", "writes_win", "require_revision"])
def test_a_file_that_never_went_in_meets_the_sources_own(tmp_path: Path, policy: str) -> None:
    source, _ = _tree(tmp_path)
    (source / "report.log").write_text("theirs\n")

    def hand_back() -> WorkspaceSnapshot:
        return _hand_back(
            tmp_path,
            lambda root: (root / "report.log").write_text("run\n") and None,
            source_conflict_policy=policy,
            pattern="**/*.txt",
            copy_back_pattern="*.log",
        )

    if policy == "require_revision":
        with pytest.raises(SyncBindingSourceConflictError, match=r"report\.log"):
            hand_back()
        assert (source / "report.log").read_text() == "theirs\n"
    else:
        hand_back()
        assert (source / "report.log").read_text() == "run\n"


def test_a_file_that_never_went_in_is_never_deleted(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    (source / "report.log").write_text("theirs\n")

    snapshot = _hand_back(tmp_path, _nothing, pattern="**/*.txt", copy_back_pattern="**/*")

    assert (source / "report.log").read_text() == "theirs\n"
    assert snapshot.metadata["deleted_files"] == 0


def test_what_an_uncleaned_target_already_held_doesnt_come_back(tmp_path: Path) -> None:
    source, target = _tree(tmp_path)
    (target / "old.log").write_text("old\n")

    _hand_back(
        tmp_path,
        lambda root: (root / "new.log").write_text("run\n") and None,
        clean_target="never",
        pattern="**/*.txt",
        copy_back_pattern="**/*",
    )

    assert not (source / "old.log").exists()
    assert (source / "new.log").read_text() == "run\n"


@pytest.mark.parametrize("policy", ["overwrite", "writes_win", "require_revision"])
def test_a_swap_with_a_file_the_pattern_leaves_out_changes_nothing(
    tmp_path: Path, policy: str
) -> None:
    source, _ = _tree(tmp_path)
    before = _files(source)

    def work(root: Path) -> None:
        (root / "edited.txt").write_text("run\n")
        _directory_to_file(root)

    with pytest.raises(RuntimeError, match=r"pkg/a\.txt.*copy_back_pattern"):
        _hand_back(tmp_path, work, source_conflict_policy=policy, copy_back_pattern="*")

    assert _files(source) == before


@pytest.mark.parametrize(
    ("pattern", "error", "message"),
    [
        ("../other/**", ValueError, "inside the workspace"),
        ("", ValueError, "pattern"),
        ("[z-a]", re.error, "bad character range"),
    ],
)
def test_a_pattern_that_cant_work_is_refused(
    tmp_path: Path, pattern: str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _binding(_target(tmp_path), copy_back_pattern=pattern)


def _recovered(
    tmp_path: Path, work: Work, meanwhile: Work, **options: Any
) -> WorkspaceSnapshot | None:
    """One copy-back that another process finishes, from the saved state."""

    source, target = tmp_path / "source", tmp_path / "target"

    async def run():
        workspace = LocalWorkspace(source, workspace_id="source")
        original = _binding(_target(target), **options)
        bound = await original.bind(workspace, None, session_id="original")
        work(target)
        state = json.loads(json.dumps(original._completion_finalization_recovery_state(bound)))
        original.abandon(bound)
        meanwhile(source)
        recovery: dict[str, Any] = {
            "session_id": "recovered",
            "agent_name": None,
            "environment_name": None,
            "recovery_state": state,
        }
        with pytest.raises(RuntimeError, match="policy changed"):
            await _binding(
                _target(target), **{**options, "copy_back_pattern": "other/**"}
            )._recover_completion_finalization(workspace, None, **recovery)
        binding = _binding(_target(target), **options)
        recovered = await binding._recover_completion_finalization(workspace, None, **recovery)
        try:
            return await binding.finalize(recovered, outcome="completed")
        except BaseException:
            binding.abandon(recovered)
            raise

    return asyncio.run(run())


@pytest.mark.parametrize("change", ["written", "deleted"])
def test_a_recovered_copy_back_still_checks_what_the_pattern_leaves_out(
    tmp_path: Path, change: str
) -> None:
    source, _ = _tree(tmp_path)

    def meanwhile(root: Path) -> None:
        if change == "written":
            (root / "untouched.txt").write_text("theirs\n")
        else:
            (root / "untouched.txt").unlink()

    with pytest.raises(SyncBindingSourceConflictError, match="before any"):
        _recovered(
            tmp_path,
            lambda root: (root / "pkg/a.txt").write_text("run\n") and None,
            meanwhile,
            source_conflict_policy="require_revision",
            copy_back_pattern="pkg/**",
        )

    assert (source / "pkg/a.txt").read_text() == "given\n"


@pytest.mark.parametrize("policy", ["overwrite", "writes_win", "require_revision"])
def test_a_recovered_copy_back_brings_back_the_pattern(tmp_path: Path, policy: str) -> None:
    source, _ = _tree(tmp_path)

    def work(root: Path) -> None:
        (root / "edited.txt").write_text("run\n")
        (root / "pkg/a.txt").write_text("run\n")
        (root / "pkg/b.txt").unlink()

    _recovered(tmp_path, work, _nothing, source_conflict_policy=policy, copy_back_pattern="pkg/**")

    assert (source / "edited.txt").read_text() == "given\n"
    assert (source / "pkg/a.txt").read_text() == "run\n"
    assert not (source / "pkg/b.txt").exists()


def _passes(
    tmp_path: Path,
    *steps: tuple[Work, Work],
    workspace: type[LocalWorkspace] = LocalWorkspace,
    **options: Any,
) -> list[WorkspaceSnapshot | Exception]:
    """Copy-back after every step of one binding, as a shared allocation does."""

    async def run():
        binding = _binding(_target(tmp_path / "target"), **options)
        bound = await binding.bind(
            workspace(tmp_path / "source", workspace_id="source"), None, session_id="session"
        )
        results: list[Any] = []
        try:
            for work, meanwhile in steps:
                work(tmp_path / "target")
                meanwhile(tmp_path / "source")
                try:
                    results.append(await binding._copy_back_while_bound(bound))
                except (OSError, RuntimeError) as error:
                    results.append(error)
        finally:
            binding.abandon(bound)
        return results

    return asyncio.run(run())


@pytest.mark.parametrize("options", [{}, {"pattern": "**/*.txt", "copy_back_pattern": "*.log"}])
def test_a_file_a_failed_pass_never_published_isnt_the_runs_to_delete(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    source, _ = _tree(tmp_path)

    failed, retried = _passes(
        tmp_path,
        (lambda root: (root / "report.log").write_text("x" * 2000) and None, _nothing),
        (
            lambda root: (root / "report.log").unlink(),
            lambda root: (root / "report.log").write_text("theirs\n") and None,
        ),
        max_total_bytes=1000,
        **options,
    )

    assert isinstance(failed, RuntimeError)
    assert "SyncBinding had" not in " ".join(getattr(failed, "__notes__", ()))
    assert isinstance(retried, WorkspaceSnapshot)
    assert retried.metadata["deleted_files"] == 0
    assert (source / "report.log").read_text() == "theirs\n"


def test_a_result_over_the_limits_deletes_nothing_to_make_room(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    before = _files(source)

    def work(root: Path) -> None:
        shutil.rmtree(root / "pkg")
        (root / "pkg").write_text("x" * 2000)

    with pytest.raises(RuntimeError):
        _hand_back(tmp_path, work, max_total_bytes=1000)

    assert _files(source) == before


def test_class_in_copy_back_pattern_excludes_nested_files(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    def work(root: Path) -> None:
        (root / "pkg-a.txt").write_text("new\n")
        (root / "pkg/a.txt").write_text("edited\n")
        (root / "pkg/b.txt").unlink()

    _hand_back(tmp_path, work, copy_back_pattern="pkg[!_]*.txt")
    assert (source / "pkg-a.txt").read_text() == "new\n"
    assert (source / "pkg/a.txt").read_text() == "given\n"
    assert (source / "pkg/b.txt").read_text() == "given\n"
