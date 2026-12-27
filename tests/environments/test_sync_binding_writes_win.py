"""``source_conflict_policy="writes_win"`` of ``SyncBinding``.

With ``writes_win`` the run's writes replace what the source holds, and its deletions
give way to someone else's write.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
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
    options.setdefault("source_conflict_policy", "writes_win")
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
    workspace: Callable[..., Any] = LocalWorkspace,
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


def _kept(snapshot: WorkspaceSnapshot) -> tuple[int, list[str], bool]:
    metadata = snapshot.metadata
    return metadata["kept_files"], metadata["kept_paths"], metadata["kept_paths_cut"]


def _remove(root: Path) -> None:
    (root / "removed.txt").unlink()


def _rewrite_in_place(source: Path) -> None:
    """Other bytes, with the size and the times of the file it replaces."""

    path = source / "removed.txt"
    before = path.stat()
    path.write_text("other\n")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def _recreate(source: Path) -> None:
    (source / "removed.txt").unlink()
    (source / "removed.txt").write_text("given\n")


def _to_directory(source: Path) -> None:
    (source / "removed.txt").unlink()
    (source / "removed.txt").mkdir()
    (source / "removed.txt" / "theirs.txt").write_text("theirs\n")


def test_nothing_changed_in_the_source_publishes_the_runs_changes(tmp_path: Path) -> None:
    source, target = _tree(tmp_path)

    def work(root: Path) -> None:
        _remove(root)
        (root / "edited.txt").write_text("run\n")
        (root / "new.txt").write_text("run\n")

    snapshot = _hand_back(tmp_path, work)

    assert _kept(snapshot) == (0, [], False)
    assert snapshot.metadata["source_conflict_policy"] == "writes_win"
    assert snapshot.metadata["deleted_files"] == 1
    assert snapshot.metadata["copied_files"] == 2
    assert _files(source) == _files(target)


@pytest.mark.parametrize(
    "meanwhile",
    [
        lambda source: (source / "edited.txt").write_text("theirs\n"),
        lambda source: (source / "edited.txt").unlink(),
        lambda source: (source / "edited.txt").chmod(0o755),
    ],
    ids=["changed", "deleted", "mode"],
)
def test_the_runs_write_replaces_what_the_source_holds(tmp_path: Path, meanwhile: Work) -> None:
    source, _ = _tree(tmp_path)

    snapshot = _hand_back(
        tmp_path, lambda root: (root / "edited.txt").write_text("run\n"), meanwhile
    )

    assert (source / "edited.txt").read_text() == "run\n"
    assert not os.access(source / "edited.txt", os.X_OK)
    assert _kept(snapshot) == (0, [], False)


def test_a_file_the_run_created_replaces_one_created_in_the_source(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    _hand_back(
        tmp_path,
        lambda root: (root / "new.txt").write_text("run\n"),
        lambda root: (root / "new.txt").write_text("theirs\n"),
    )

    assert (source / "new.txt").read_text() == "run\n"


def test_a_file_the_run_left_alone_keeps_the_sources_change(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    def meanwhile(root: Path) -> None:
        (root / "untouched.txt").write_text("theirs\n")
        (root / "pkg/a.txt").unlink()

    snapshot = _hand_back(tmp_path, _remove, meanwhile)

    assert (source / "untouched.txt").read_text() == "theirs\n"
    assert not (source / "pkg/a.txt").exists()
    assert _kept(snapshot) == (0, [], False)


@pytest.mark.parametrize(
    ("meanwhile", "left"),
    [
        (
            lambda source: (source / "removed.txt").write_text("theirs, longer\n"),
            "theirs, longer\n",
        ),
        (lambda source: (source / "removed.txt").write_text(""), ""),
        (_rewrite_in_place, "other\n"),
        (lambda source: (source / "removed.txt").chmod(0o755), "given\n"),
    ],
    ids=["longer", "emptied", "same-size-and-time", "mode"],
)
def test_a_deletion_gives_way_to_someone_elses_write(
    tmp_path: Path, caplog, meanwhile: Work, left: str
) -> None:
    source, _ = _tree(tmp_path)

    snapshot = _hand_back(tmp_path, _remove, meanwhile)

    assert (source / "removed.txt").read_text() == left
    assert _kept(snapshot) == (1, ["removed.txt"], False)
    assert snapshot.metadata["deleted_files"] == 0
    # The count is logged as well, for a session whose events leave the snapshot out.
    assert "kept 1 changed source files" in caplog.text


def _link(source: Path) -> None:
    (source / "removed.txt").unlink()
    (source / "removed.txt").symlink_to("untouched.txt")


def _dangling_link(source: Path) -> None:
    (source / "removed.txt").unlink()
    (source / "removed.txt").symlink_to("nowhere.txt")


def _linked_directory(source: Path) -> None:
    (source / "pkg").rename(source / "moved")
    (source / "pkg").symlink_to("moved")


@pytest.mark.parametrize("runner_source", [False, True])
@pytest.mark.parametrize(
    ("meanwhile", "deleted", "link"),
    [
        (_link, "removed.txt", "removed.txt"),
        (_dangling_link, "removed.txt", "removed.txt"),
        (_linked_directory, "pkg/a.txt", "pkg"),
    ],
)
def test_a_link_someone_put_in_a_deleted_files_place_is_kept(
    tmp_path: Path, runner_source: bool, meanwhile: Work, deleted: str, link: str
) -> None:
    source, target = _tree(tmp_path)

    async def run():
        workspace = (
            RunnerWorkspace(LocalRunner(source), cwd=None, workspace_id="source")
            if runner_source
            else LocalWorkspace(source, workspace_id="source")
        )
        # A runner's workspace can't delete by Git mode.
        binding = _binding(_target(target), preserve_git_modes=not runner_source)
        bound = await binding.bind(workspace, None, session_id="session")
        (target / deleted).unlink()
        (target / "new.txt").write_text("run\n")
        meanwhile(source)
        try:
            return await binding.finalize(bound, outcome="completed")
        except BaseException:
            binding.abandon(bound)
            raise

    snapshot = asyncio.run(run())

    assert snapshot is not None
    assert _kept(snapshot) == (1, [deleted], False)
    assert (source / link).is_symlink()
    assert (source / "untouched.txt").read_text() == "given\n"
    assert (source / "new.txt").read_text() == "run\n"
    if link == "pkg":
        assert (source / "moved/a.txt").read_text() == "given\n"


def test_a_link_where_the_run_needs_the_place_is_a_conflict(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    with pytest.raises(SyncBindingSourceConflictError, match=r"removed\.txt"):
        _hand_back(tmp_path, _file_to_directory, _link)

    assert (source / "removed.txt").is_symlink()


def _sandbox(root: Path, workspace_id: str) -> RunnerWorkspace:
    return RunnerWorkspace(LocalRunner(root), cwd=None, workspace_id=workspace_id)


@pytest.mark.parametrize("linked", ["pkg/b.txt", "untouched.txt"], ids=["deleted", "written"])
def test_a_hard_linked_file_in_a_sandbox_is_a_conflict_before_anything_changes(
    tmp_path: Path, linked: str
) -> None:
    source, _ = _tree(tmp_path)
    given = _files(source)

    def work(root: Path) -> None:
        shutil.rmtree(root / "pkg")
        for name in ("pkg", "edited.txt", "untouched.txt"):
            (root / name).write_text("run\n")

    with pytest.raises(SyncBindingSourceConflictError, match=f"{re.escape(linked)}.*refuses"):
        _hand_back(
            tmp_path,
            work,
            lambda root: os.link(root / linked, tmp_path / "elsewhere"),
            workspace=_sandbox,
            preserve_git_modes=False,
        )

    assert _files(source) == given


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
@pytest.mark.parametrize("workspace", [LocalWorkspace, _sandbox], ids=["folder", "sandbox"])
def test_a_deletion_the_source_doesnt_permit_is_a_conflict_before_anything_changes(
    tmp_path: Path, workspace: Callable[..., Any]
) -> None:
    source, _ = _tree(tmp_path)
    given = _files(source)

    def work(root: Path) -> None:
        (root / "pkg/a.txt").unlink()
        (root / "edited.txt").write_text("run\n")

    try:
        with pytest.raises(SyncBindingSourceConflictError, match=r"pkg/a\.txt"):
            _hand_back(
                tmp_path,
                work,
                lambda root: (root / "pkg").chmod(0o555),
                workspace=workspace,
                preserve_git_modes=False,
            )
    finally:
        (source / "pkg").chmod(0o755)

    assert _files(source) == given


def test_somebody_elses_file_in_a_sandbox_is_written_and_keeps_its_mode(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    (source / "edited.txt").chmod(0o666)
    python = tmp_path / "python"
    # Another user can't be had here, so the guest may not set a mode.
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "def refused(descriptor, mode):\n"
        "    raise PermissionError(1, 'Operation not permitted')\n"
        "os.fchmod = refused\n"
        "program, sys.argv = sys.argv[2], sys.argv[2:]\n"
        "exec(program)\n"
    )
    python.chmod(0o755)

    def work(root: Path) -> None:
        (root / "edited.txt").write_text("run\n")
        (root / "edited.txt").chmod(0o755)
        (root / "ünew.txt").write_text("run\n")

    _hand_back(
        tmp_path,
        work,
        workspace=lambda root, workspace_id: RunnerWorkspace(
            LocalRunner(root), cwd=None, workspace_id=workspace_id, python_executable=str(python)
        ),
        preserve_git_modes=False,
    )

    assert (source / "edited.txt").read_text() == (source / "ünew.txt").read_text() == "run\n"
    assert (source / "edited.txt").stat().st_mode & 0o777 == 0o666


def test_more_than_one_command_takes_is_refused_before_anything_changes(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    given = _files(source)

    class OneCommand(LocalRunner):
        max_exec_stdin_bytes = 256 * 1024

        def binary_stream_capability(self) -> None:
            return None

    def work(root: Path) -> None:
        shutil.rmtree(root / "pkg")
        (root / "pkg").write_text("run\n" * 100_000)

    with pytest.raises(RuntimeError, match="doesn't fit in the 262144 bytes one command"):
        _hand_back(
            tmp_path,
            work,
            workspace=lambda root, workspace_id: RunnerWorkspace(
                OneCommand(root), cwd=None, workspace_id=workspace_id
            ),
            preserve_git_modes=False,
        )

    assert _files(source) == given


def test_a_mode_change_doesnt_count_when_modes_arent_kept(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    snapshot = _hand_back(
        tmp_path,
        _remove,
        lambda root: (root / "removed.txt").chmod(0o755),
        preserve_git_modes=False,
    )

    assert not (source / "removed.txt").exists()
    assert _kept(snapshot) == (0, [], False)


@pytest.mark.parametrize(
    "meanwhile", [_remove, _recreate, _to_directory], ids=["gone", "same-again", "directory"]
)
def test_a_deletion_without_another_file_in_its_place_reports_nothing(
    tmp_path: Path, meanwhile: Work
) -> None:
    source, _ = _tree(tmp_path)

    snapshot = _hand_back(tmp_path, _remove, meanwhile)

    assert not (source / "removed.txt").is_file()
    assert _kept(snapshot) == (0, [], False)
    if meanwhile is _to_directory:
        assert (source / "removed.txt/theirs.txt").read_text() == "theirs\n"


@pytest.mark.parametrize("change", ["bytes", "mode"])
@pytest.mark.parametrize("modes", [True, False])
def test_a_write_between_the_comparison_and_the_delete_is_kept(
    tmp_path: Path, change: str, modes: bool
) -> None:
    source, _ = _tree(tmp_path)

    def slip_in(root: Path) -> None:
        if change == "bytes":
            (root / "removed.txt").write_text("theirs\n")
        else:
            (root / "removed.txt").chmod(0o755)

    class Raced(LocalWorkspace):
        async def delete_if_revision(self, path, **expected):
            slip_in(source)
            return await super().delete_if_revision(path, **expected)

        async def delete_if_revision_with_git_mode(self, path, **expected):
            slip_in(source)
            return await super().delete_if_revision_with_git_mode(path, **expected)

    snapshot = _hand_back(tmp_path, _remove, workspace=Raced, preserve_git_modes=modes)

    kept = change == "bytes" or modes
    assert (source / "removed.txt").exists() is kept
    assert _kept(snapshot) == ((1, ["removed.txt"], False) if kept else (0, [], False))


def _file_to_directory(root: Path) -> None:
    (root / "removed.txt").unlink()
    (root / "removed.txt").mkdir()
    (root / "removed.txt/part.txt").write_text("run\n")


def _directory_to_file(root: Path) -> None:
    shutil.rmtree(root / "pkg")
    (root / "pkg").write_text("run\n")


@pytest.mark.parametrize("work", [_file_to_directory, _directory_to_file])
def test_the_run_swaps_a_file_and_a_directory(tmp_path: Path, work: Work) -> None:
    source, target = _tree(tmp_path)

    snapshot = _hand_back(tmp_path, work)

    assert _files(source) == _files(target)
    assert _kept(snapshot) == (0, [], False)


@pytest.mark.parametrize(
    ("work", "theirs"),
    [
        (_file_to_directory, "removed.txt"),
        (_directory_to_file, "pkg/a.txt"),
        # Not the first to go: the check has to come before every deletion.
        (_directory_to_file, "pkg/b.txt"),
        (_directory_to_file, "pkg/theirs.txt"),
    ],
    ids=["file-to-directory", "directory-to-file", "second-file", "new-file-in-the-directory"],
)
def test_someone_elses_file_where_the_run_needs_the_place_is_a_conflict(
    tmp_path: Path, work: Work, theirs: str
) -> None:
    source, _ = _tree(tmp_path)
    expected = {**_files(source), theirs: "theirs\n"}

    def also_edit(root: Path) -> None:
        work(root)
        (root / "edited.txt").write_text("run\n")

    with pytest.raises(SyncBindingSourceConflictError, match=re.escape(theirs)):
        _hand_back(tmp_path, also_edit, lambda root: (root / theirs).write_text("theirs\n"))

    # Nothing was changed, the other edit included.
    assert _files(source) == expected


def test_a_mode_change_where_the_run_needs_the_place_is_a_conflict(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    with pytest.raises(SyncBindingSourceConflictError, match=r"pkg/b\.txt"):
        _hand_back(tmp_path, _directory_to_file, lambda root: (root / "pkg/b.txt").chmod(0o755))

    assert (source / "pkg/a.txt").exists()


def test_a_directory_named_with_pattern_characters_is_checked_too(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    (source / "x[1]*").mkdir()
    (source / "x[1]*/a.txt").write_text("given\n")

    def work(root: Path) -> None:
        shutil.rmtree(root / "x[1]*")
        (root / "x[1]*").write_text("run\n")

    with pytest.raises(SyncBindingSourceConflictError, match="theirs"):
        _hand_back(tmp_path, work, lambda root: (root / "x[1]*/theirs.txt").write_text("theirs\n"))

    assert (source / "x[1]*/a.txt").read_text() == "given\n"


def test_a_write_after_the_check_still_stops_a_swap(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    class Raced(LocalWorkspace):
        async def delete_if_revision_with_git_mode(self, path, **expected):
            if path == "pkg/b.txt":
                (source / path).write_text("theirs\n")
            return await super().delete_if_revision_with_git_mode(path, **expected)

    with pytest.raises(SyncBindingSourceConflictError, match=r"pkg/b\.txt"):
        _hand_back(tmp_path, _directory_to_file, workspace=Raced)

    # The deletion before it was made; their file is still there.
    assert not (source / "pkg/a.txt").exists()
    assert (source / "pkg/b.txt").read_text() == "theirs\n"


def test_someone_else_turned_the_runs_file_into_a_directory(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    with pytest.raises(SyncBindingSourceConflictError, match=r"theirs\.txt.* before any"):
        _hand_back(
            tmp_path,
            lambda root: (root / "removed.txt").write_text("run\n"),
            _to_directory,
        )

    assert (source / "removed.txt/theirs.txt").read_text() == "theirs\n"


def test_someone_else_turned_a_directory_the_run_emptied_into_a_file(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    def meanwhile(root: Path) -> None:
        shutil.rmtree(root / "pkg")
        (root / "pkg").write_text("theirs\n")

    snapshot = _hand_back(tmp_path, lambda root: shutil.rmtree(root / "pkg"), meanwhile)

    assert (source / "pkg").read_text() == "theirs\n"
    assert _kept(snapshot) == (0, [], False)


def _passes(
    tmp_path: Path, *steps: tuple[Work, Work], workspace: type[LocalWorkspace] = LocalWorkspace
) -> list[WorkspaceSnapshot | Exception]:
    """Copy-back after every step of one binding, as a shared allocation does."""

    async def run():
        binding = _binding(_target(tmp_path / "target"))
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
                except OSError as error:
                    results.append(error)
        finally:
            binding.abandon(bound)
        return results

    return asyncio.run(run())


def _nothing(root: Path) -> None:
    del root


def test_a_later_pass_starts_from_what_the_earlier_one_published(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)

    def write(name: str, content: str) -> Work:
        return lambda root: (root / name).write_text(content) and None

    first, second, third = _passes(
        tmp_path,
        (write("edited.txt", "run\n"), _nothing),
        # Published once and not touched since: their change to it stays.
        (write("new.txt", "run\n"), write("edited.txt", "theirs\n")),
        # Published by an earlier pass, so the source's copy is the run's to delete.
        (lambda root: (root / "new.txt").unlink(), _nothing),
    )

    for snapshot in (first, second, third):
        assert isinstance(snapshot, WorkspaceSnapshot)
        assert _kept(snapshot) == (0, [], False)
    assert (source / "edited.txt").read_text() == "theirs\n"
    assert not (source / "new.txt").exists()


def test_a_kept_file_isnt_deleted_later_and_a_later_write_replaces_it(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    contents: list[str] = []

    def look(root: Path) -> None:
        contents.append((root / "removed.txt").read_text())

    first, second, third = _passes(
        tmp_path,
        (_remove, lambda root: (root / "removed.txt").write_text("theirs\n") and None),
        (_nothing, look),
        (lambda root: (root / "removed.txt").write_text("run\n") and None, look),
    )

    assert isinstance(first, WorkspaceSnapshot) and _kept(first) == (1, ["removed.txt"], False)
    assert isinstance(second, WorkspaceSnapshot) and _kept(second) == (0, [], False)
    assert isinstance(third, WorkspaceSnapshot) and third.metadata["copied_files"] == 1
    assert contents == ["theirs\n", "theirs\n"]
    assert (source / "removed.txt").read_text() == "run\n"


def test_a_file_a_failed_pass_published_is_the_runs_to_delete(
    tmp_path: Path,
) -> None:
    source, _ = _tree(tmp_path)

    names = ("edited.txt", "pkg/b.txt")

    class FailAfterWriting(LocalWorkspace):
        failed = False

        async def write_bytes_with_git_mode(self, path, content, **options):
            await super().write_bytes_with_git_mode(path, content, **options)
            if path == "edited.txt" and not self.failed:
                type(self).failed = True
                raise OSError("injected failure")

    def edit(root: Path) -> None:
        for name in names:
            (root / name).write_text("run\n")

    def delete(root: Path) -> None:
        for name in names:
            (root / name).unlink()

    failed, retried = _passes(
        tmp_path,
        (edit, _nothing),
        (delete, _nothing),
        workspace=FailAfterWriting,
    )

    # The write failed after it was done, which only the next pass finds out.
    assert isinstance(failed, OSError)
    assert "whether its change arrived for 1 source files: 'edited.txt'" in failed.__notes__[0]
    assert isinstance(retried, WorkspaceSnapshot)
    assert _kept(retried) == (0, [], False)
    assert not (source / "edited.txt").exists()
    # The failed pass never got to this one: the source held what the run was given.
    assert not (source / "pkg/b.txt").exists()


def test_a_recovered_copy_back_knows_what_the_run_was_given(tmp_path: Path) -> None:
    source, target = _tree(tmp_path)

    async def run():
        workspace = LocalWorkspace(source, workspace_id="source")
        original = _binding(_target(target))
        bound = await original.bind(workspace, None, session_id="original")
        (target / "edited.txt").write_text("run\n")
        _remove(target)
        (target / "pkg/a.txt").unlink()
        state = json.loads(json.dumps(original._completion_finalization_recovery_state(bound)))
        original.abandon(bound)
        (source / "untouched.txt").write_text("theirs\n")
        (source / "pkg/a.txt").write_text("theirs\n")
        recovery: dict[str, Any] = {
            "session_id": "recovered",
            "agent_name": None,
            "environment_name": None,
            "recovery_state": state,
        }
        with pytest.raises(RuntimeError, match="policy changed"):
            await _binding(
                _target(target), copy_back_pattern="*.txt"
            )._recover_completion_finalization(workspace, None, **recovery)
        binding = _binding(_target(target))
        recovered = await binding._recover_completion_finalization(workspace, None, **recovery)
        return await binding.finalize(recovered, outcome="completed")

    snapshot = asyncio.run(run())

    assert snapshot is not None
    assert _files(source) == {
        "edited.txt": "run\n",
        "untouched.txt": "theirs\n",
        "pkg/a.txt": "theirs\n",
        "pkg/b.txt": "given\n",
    }
    assert _kept(snapshot) == (1, ["pkg/a.txt"], False)


def test_a_failed_measurement_changes_nothing_in_the_source(tmp_path: Path) -> None:
    source, target_root = _tree(tmp_path)
    before = _files(source)
    target = _target(target_root)
    capture = target.capture_content_manifest

    async def failing(**limits):
        raise RuntimeError("injected measurement failure")

    async def run() -> None:
        workspace = LocalWorkspace(source, workspace_id="source")
        target.capture_content_manifest = failing  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="injected measurement failure"):
            await _binding(target).bind(workspace, None, session_id="bind")

        target.capture_content_manifest = capture  # type: ignore[method-assign]
        binding = _binding(target)
        bound = await binding.bind(workspace, None, session_id="copy-back")
        _remove(target_root)
        (target_root / "new.txt").write_text("run\n")
        target.capture_content_manifest = failing  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="injected measurement failure"):
            await binding.finalize(bound, outcome="completed")
        assert _files(source) == before

        target.capture_content_manifest = capture  # type: ignore[method-assign]
        await binding.finalize(bound, outcome="completed")
        assert _files(source) == _files(target_root)

    asyncio.run(run())


def test_a_result_over_the_limits_changes_nothing_in_the_source(tmp_path: Path) -> None:
    source, _ = _tree(tmp_path)
    before = _files(source)

    def work(root: Path) -> None:
        _remove(root)
        (root / "large.txt").write_text("x" * 2000)

    with pytest.raises(RuntimeError, match="manifest"):
        _hand_back(tmp_path, work, max_total_bytes=1000)

    assert _files(source) == before


def test_kept_paths_say_when_they_were_cut(tmp_path: Path) -> None:
    source, target = _tree(tmp_path)
    # 100 paths of about 4,000 bytes each pass what a snapshot's metadata holds (256 KiB).
    directory = "/".join(["d" * 200] * 19)
    (source / directory).mkdir(parents=True)
    names = [f"{directory}/{index:03}.txt" for index in range(100)]
    for name in names:
        (source / name).write_text("given\n")

    def meanwhile(root: Path) -> None:
        for name in names:
            (root / name).write_text("theirs\n")

    snapshot = _hand_back(tmp_path, lambda root: shutil.rmtree(root / ("d" * 200)), meanwhile)

    count, paths, cut = _kept(snapshot)
    assert (count, cut) == (100, True)
    assert paths == names[: len(paths)]
    assert 0 < len(paths) < 100
    assert all((source / name).read_text() == "theirs\n" for name in names)
    assert not (target / ("d" * 200)).exists()


_HAND_BACK = """
import asyncio, sys
from pathlib import Path
from cayu.environments.bindings import SyncBinding
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

async def main(source, target, deletes, sandbox):
    workspace = RunnerWorkspace(LocalRunner(target), cwd=None, workspace_id=str(target))
    binding = SyncBinding(target_workspace=workspace, preserve_git_modes=not sandbox,
                          source_conflict_policy="writes_win")
    durable = (RunnerWorkspace(LocalRunner(source), cwd=None, workspace_id="source") if sandbox
               else LocalWorkspace(source, workspace_id="source"))
    bound = await binding.bind(durable, None, session_id=target.name)
    for path in sorted(target.glob("*.txt")):
        number = int(path.stem)
        if number % 2 == deletes:
            path.unlink()
        else:
            path.write_text(f"{target.name}\\n")
    print("ready", flush=True)
    sys.stdin.readline()
    await binding.finalize(bound, outcome="completed")

asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]),
                 sys.argv[4] == "sandbox"))
"""


@pytest.mark.parametrize("sandbox", [False, True], ids=["folder", "sandbox"])
@pytest.mark.parametrize("given", [True, False], ids=["in-place-of-a-file", "nothing-there"])
def test_an_excluded_path_is_refused_before_anything_changes(
    tmp_path: Path, sandbox: bool, given: bool
) -> None:
    source_root, target_root = tmp_path / "source", tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "other.txt").write_text("given\n")
    if given:
        (source_root / "pkg").write_text("given\n")
    excluded = {"excluded_path_patterns": ["pkg/private.txt"]}
    source: Any = (
        RunnerWorkspace(LocalRunner(source_root), cwd=None, workspace_id="source", **excluded)
        if sandbox
        else LocalWorkspace(source_root, workspace_id="source", **excluded)
    )
    before = _files(source_root)

    async def run() -> None:
        binding = _binding(_target(target_root), preserve_git_modes=False)
        bound = await binding.bind(source, None, session_id="session")
        (target_root / "pkg").unlink(missing_ok=True)
        (target_root / "pkg").mkdir()
        (target_root / "pkg/private.txt").write_text("run\n")
        (target_root / "other.txt").write_text("run\n")
        try:
            with pytest.raises(SyncBindingSourceConflictError, match="pkg/private.txt"):
                await binding.finalize(bound, outcome="completed")
        finally:
            binding.abandon(bound)

    asyncio.run(run())
    assert _files(source_root) == before


def test_a_binding_that_never_copies_back_is_recovered_too(tmp_path: Path) -> None:
    source, target = _tree(tmp_path)
    before = _files(source)

    async def run() -> None:
        workspace = LocalWorkspace(source, workspace_id="source")
        original = _binding(_target(target), sync_back="never")
        bound = await original.bind(workspace, None, session_id="original")
        (target / "edited.txt").write_text("run\n")
        state = json.loads(json.dumps(original._completion_finalization_recovery_state(bound)))
        original.abandon(bound)
        binding = _binding(_target(target), sync_back="never")
        recovered = await binding._recover_completion_finalization(
            workspace,
            None,
            session_id="recovered",
            agent_name=None,
            environment_name=None,
            recovery_state=state,
        )
        await binding.finalize(recovered, outcome="completed")

    asyncio.run(run())
    assert _files(source) == before


@pytest.mark.parametrize("kind", ["folder", "sandbox"])
def test_two_processes_handing_back_at_once_lose_no_write(tmp_path: Path, kind: str) -> None:
    source = tmp_path / "source"
    source.mkdir()
    for number in range(60):
        (source / f"{number}.txt").write_text("given\n")
    children = []
    try:
        for deletes in (0, 1):
            target = tmp_path / f"process-{deletes}"
            target.mkdir()
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _HAND_BACK,
                        str(source),
                        str(target),
                        str(deletes),
                        kind,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
        for child in children:
            assert child.stdout is not None
            assert child.stdout.readline() == "ready\n"
        for child in children:
            assert child.stdin is not None
            child.stdin.write("go\n")
            child.stdin.flush()
        for child in children:
            child.communicate(timeout=120)
            assert child.returncode == 0
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()

    # Each deleted what the other wrote. Whichever came first, the write is there.
    assert _files(source) == {
        f"{number}.txt": f"process-{1 - number % 2}\n" for number in range(60)
    }


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"copy_back_scope": "all"}, ValueError, "copy_back_scope"),
        ({"max_total_bytes": None}, ValueError, "max_total_bytes"),
        ({"copy_in_scope": "changed"}, ValueError, "copy_in_scope"),
        ({"source_conflict_policy": "newest"}, ValueError, "writes_win"),
    ],
)
def test_options_that_cant_work_are_refused(
    tmp_path: Path, options: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        _binding(_target(tmp_path), **options)


@pytest.mark.parametrize("delete_missing", [True, False])
def test_modes_a_sandbox_cant_keep_are_refused_at_bind(
    tmp_path: Path, delete_missing: bool
) -> None:
    source, target = _tree(tmp_path)

    with pytest.raises(TypeError, match="preserve_git_modes=False"):
        _hand_back(tmp_path, _remove, workspace=_sandbox, delete_missing=delete_missing)

    assert _files(target) == {} and (source / "removed.txt").exists()


def test_a_target_that_cant_hash_its_files_is_refused_before_anything_is_copied(
    tmp_path: Path,
) -> None:
    source, target = _tree(tmp_path)
    (target / "stale.txt").write_text("stale\n")
    binding = _binding(LocalWorkspace(target, workspace_id="target"))

    with pytest.raises(TypeError, match="capture_content_manifest"):
        asyncio.run(
            binding.bind(LocalWorkspace(source, workspace_id="source"), None, session_id="session")
        )

    assert _files(target) == {"stale.txt": "stale\n"}
