"""``find_write_obstacle`` says what the writes and the deletes would refuse.

Each state of the workspace is looked at first and then really written to: when the two
disagree, a copy-back starts that can't end.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import os
import posixpath
import shutil
import stat
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace, _local_guard
from cayu.workspaces.base import WorkspacePathExcludedError

GIVEN = b"given\n"
REVISION = f"sha256:{hashlib.sha256(GIVEN).hexdigest()}"


def _instead(root: Path, make: Callable[[Path], object]) -> None:
    (root / "dir/f").unlink()
    make(root / "dir/f")


def _directory_with_a_file(path: Path) -> None:
    path.mkdir()
    (path / "theirs").write_text("theirs\n")


def _linked_parent(root: Path) -> None:
    (root / "dir").rename(root / "moved")
    (root / "dir").symlink_to("moved")


# Files keep the given bytes: other content is for the revision checks to find.
# Every reason for which a guarded write, a conditional delete or a bulk write refuses a path.
STATES: dict[str, Callable[[Path], object]] = {
    "as-given": lambda root: None,
    "gone": lambda root: (root / "dir/f").unlink(),
    "directory-gone": lambda root: ((root / "dir/f").unlink(), (root / "dir").rmdir()),
    "hard-link": lambda root: os.link(root / "dir/f", root.parent / "elsewhere"),
    "link": lambda root: _instead(root, lambda path: path.symlink_to("../other")),
    "dangling-link": lambda root: _instead(root, lambda path: path.symlink_to("nowhere")),
    "linked-parent": _linked_parent,
    "fifo": lambda root: _instead(root, os.mkfifo),
    "empty-directory": lambda root: _instead(root, Path.mkdir),
    "directory-with-a-file": lambda root: _instead(root, _directory_with_a_file),
    "file-as-parent": lambda root: (
        (root / "dir/f").unlink(),
        (root / "dir").rmdir(),
        (root / "dir").write_bytes(GIVEN),
    ),
    "executable": lambda root: (root / "dir/f").chmod(0o755),
    "read-only": lambda root: (root / "dir/f").chmod(0o444),
    "write-only": lambda root: (root / "dir/f").chmod(0o222),
    "no-permissions": lambda root: (root / "dir/f").chmod(0),
    "read-only-parent": lambda root: (root / "dir").chmod(0o555),
    "read-only-parent-and-gone": lambda root: (
        (root / "dir/f").unlink(),
        (root / "dir").chmod(0o555),
    ),
    "unlistable-parent": lambda root: (root / "dir").chmod(0o333),
    "unsearchable-parent": lambda root: (root / "dir").chmod(0o666),
    "read-only-root": lambda root: root.chmod(0o555),
    "unlistable-root": lambda root: root.chmod(0o333),
}

# Paths that the workspace leaves out.
EXCLUSIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "excluded-file": {"excluded_path_patterns": ("dir/f",)},
    "excluded-directory": {"excluded_directory_names": ("dir",)},
    "excluded-by-a-pattern-for-the-directory": {"excluded_path_patterns": ("dir",)},
    "excluded-below-the-file": {"excluded_path_patterns": ("dir/f/*",)},
    "excluded-elsewhere": {"excluded_path_patterns": ("other",)},
}
STATES.update({state: lambda root: None for state in EXCLUSIONS})


def _running_program(root: Path) -> subprocess.Popen[bytes]:
    sleep = shutil.which("sleep")
    if sys.platform != "linux" or sleep is None:
        pytest.skip("Only Linux refuses to write to a program that runs.")
    shutil.copy(sleep, root / "dir/f")
    return subprocess.Popen([root / "dir/f", "60"])


STATES["running-program"] = _running_program

# What a copy-back does: the files it writes and the given files it deletes first.
CHANGES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "write": (("dir/f",), ()),
    "write-below": (("dir/f/new",), ("dir/f",)),
    "write-in-the-directorys-place": (("dir",), ("dir/f",)),
    "delete": ((), ("dir/f",)),
    "delete-and-write": (("dir/f",), ("dir/f",)),
    "spelled-another-way": (("./dir",), ("dir//f", "./dir/f")),
    "a-name-too-long": (("dir/" + "n" * 300,), ()),
    "a-name-too-long-below-a-new-directory": (("dir/new/" + "n" * 300,), ()),
    "a-name-too-long-below-the-file": (("dir/f/" + "n" * 300,), ("dir/f",)),
    "a-name-too-long-further-below-the-file": (("dir/f/new/" + "n" * 300,), ("dir/f",)),
    "the-longest-name": (("dir/f/" + "n" * 255,), ("dir/f",)),
    "write-below-whatever-is-removed": (("dir/f/new",), ("dir", "dir/f")),
    "a-name-too-long-below-whatever-is-removed": (("dir/f/" + "n" * 300,), ("dir", "dir/f")),
}


# How each policy of a copy-back writes and deletes: whether it names a revision.
POLICIES = {
    "overwrite": (False, False),
    "writes_win": (False, True),
    "require_revision": (True, True),
}


async def _replace(
    workspace: LocalWorkspace | RunnerWorkspace, path: str, revision: str = REVISION
) -> None:
    try:
        await workspace.create_bytes(path, b"run\n")
    except FileExistsError:
        await workspace.replace_bytes(path, b"run\n", expected_revision=revision)


async def _write(
    workspace: LocalWorkspace | RunnerWorkspace, path: str, *, git_mode: int | None = None
) -> None:
    if isinstance(workspace, LocalWorkspace):
        await workspace.write_bytes(path, b"run\n")
        return
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        member = tarfile.TarInfo(posixpath.normpath(path))
        member.size = 4
        if git_mode is not None:
            member.mode, member.uname = git_mode, "cayu.git-mode.v1"
        archive.addfile(member, io.BytesIO(b"run\n"))
    size = buffer.tell()
    buffer.seek(0)
    await workspace.write_tar_stream(buffer, archive_bytes=size)


def _look_and_change(root: Path, kind: str, state: str, change: str, policy: str) -> str | None:
    """Look, really make the change, and say how the two disagree."""
    (root / "dir").mkdir(parents=True)
    (root / "dir/f").write_bytes(GIVEN)
    (root / "other").write_bytes(GIVEN)
    paths, removed = CHANGES[change]
    conditional_writes, conditional_deletes = POLICIES[policy]
    excluded: Any = EXCLUSIONS.get(state, {})
    workspace: LocalWorkspace | RunnerWorkspace = (
        LocalWorkspace(root, workspace_id="source", **excluded)
        if kind == "folder"
        else RunnerWorkspace(LocalRunner(root), cwd=None, workspace_id="source", **excluded)
    )

    async def really() -> None:
        for path in removed:
            try:
                if conditional_deletes:
                    await workspace.delete_if_revision(path, expected_revision=revision)
                else:
                    await workspace.delete(path)
            except (FileNotFoundError, IsADirectoryError):
                # A runner's workspace also calls what isn't a file "not found". Where every
                # revision counts, that is somebody's, unless the run writes below it.
                below = any(p.startswith(f"{path}/") for p in paths)
                if conditional_writes and os.path.lexists(root / path) and not below:
                    raise
            except WorkspacePathExcludedError:
                raise
            except ValueError:
                # A copy-back keeps such a file, unless it needs the place or compares
                # every revision.
                if paths or conditional_writes:
                    raise
        for path in directories:
            await workspace.prune_empty_directories(path, max_directories=10)
        for path in paths:
            if conditional_writes:
                await _replace(workspace, path, revision)
            else:
                await _write(workspace, path)

    running = STATES[state](root)
    revision = REVISION
    if state == "running-program":
        revision = f"sha256:{hashlib.sha256((root / 'dir/f').read_bytes()).hexdigest()}"
    try:
        try:
            obstacle, directories = asyncio.run(
                workspace.find_write_obstacle(
                    paths,
                    removed=removed,
                    conditional_writes=conditional_writes,
                    conditional_deletes=conditional_deletes,
                )
            )
        except Exception as exc:
            return f"{change}: the look failed with {exc!r}"
        refusal: Exception | None = None
        try:
            asyncio.run(really())
        except Exception as exc:
            refusal = exc
    finally:
        if isinstance(running, subprocess.Popen):
            running.kill()
            running.wait()
        with contextlib.suppress(OSError):
            root.chmod(0o755)
            (root / "dir").chmod(0o755)
    if (obstacle is None) == (refusal is None):
        return None
    return f"{change}: the look found {obstacle!r}, the change ended with {refusal!r}"


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("kind", ["folder", "runner"])
def test_the_look_ahead_and_the_changes_agree(
    tmp_path: Path, kind: str, state: str, policy: str
) -> None:
    # One test for all changes, each on a new tree: a test apiece would be hundreds.
    found = [
        _look_and_change(tmp_path / change / "root", kind, state, change, policy)
        for change in CHANGES
    ]
    disagreements = [each for each in found if each is not None]
    assert not disagreements, "\n".join(disagreements)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may change every file's mode")
def test_somebody_elses_file_cant_be_given_a_mode(tmp_path: Path) -> None:
    root, python = tmp_path / "root", tmp_path / "python"
    root.mkdir()
    (root / "f").write_bytes(GIVEN)
    (root / "f").chmod(0o666)
    # Another user can't be had here, so the guest is told that it is one.
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "def refused(descriptor, mode):\n"
        "    raise PermissionError(1, 'Operation not permitted')\n"
        "os.geteuid, os.fchmod = lambda: 4242, refused\n"
        "program, sys.argv = sys.argv[2], sys.argv[2:]\n"
        "exec(program)\n"
    )
    python.chmod(0o755)
    workspace = RunnerWorkspace(
        LocalRunner(root), cwd=None, workspace_id="source", python_executable=str(python)
    )

    def look(**options: bool) -> str | None:
        return asyncio.run(workspace.find_write_obstacle(("f",), **options))[0]

    assert look(git_modes=True) == "f"
    # Without a mode, or with a new file in its place, nothing needs the owner.
    assert look() is None and look(git_modes=True, conditional_writes=True) is None
    asyncio.run(_write(workspace, "f"))
    (root / "f").write_bytes(GIVEN)
    asyncio.run(_replace(workspace, "f"))
    (root / "f").chmod(0o666)
    with pytest.raises(RuntimeError, match="not permitted"):
        asyncio.run(_write(workspace, "f", git_mode=0o644))


def test_a_sticky_directory_holds_on_to_other_peoples_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    me, someone, the_directorys = 5, 6, 7
    directory = os.open(tmp_path, os.O_RDONLY)
    here = SimpleNamespace(st_mode=stat.S_IFDIR | stat.S_ISVTX | 0o777, st_uid=the_directorys)
    with monkeypatch.context() as patched:
        patched.setattr(_local_guard.os, "fstat", lambda descriptor: here)
        patched.setattr(_local_guard.os, "geteuid", lambda: me)
        fixed = [
            _local_guard._entry_is_fixed(directory, SimpleNamespace(st_uid=owner))
            for owner in (me, someone)
        ]
        new = _local_guard._entry_is_fixed(directory)
    os.close(directory)
    assert (fixed, new) == ([False, True], False)


def test_a_long_request_is_split_and_finds_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"d{number}" for number in range(12)]
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "f").write_bytes(GIVEN)
    monkeypatch.setattr("cayu.workspaces.runner._RUNNER_WORKSPACE_MEASURE_BATCH_BYTES", 20)
    workspace = RunnerWorkspace(LocalRunner(tmp_path), cwd=None, workspace_id="source")
    removed = [f"{name}/f" for name in names]

    async def look(paths: list[str]) -> tuple[str | None, tuple[str, ...]]:
        return await workspace.find_write_obstacle(tuple(paths), removed=removed)

    assert asyncio.run(look(names[:6])) == (None, tuple(names[:6]))
    os.link(tmp_path / "d5/f", tmp_path / "elsewhere")
    assert asyncio.run(look(names[:6]))[0] == "d5/f"
    (tmp_path / "elsewhere").unlink()
    if os.geteuid() != 0:
        (tmp_path / "d11").chmod(0o555)
        assert asyncio.run(look(names[:6]))[0] == "d11/f"
        (tmp_path / "d11").chmod(0o755)


@pytest.mark.parametrize("kind", ["folder", "runner"])
def test_a_path_outside_the_workspace_is_refused_as_ever(tmp_path: Path, kind: str) -> None:
    workspace: LocalWorkspace | RunnerWorkspace = (
        LocalWorkspace(tmp_path, workspace_id="source")
        if kind == "folder"
        else RunnerWorkspace(LocalRunner(tmp_path), cwd=None, workspace_id="source")
    )
    for paths, removed in ((("../f",), ()), ((), ("../f",))):
        with pytest.raises(ValueError):
            asyncio.run(workspace.find_write_obstacle(paths, removed=removed))
