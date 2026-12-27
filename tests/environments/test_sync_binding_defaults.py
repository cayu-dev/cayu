"""What a copy-back does under the policies that were there first, for each kind of change."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cayu.environments.bindings import SyncBinding
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace


def _file_to_directory(root: Path) -> None:
    (root / "swap").unlink()
    (root / "swap").mkdir()
    (root / "swap/new.txt").write_text("run\n")


# The change, then the files that were copied, deleted and left out as unchanged.
CHANGES: dict[str, tuple[Callable[[Path], Any], tuple[int, int, int]]] = {
    "nothing": (lambda root: None, (0, 0, 4)),
    "content": (lambda root: (root / "a.txt").write_text("run\n"), (1, 0, 3)),
    "mode": (lambda root: (root / "run.sh").chmod(0o755), (1, 0, 3)),
    "new": (lambda root: (root / "new.txt").write_text("run\n"), (1, 0, 4)),
    "deleted": (lambda root: (root / "a.txt").unlink(), (0, 1, 3)),
    "file-to-directory": (_file_to_directory, (1, 1, 3)),
}


def _tree(root: Path) -> dict[str, tuple[str, bool]]:
    return {
        path.relative_to(root).as_posix(): (path.read_text(), bool(path.stat().st_mode & 0o100))
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("policy", ["overwrite", "require_revision"])
@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("source_kind", ["folder", "folder-with-modes", "sandbox"])
def test_each_kind_of_change_comes_back(
    tmp_path: Path, policy: Any, change: str, source_kind: str
) -> None:
    source_root, target_root = tmp_path / "source", tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    for name in ("a.txt", "b.txt", "run.sh", "swap"):
        (source_root / name).write_text("given\n")
        (source_root / name).chmod(0o644)
    source: Any = (
        RunnerWorkspace(LocalRunner(source_root), cwd=None, workspace_id="source")
        if source_kind == "sandbox"
        else LocalWorkspace(source_root, workspace_id="source")
    )
    work, (copied, deleted, unchanged) = CHANGES[change]

    async def run() -> Any:
        binding = SyncBinding(
            target_workspace=RunnerWorkspace(
                LocalRunner(target_root), cwd=None, workspace_id="target"
            ),
            source_conflict_policy=policy,
            preserve_git_modes=source_kind == "folder-with-modes",
            max_file_bytes=1024,
        )
        bound = await binding.bind(source, None, session_id="session")
        work(target_root)
        return await binding.finalize(bound, outcome="completed")

    metadata = dict(asyncio.run(run()).metadata)

    assert metadata.pop("copied_bytes") == sum(
        len(text) for text, _ in [_tree(source_root)[name] for name in _changed(change)]
    )
    assert metadata == {
        "target_workspace_id": "target",
        "outcome": "completed",
        "source_conflict_policy": policy,
        "sync_back": "always",
        "delete_missing": True,
        "copied_files": copied,
        "deleted_files": deleted,
        "unchanged_files": unchanged,
        "copy_back_scope": "changed",
    }
    wanted = _tree(target_root)
    # One file at a time, a workspace writes only the bytes.
    carries_modes = source_kind == "folder-with-modes" or (
        source_kind == "sandbox" and policy == "overwrite"
    )
    if change == "mode" and not carries_modes:
        wanted["run.sh"] = ("given\n", False)
    assert _tree(source_root) == wanted


def _changed(change: str) -> list[str]:
    return {
        "content": ["a.txt"],
        "mode": ["run.sh"],
        "new": ["new.txt"],
        "file-to-directory": ["swap/new.txt"],
    }.get(change, [])
