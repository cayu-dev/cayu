"""Completion replay must tolerate directories created by its own publication."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cayu.environments.bindings import SyncBinding
from cayu.workspaces import LocalWorkspace


@pytest.mark.parametrize("preserve_modes", [False, True], ids=["bytes", "git-modes"])
def test_completed_file_to_directory_publication_can_be_replayed(
    tmp_path: Path, preserve_modes: bool
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "package").write_bytes(b"old flat module\n")
    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")

    def make_binding() -> SyncBinding:
        return SyncBinding(
            target_workspace=target,
            source_conflict_policy="require_revision",
            preserve_git_modes=preserve_modes,
            max_file_bytes=1024,
            max_total_bytes=4096,
        )

    async def run() -> None:
        from cayu.environments._copy_back_guard import CopyBackGuard, copy_back_guard

        original = make_binding()
        bound = await original.bind(source, None, session_id="file-to-directory")
        await target.delete("package")
        await target.write_bytes("package/__init__.py", b"VALUE = 1\n")
        # Runtime checkpoints this marker before publication, not after each
        # conditional mutation. A worker can stop after writes commit but
        # before the completion marker is cleared.
        saved = original._completion_finalization_recovery_state(bound)
        assert saved is not None

        async def still_owed() -> None:
            return None

        deferred: list[object] = []
        token = copy_back_guard.set(CopyBackGuard(still_owed, on_after_settlement=deferred.append))
        try:
            first = await original.finalize(bound, outcome="completed")
        finally:
            copy_back_guard.reset(token)
        assert first is not None
        assert (source_root / "package/__init__.py").read_bytes() == b"VALUE = 1\n"

        binding = make_binding()
        recovered = await binding._recover_completion_finalization(
            source,
            None,
            session_id="file-to-directory",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        try:
            snapshot = await binding.finalize(recovered, outcome="completed")
            assert snapshot is not None
            assert (source_root / "package/__init__.py").read_bytes() == b"VALUE = 1\n"
        finally:
            binding.abandon(recovered)

    asyncio.run(run())
