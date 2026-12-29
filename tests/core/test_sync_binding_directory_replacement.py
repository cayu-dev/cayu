"""Copy-back publishes a path that changed between a directory and a file."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from cayu.environments.bindings import SyncBinding, SyncBindingSourceConflictError
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

POLICIES = ["require_revision", "overwrite"]


class Sync:
    def __init__(self, tmp_path: Path, policy: str, files: dict[str, bytes]) -> None:
        self.source_root = tmp_path / "source"
        self.target_root = tmp_path / "target"
        self.target_root.mkdir()
        for name, content in files.items():
            path = self.source_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.source = LocalWorkspace(self.source_root, workspace_id="source")
        self.target = RunnerWorkspace(LocalRunner(self.target_root), workspace_id="target")
        self.policy = policy

    def binding(self, *, max_files: int = 100) -> SyncBinding:
        return SyncBinding(
            target_workspace=self.target,
            source_conflict_policy=self.policy,
            preserve_git_modes=True,
            max_files=max_files,
            max_file_bytes=1024 * 1024,
        )


@pytest.mark.parametrize("policy", POLICIES)
def test_copy_back_replaces_a_directory_with_a_file(tmp_path: Path, policy: str) -> None:
    sync = Sync(
        tmp_path,
        policy,
        {"package/__init__.py": b"old\n", "package/sub/deep.py": b"old\n", "a.py": b"a\n"},
    )

    async def run() -> None:
        binding = sync.binding()
        bound = await binding.bind(sync.source, None, session_id="directory-to-file")
        try:
            shutil.rmtree(sync.target_root / "package")
            (sync.target_root / "package").write_bytes(b"new\n")
            (sync.target_root / "a.py").unlink()
            assert await binding.finalize(bound, outcome="completed") is not None
        finally:
            binding.abandon(bound)

    asyncio.run(run())
    assert [path.name for path in sync.source_root.iterdir()] == ["package"]
    assert (sync.source_root / "package").read_bytes() == b"new\n"


@pytest.mark.parametrize("policy", POLICIES)
def test_copy_back_replaces_a_file_with_a_directory(tmp_path: Path, policy: str) -> None:
    sync = Sync(tmp_path, policy, {"package": b"old\n"})

    async def run() -> None:
        binding = sync.binding()
        bound = await binding.bind(sync.source, None, session_id="file-to-directory")
        try:
            (sync.target_root / "package").unlink()
            (sync.target_root / "package").mkdir()
            (sync.target_root / "package" / "__init__.py").write_bytes(b"new\n")
            assert await binding.finalize(bound, outcome="completed") is not None
        finally:
            binding.abandon(bound)

    asyncio.run(run())
    assert (sync.source_root / "package" / "__init__.py").read_bytes() == b"new\n"


@pytest.mark.parametrize("policy", POLICIES)
def test_copy_back_keeps_a_directory_holding_a_file_it_did_not_copy_in(
    tmp_path: Path, policy: str
) -> None:
    sync = Sync(tmp_path, policy, {"package/__init__.py": b"old\n"})

    async def run() -> None:
        binding = sync.binding()
        bound = await binding.bind(sync.source, None, session_id="directory-with-more")
        try:
            (sync.source_root / "package" / "added.py").write_bytes(b"concurrent\n")
            shutil.rmtree(sync.target_root / "package")
            (sync.target_root / "package").write_bytes(b"new\n")
            with pytest.raises((SyncBindingSourceConflictError, ValueError)):
                await binding.finalize(bound, outcome="completed")
            added = sync.source_root / "package" / "added.py"
            assert added.read_bytes() == b"concurrent\n"

            # Its file moved away, the same copy-back goes through.
            added.unlink()
            assert await binding.finalize(bound, outcome="completed") is not None
        finally:
            binding.abandon(bound)

    asyncio.run(run())
    assert (sync.source_root / "package").read_bytes() == b"new\n"


@pytest.mark.parametrize("policy", POLICIES)
def test_the_file_limit_does_not_bound_replaced_directories(tmp_path: Path, policy: str) -> None:
    sync = Sync(tmp_path, policy, {"package/a/b/c.py": b"old\n"})

    async def run() -> None:
        binding = sync.binding(max_files=1)
        bound = await binding.bind(sync.source, None, session_id="nested")
        try:
            shutil.rmtree(sync.target_root / "package")
            (sync.target_root / "package").write_bytes(b"new\n")
            assert await binding.finalize(bound, outcome="completed") is not None
        finally:
            binding.abandon(bound)

    asyncio.run(run())
    assert (sync.source_root / "package").read_bytes() == b"new\n"


def test_a_completed_directory_to_file_publication_can_be_replayed(tmp_path: Path) -> None:
    from cayu.environments._copy_back_guard import CopyBackGuard, copy_back_guard

    sync = Sync(tmp_path, "require_revision", {"package/__init__.py": b"old\n"})

    async def run() -> None:
        original = sync.binding()
        bound = await original.bind(sync.source, None, session_id="replayed")
        shutil.rmtree(sync.target_root / "package")
        (sync.target_root / "package").write_bytes(b"new\n")
        saved = original._completion_finalization_recovery_state(bound)
        assert saved is not None

        async def still_owed() -> None:
            return None

        deferred: list[object] = []
        token = copy_back_guard.set(CopyBackGuard(still_owed, on_after_settlement=deferred.append))
        try:
            assert await original.finalize(bound, outcome="completed") is not None
        finally:
            copy_back_guard.reset(token)

        binding = sync.binding()
        recovered = await binding._recover_completion_finalization(
            sync.source,
            None,
            session_id="replayed",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        try:
            assert await binding.finalize(recovered, outcome="completed") is not None
        finally:
            binding.abandon(recovered)

    asyncio.run(run())
    assert (sync.source_root / "package").read_bytes() == b"new\n"


def test_a_directory_created_during_the_session_is_a_conflict(tmp_path: Path) -> None:
    sync = Sync(tmp_path, "require_revision", {"a.py": b"a\n"})

    async def run() -> None:
        binding = sync.binding()
        bound = await binding.bind(sync.source, None, session_id="concurrent")
        try:
            (sync.source_root / "out" / "inbox").mkdir(parents=True)
            (sync.target_root / "out").write_bytes(b"new\n")
            with pytest.raises(SyncBindingSourceConflictError):
                await binding.finalize(bound, outcome="completed")
        finally:
            binding.abandon(bound)

    asyncio.run(run())
    assert (sync.source_root / "out" / "inbox").is_dir()


def test_a_partial_replacement_can_be_recovered(tmp_path: Path) -> None:
    sync = Sync(tmp_path, "require_revision", {"package/__init__.py": b"old\n"})

    async def run() -> None:
        original = sync.binding()
        bound = await original.bind(sync.source, None, session_id="recovered")
        added = sync.source_root / "package" / "added.py"
        added.write_bytes(b"concurrent\n")
        shutil.rmtree(sync.target_root / "package")
        (sync.target_root / "package").write_bytes(b"new\n")
        with pytest.raises(SyncBindingSourceConflictError):
            await original.finalize(bound, outcome="completed")
        # Saved after the attempt deleted the directory's own file.
        saved = original._completion_finalization_recovery_state(bound)
        assert saved is not None
        original.abandon(bound)
        added.unlink()

        binding = sync.binding()
        recovered = await binding._recover_completion_finalization(
            sync.source,
            None,
            session_id="recovered",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        try:
            assert await binding.finalize(recovered, outcome="completed") is not None
        finally:
            binding.abandon(recovered)

    asyncio.run(run())
    assert (sync.source_root / "package").read_bytes() == b"new\n"
