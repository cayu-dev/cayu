"""Target-proof verification for SyncBinding live finalization and recovery."""

from __future__ import annotations

import asyncio
import hashlib
import io
import shutil
import socket
import tarfile
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.core.late_copy_back_support import MARKER, Worker
from tests.core.test_late_copy_back import _recover

import cayu.environments.bindings as bindings
from cayu import SessionStatus
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.environments._coding_product_evidence import require_no_publishable_ignored_paths
from cayu.environments._ephemeral_git import initialize_ephemeral_git_baseline
from cayu.runners import ExecCommand, LocalRunner
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.workspaces import (
    LocalWorkspace,
    RunnerWorkspace,
    Workspace,
    WorkspaceListResult,
    WorkspaceMutationResult,
    WorkspaceReadResult,
)
from cayu.workspaces.base import (
    _SYNC_BIND_SEAL_FILENAME,
    WorkspacePathExcludedError,
    WorkspaceRevisionMismatchError,
    matches_list_pattern,
)

backends = pytest.mark.parametrize("backend", ["sqlite", "postgres"])


def _files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _open_worker_for_target(
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    root: Path,
    session_id: str,
    target_dir: Path,
    *,
    workspace_id: str = "sandbox",
) -> Worker:
    monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})

    class _TargetWorker(Worker):
        def register_sandbox(self) -> None:
            self.target = target_dir
            environment = Environment(
                EnvironmentSpec(name="sync", execution_profile_identity=self.identity),
                workspace=LocalWorkspace(self.source, workspace_id="source"),
                binding=SyncBinding(
                    target_workspace=LocalWorkspace(target_dir, workspace_id=workspace_id),
                    staging_capacity=self.capacity,
                    source_conflict_policy=self.policy,
                ),
            )
            self.app.register_environment(environment, default=True)

    return _TargetWorker(location, root, session_id)


class _CustomMemoryWorkspace(Workspace):
    """Minimal third-party Workspace subclass without internal bind-seal support."""

    def __init__(self, workspace_id: str, key: tuple[object, ...], files: dict[str, bytes]) -> None:
        self.id = workspace_id
        self._key = key
        self.files = dict(files)

    @property
    def resource_key(self) -> tuple[object, ...]:
        return self._key

    @staticmethod
    def _rev(content: bytes) -> str:
        return "sha256:" + hashlib.sha256(content).hexdigest()

    async def read_bytes(
        self, path: str, *, offset: int = 0, max_bytes: int | None = None
    ) -> WorkspaceReadResult:
        if path not in self.files:
            raise FileNotFoundError(path)
        data = self.files[path]
        chunk = data[offset:] if max_bytes is None else data[offset : offset + max_bytes]
        complete = offset == 0 and len(chunk) == len(data)
        return WorkspaceReadResult(
            content=chunk,
            total_bytes=len(data),
            truncated=offset + len(chunk) < len(data),
            offset=offset,
            revision=self._rev(data) if complete else None,
            sha256=hashlib.sha256(data).hexdigest() if complete else None,
        )

    def bounded_read_limit(self, max_bytes: int) -> int:
        return max_bytes

    async def write_bytes(self, path: str, content: bytes) -> None:
        self.files[path] = content

    async def delete(self, path: str) -> None:
        self.files.pop(path, None)

    async def create_bytes(self, path: str, content: bytes) -> WorkspaceMutationResult:
        if path in self.files:
            raise FileExistsError(path)
        self.files[path] = content
        rev = self._rev(content)
        return WorkspaceMutationResult(
            operation="create",
            before_revision=None,
            after_revision=rev,
            after_sha256=hashlib.sha256(content).hexdigest(),
        )

    async def replace_bytes(
        self, path: str, content: bytes, *, expected_revision: str
    ) -> WorkspaceMutationResult:
        if path not in self.files:
            raise FileNotFoundError(path)
        before = self.files[path]
        if self._rev(before) != expected_revision:
            raise WorkspaceRevisionMismatchError(path)
        self.files[path] = content
        return WorkspaceMutationResult(
            operation="replace",
            before_revision=expected_revision,
            after_revision=self._rev(content),
            after_sha256=hashlib.sha256(content).hexdigest(),
        )

    async def delete_if_revision(
        self, path: str, *, expected_revision: str
    ) -> WorkspaceMutationResult:
        if path not in self.files:
            raise FileNotFoundError(path)
        before = self.files[path]
        if self._rev(before) != expected_revision:
            raise WorkspaceRevisionMismatchError(path)
        del self.files[path]
        return WorkspaceMutationResult(
            operation="delete",
            before_revision=expected_revision,
            after_revision=None,
            after_sha256=None,
        )

    async def list(self, pattern: str = "**/*", *, limit: int | None = None) -> WorkspaceListResult:
        matched = sorted(path for path in self.files if matches_list_pattern(path, pattern))
        if limit is not None and len(matched) > limit:
            return WorkspaceListResult(
                paths=tuple(matched[:limit]),
                truncated=True,
                total_count=len(matched),
            )
        return WorkspaceListResult(
            paths=tuple(matched),
            truncated=False,
            total_count=len(matched),
        )


@backends
def test_recovery_refuses_different_target_with_same_workspace_id_and_overlapping_files(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    location = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "sessions.sqlite")
    )
    source = tmp_path / "source"
    target_a = tmp_path / "target_a"
    target_b = tmp_path / "target_b"
    for directory in (source, target_a, target_b):
        directory.mkdir()
    (source / "kept.txt").write_text("kept")
    # target_b shares the same workspace_id and holds an overlapping file.
    (target_b / "kept.txt").write_text("kept")
    (tmp_path / "target").mkdir()
    session_id = f"distinct-target-{uuid.uuid4().hex}"

    async def scenario() -> None:
        first = _open_worker_for_target(monkeypatch, location, tmp_path, session_id, target_a)
        await first.interrupt_with_copy_back_owed()
        assert (target_a / "answer.txt").read_text() == "saved answer"
        assert (target_a / _SYNC_BIND_SEAL_FILENAME).is_file()

        # Recovery configured against target_b (same workspace_id="sandbox") must refuse,
        # leave source untouched, keep the marker owed, and never claim target_b.
        wrong = _open_worker_for_target(monkeypatch, location, tmp_path, session_id, target_b)
        with pytest.raises(RuntimeError, match="different target workspace"):
            await _recover(wrong)
        assert _files(source) == {"kept.txt": "kept"}
        assert MARKER in await wrong.store.load_checkpoint(session_id)
        await wrong.close()

        # Recovery against the original target_a saves turn 1's work, clears the marker,
        # and removes the bind seal after durable settlement.
        matching = _open_worker_for_target(monkeypatch, location, tmp_path, session_id, target_a)
        repaired = await _recover(matching)
        assert repaired.actions == (
            IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
        )
        assert repaired.status is SessionStatus.INTERRUPTED
        assert _files(source) == {"kept.txt": "kept", "answer.txt": "saved answer"}
        assert MARKER not in await matching.store.load_checkpoint(session_id)
        assert not (target_a / _SYNC_BIND_SEAL_FILENAME).exists()

        # Later edits in source survive when Process A drains its kept copy-back.
        (source / "answer.txt").write_text("edited since")
        (source / "later.txt").write_text("later")
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=20)
        assert _files(source) == {
            "kept.txt": "kept",
            "answer.txt": "edited since",
            "later.txt": "later",
        }
        assert not first.lifecycle._active_environment_setups
        assert (await first.close()).settled
        await matching.close()

    asyncio.run(scenario())


@backends
@pytest.mark.parametrize("restore_kind", ["no_seal", "older_seal"])
def test_recovery_refuses_in_place_older_snapshot_restore_with_partial_loss(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    restore_kind: str,
) -> None:
    location = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "sessions.sqlite")
    )
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "kept.txt").write_text("kept")
    (source / "recent.txt").write_text("recent")
    session_id = f"partial-restore-{restore_kind}-{uuid.uuid4().hex}"

    async def scenario() -> None:
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        first = Worker(location, tmp_path, session_id)
        await first.interrupt_with_copy_back_owed()

        # Simulate an in-place restore of the target from an older snapshot:
        # directory inode stays the same and kept.txt remains, while recent.txt
        # is missing and the bind seal is either absent or holds an older bind's token.
        for entry in list(target.iterdir()):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        (target / "kept.txt").write_text("kept")
        if restore_kind == "older_seal":
            (target / _SYNC_BIND_SEAL_FILENAME).write_text(
                "cayu-bind-seal:v1:older-snapshot-token\n", encoding="ascii"
            )

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second = Worker(location, tmp_path, session_id)
        result = await _recover(second)
        assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert _files(source) == {"kept.txt": "kept", "recent.txt": "recent"}
        assert MARKER in await second.store.load_checkpoint(session_id)

        await first.close()
        await second.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("wipe", ["recreate", "unlink_all", "delete_root"])
def test_live_worker_refuses_copy_back_when_target_is_emptied_externally(
    tmp_path: Path,
    wipe: str,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")
    (source_root / "other.txt").write_text("other")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="live-wiped")
        if wipe == "recreate":
            shutil.rmtree(target_root)
            target_root.mkdir()
        elif wipe == "delete_root":
            shutil.rmtree(target_root)
        else:
            for entry in list(target_root.iterdir()):
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
        expected = (
            "bind proof"
            if wipe == "delete_root"
            else "bind proof|has none of the .* files that were copied into it"
        )
        with pytest.raises(RuntimeError, match=expected):
            await binding.finalize(bound, outcome="completed")
        binding.abandon(bound)

    asyncio.run(scenario())
    assert _files(source_root) == {"kept.txt": "kept", "other.txt": "other"}


def test_live_worker_legitimately_deleting_all_files_still_succeeds(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")
    (source_root / "other.txt").write_text("other")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="live-delete-all")
        assert (target_root / _SYNC_BIND_SEAL_FILENAME).is_file()
        assert (await target.list("**/*")).paths == ("kept.txt", "other.txt")
        for path in (await target.list("**/*")).paths:
            await target.delete(path)
        snapshot = await binding.finalize(bound, outcome="completed")
        assert snapshot is not None
        assert snapshot.metadata["deleted_files"] == 2
        assert not (target_root / _SYNC_BIND_SEAL_FILENAME).exists()

    asyncio.run(scenario())
    assert _files(source_root) == {}


def test_runner_workspace_with_docker_exclusions_and_ephemeral_git_baseline(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "app.py").write_text("print('v1')\n")

    exclusions = (".cayu", ".git", ".runtime")
    source = LocalWorkspace(source_root, workspace_id="source", excluded_directory_names=exclusions)
    runner = LocalRunner(target_root)
    target = RunnerWorkspace(
        runner,
        cwd=None,
        workspace_id="docker-like-target",
        excluded_directory_names=exclusions,
    )
    binding = SyncBinding(
        target_workspace=target,
        delete_missing=True,
        source_conflict_policy="require_revision",
        max_file_bytes=4096,
        max_total_bytes=16384,
        preserve_git_modes=True,
    )

    async def scenario() -> None:
        bound = await binding.bind(source, runner, session_id="runner-coding")
        seal_path = target_root / _SYNC_BIND_SEAL_FILENAME
        assert seal_path.is_file()

        # Invisible to listing, git entries, content manifest, and rejected by direct reads/writes.
        assert (await target.list("**/*")).paths == ("app.py",)
        assert [entry.path for entry in (await target.list_git_entries(limit=100)).entries] == [
            "app.py"
        ]
        manifest = await target.capture_content_manifest(
            max_paths=100, max_file_bytes=4096, max_total_bytes=16384
        )
        assert [row[0] for row in manifest.entries] == ["app.py"]
        with pytest.raises(WorkspacePathExcludedError):
            await target.read_bytes(_SYNC_BIND_SEAL_FILENAME)
        with pytest.raises(WorkspacePathExcludedError):
            await target.delete(_SYNC_BIND_SEAL_FILENAME)

        # Ephemeral Git baseline (used by Docker/brokered coding) ignores the bind seal cleanly.
        await initialize_ephemeral_git_baseline(runner, cwd=str(target_root))
        status = await runner.exec_system(ExecCommand.process("git", "status", "--porcelain"))
        assert status.exit_code == 0 and status.stdout == ""
        await require_no_publishable_ignored_paths(runner, target, label="Runner coding")

        # Legitimate deletion of all workspace files succeeds while seal stays intact.
        await target.delete("app.py")
        snapshot = await binding.finalize(bound, outcome="completed")
        assert snapshot is not None
        assert snapshot.metadata["deleted_files"] == 1
        assert not seal_path.exists()

        # External wipe on a live runner workspace is refused and preserves source.
        (source_root / "app.py").write_text("print('v2')\n")
        second_bound = await binding.bind(source, runner, session_id="runner-wiped")
        assert seal_path.is_file()
        for entry in list(target_root.iterdir()):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        with pytest.raises(RuntimeError, match="has none of the .* files that were copied into it"):
            await binding.finalize(second_bound, outcome="completed")
        binding.abandon(second_bound)
        assert _files(source_root) == {"app.py": "print('v2')\n"}

    asyncio.run(scenario())


def test_partial_copy_back_failure_preserves_seal_until_retry_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="retry-seal")
        seal_path = target_root / _SYNC_BIND_SEAL_FILENAME
        assert seal_path.is_file()
        original_seal = seal_path.read_text(encoding="ascii")
        await target.write_bytes("edited.txt", b"new work")

        async def fail_write(_path: str, _content: bytes) -> None:
            raise OSError("temporary disk outage")

        with monkeypatch.context() as fault:
            fault.setattr(source, "write_bytes", fail_write)
            with pytest.raises(OSError, match="temporary disk outage"):
                await binding.finalize(bound, outcome="completed")

        # Seal must still be intact after the failed copy-back attempt.
        assert seal_path.is_file()
        assert seal_path.read_text(encoding="ascii") == original_seal

        # Retry succeeds and clears the seal after completion.
        snapshot = await binding.finalize(bound, outcome="completed")
        assert snapshot is not None
        assert not seal_path.exists()
        assert _files(source_root) == {"kept.txt": "kept", "edited.txt": "new work"}

    asyncio.run(scenario())


@backends
def test_crash_between_copy_back_and_marker_clear_keeps_seal_for_recovery(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    """Crash after copy-back commits to source but before clearing the checkpoint marker."""

    location = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "sessions.sqlite")
    )
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "kept.txt").write_text("kept")
    session_id = f"crash-between-writes-{uuid.uuid4().hex}"

    async def scenario() -> None:
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        first = Worker(location, tmp_path, session_id)
        await first.interrupt_with_copy_back_owed()

        # Simulate a process crash right before clear_completion_finalization writes to the store.
        async def crash_before_clear(**_kwargs: Any) -> None:
            raise ConnectionError("process lost before clearing marker")

        first.lifecycle.clear_completion_finalization = crash_before_clear
        first.let_copy_go()
        assert not await first.app.drain_environment_cleanups(timeout_s=5)

        # Copy-back already wrote to source, marker is still owed, and the bind seal MUST remain!
        assert _files(source) == {"kept.txt": "kept", "answer.txt": "saved answer"}
        assert MARKER in await first.store.load_checkpoint(session_id)
        assert (target / _SYNC_BIND_SEAL_FILENAME).is_file()

        # Recovery in a fresh process still sees the valid seal, settles the marker, and removes seal.
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second = Worker(location, tmp_path, session_id)
        result = await _recover(second)
        assert result.actions == (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,)
        assert MARKER not in await second.store.load_checkpoint(session_id)
        assert not (target / _SYNC_BIND_SEAL_FILENAME).exists()
        assert _files(source) == {"kept.txt": "kept", "answer.txt": "saved answer"}

        await first.close()
        await second.close()

    asyncio.run(scenario())


def test_conditional_seal_cleanup_preserves_a_newer_binds_seal(tmp_path: Path) -> None:
    target_root = tmp_path / "target"
    target_root.mkdir()
    target = LocalWorkspace(target_root, workspace_id="target")

    async def scenario() -> None:
        await target._write_sync_bind_seal("seal-turn-1")
        await target._write_sync_bind_seal("seal-turn-2")
        # Delayed cleanup from turn 1 must not delete turn 2's active seal.
        await target._clear_sync_bind_seal("seal-turn-1")
        assert await target._read_sync_bind_seal() == "seal-turn-2"
        # Matching cleanup from turn 2 removes it.
        await target._clear_sync_bind_seal("seal-turn-2")
        assert await target._read_sync_bind_seal() is None
        assert not (target_root / _SYNC_BIND_SEAL_FILENAME).exists()

    asyncio.run(scenario())


def test_custom_workspace_without_bind_seal_enforces_resource_key_and_fallback(
    tmp_path: Path,
) -> None:
    del tmp_path
    source = _CustomMemoryWorkspace("source", ("mem", "source"), {"kept.txt": b"kept"})
    target_a = _CustomMemoryWorkspace("sandbox", ("mem", "target-a"), {})
    target_b = _CustomMemoryWorkspace("sandbox", ("mem", "target-b"), {"kept.txt": b"kept"})

    async def scenario() -> None:
        first = SyncBinding(target_workspace=target_a, delete_missing=True)
        bound = await first.bind(source, None, session_id="custom-ws")
        await target_a.write_bytes("edited.txt", b"turn 1")
        saved = first._completion_finalization_recovery_state(bound)
        assert saved is not None
        assert saved["target_proof"]["seal"] is None
        assert saved["target_proof"]["resource_key_digest"] is not None
        first.abandon(bound)

        # Gap 2: different custom target with same workspace_id is refused via resource_key_digest.
        wrong = SyncBinding(target_workspace=target_b, delete_missing=True)
        with pytest.raises(RuntimeError, match="different target workspace"):
            await wrong._recover_completion_finalization(
                source,
                None,
                session_id="custom-ws",
                agent_name=None,
                environment_name=None,
                recovery_state=saved,
            )
        assert source.files == {"kept.txt": b"kept"}

        # Fallback: emptied custom target_a (no seal support) triggers _require_target_of_the_bind.
        saved_files = dict(target_a.files)
        target_a.files.clear()
        empty_recovery = SyncBinding(target_workspace=target_a, delete_missing=True)
        recovered_empty = await empty_recovery._recover_completion_finalization(
            source,
            None,
            session_id="custom-ws",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        with pytest.raises(RuntimeError, match="has none of the 1 files"):
            await empty_recovery.finalize(recovered_empty, outcome="completed")
        empty_recovery.abandon(recovered_empty)
        assert source.files == {"kept.txt": b"kept"}

        # Restoring target_a files allows recovery to succeed cleanly.
        target_a.files.update(saved_files)
        good_recovery = SyncBinding(target_workspace=target_a, delete_missing=True)
        recovered = await good_recovery._recover_completion_finalization(
            source,
            None,
            session_id="custom-ws",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        await good_recovery.finalize(recovered, outcome="completed")
        assert source.files == {"kept.txt": b"kept", "edited.txt": b"turn 1"}

    asyncio.run(scenario())


def test_legacy_marker_without_target_proof_recovers_cleanly(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")

    async def scenario() -> None:
        first = SyncBinding(target_workspace=target, delete_missing=True)
        bound = await first.bind(source, None, session_id="legacy")
        await target.write_bytes("added.txt", b"legacy edit")
        saved = first._completion_finalization_recovery_state(bound)
        assert saved is not None
        saved.pop("target_proof")
        first.abandon(bound)
        # Simulate an older version that never wrote a bind seal on disk.
        (target_root / _SYNC_BIND_SEAL_FILENAME).unlink()

        second = SyncBinding(target_workspace=target, delete_missing=True)
        recovered = await second._recover_completion_finalization(
            source,
            None,
            session_id="legacy",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        await second.finalize(recovered, outcome="completed")
        assert _files(source_root) == {"kept.txt": "kept", "added.txt": "legacy edit"}

    asyncio.run(scenario())


def _single_member_tar(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.mark.parametrize("workspace_kind", ["local", "runner"])
def test_bind_seal_path_variants_and_descendants_are_rejected_across_workspaces(
    tmp_path: Path,
    workspace_kind: str,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    workspace: Workspace = (
        LocalWorkspace(root, workspace_id="ws")
        if workspace_kind == "local"
        else RunnerWorkspace(LocalRunner(root), cwd=None, workspace_id="ws")
    )

    reserved_paths = (
        _SYNC_BIND_SEAL_FILENAME,
        f"./{_SYNC_BIND_SEAL_FILENAME}",
        f"{_SYNC_BIND_SEAL_FILENAME}.",
        _SYNC_BIND_SEAL_FILENAME.upper(),
        f"{_SYNC_BIND_SEAL_FILENAME}/child.txt",
        f"./{_SYNC_BIND_SEAL_FILENAME}/nested/child.txt",
    )

    async def scenario() -> None:
        await workspace._write_sync_bind_seal("live-token")
        for bad in reserved_paths:
            with pytest.raises((WorkspacePathExcludedError, ValueError)):
                await workspace.write_bytes(bad, b"forged")
            with pytest.raises((WorkspacePathExcludedError, ValueError)):
                await workspace.read_bytes(bad)
            with pytest.raises((WorkspacePathExcludedError, ValueError)):
                await workspace.delete(bad)
            with pytest.raises((WorkspacePathExcludedError, ValueError)):
                await workspace.create_bytes(bad, b"forged")

        if isinstance(workspace, RunnerWorkspace):
            for tar_name in (
                _SYNC_BIND_SEAL_FILENAME,
                f"./{_SYNC_BIND_SEAL_FILENAME}",
                f"{_SYNC_BIND_SEAL_FILENAME}/child.txt",
                f"./{_SYNC_BIND_SEAL_FILENAME}/child.txt",
            ):
                with pytest.raises(ValueError):
                    await workspace.write_tar_bytes(_single_member_tar(tar_name, b"forged"))

        # Original seal stays intact and non-root paths with the same filename still work.
        assert await workspace._read_sync_bind_seal() == "live-token"
        await workspace.write_bytes(f"sub/{_SYNC_BIND_SEAL_FILENAME}", b"user-file")
        assert (
            await workspace.read_bytes(f"sub/{_SYNC_BIND_SEAL_FILENAME}")
        ).content == b"user-file"

    asyncio.run(scenario())


def test_release_shared_allocation_keeps_seal_when_remove_record_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.environments import test_durable_shared_allocations as shared

    from cayu.environments.shared_allocations import SharedAllocationReleaseMode
    from cayu.runtime._shared_allocation_records import DisposalHold

    class _KeepDirBinding(shared._SandboxBinding):
        """SyncBinding that leaves its target directory in place so record removal is tested."""

        async def finalize(self, bound: Any, *, outcome: Any = None, metadata: Any = None) -> Any:
            snapshot = await SyncBinding.finalize(self, bound, outcome=outcome, metadata=metadata)
            self._sandboxes.finalizations.append(outcome)
            return snapshot

    class _KeepDirFactory(shared._ReconnectingFactory):
        async def create(self, request: Any) -> Any:
            result = await super().create(request)
            result.environment.binding.__class__ = _KeepDirBinding
            return result

    world = shared._World(tmp_path, factory_type=_KeepDirFactory)

    async def scenario() -> None:
        app1 = await shared._crash_after_plan(world, "run-1")

        records_before = (await shared._records(app1, "run-1"))["records"]
        (rec,) = records_before.values()
        allocation_id = rec["allocation_session_id"]
        sandbox_dir = world.sandboxes.path(rec["reconnect_metadata"]["sandbox"])
        assert (sandbox_dir / _SYNC_BIND_SEAL_FILENAME).is_file()

        # Simulate a second process releasing the recorded shared allocation by hand,
        # where durable record removal fails right after SyncBinding.finalize succeeds.
        app2 = world.app(shared._call("solve"), shared._done())
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        original_remove = DisposalHold.remove_record
        failed_record: list[tuple[Any, Any]] = []

        async def fail_first_remove(self: DisposalHold, records: Any) -> None:
            if not failed_record:
                failed_record.append((self.record, records))
                raise ConnectionError("store lost before removing allocation record")
            await original_remove(self, records)

        monkeypatch.setattr(DisposalHold, "remove_record", fail_first_remove)
        with pytest.raises(ConnectionError, match="store lost before removing allocation record"):
            await app2.release_shared_allocation(
                allocation_id,
                mode=SharedAllocationReleaseMode.COPY_BACK,
                force=True,
            )

        # Record is still present and the bind seal MUST still be intact for retry.
        assert (await shared._records(app2, "run-1"))["records"]
        assert (sandbox_dir / _SYNC_BIND_SEAL_FILENAME).is_file()

        # Once the failed attempt's disposal lease lapses, retry succeeds,
        # removes the durable record, and then removes the bind seal.
        held_record, held_records = failed_record[0]
        await held_records.drop_release(held_record)
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        released = await app2.release_shared_allocation(
            allocation_id,
            mode=SharedAllocationReleaseMode.COPY_BACK,
            force=True,
        )
        assert released.mode is SharedAllocationReleaseMode.COPY_BACK
        assert await shared._records(app2, "run-1") == {}
        assert not (sandbox_dir / _SYNC_BIND_SEAL_FILENAME).exists()
        assert (world.source / "plan.md").is_file()
        await world.close()

    asyncio.run(scenario())


def test_shared_allocation_forget_record_failure_keeps_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.environments import test_durable_shared_allocations as shared

    from cayu.runtime._shared_allocation_records import SharedAllocationRecords

    class _KeepDirBinding(shared._SandboxBinding):
        async def finalize(self, bound: Any, *, outcome: Any = None, metadata: Any = None) -> Any:
            snapshot = await SyncBinding.finalize(self, bound, outcome=outcome, metadata=metadata)
            self._sandboxes.finalizations.append(outcome)
            return snapshot

    class _KeepDirFactory(shared._ReconnectingFactory):
        async def create(self, request: Any) -> Any:
            result = await super().create(request)
            result.environment.binding.__class__ = _KeepDirBinding
            return result

    world = shared._World(tmp_path, factory_type=_KeepDirFactory)

    async def scenario() -> None:
        app = world.app(
            shared._call("write_plan"),
            shared._done(),
            shared._call("solve"),
            shared._done(),
        )
        original_remove = SharedAllocationRecords.remove

        async def fail_remove(self: Any, *args: Any, **kwargs: Any) -> None:
            raise ConnectionError("store unavailable during forget_record")

        monkeypatch.setattr(SharedAllocationRecords, "remove", fail_remove)
        events = [event async for event in shared._PlanThenSolve(app).run("run-forget-fail")]
        assert events[-1].type.value == "workflow.completed"
        records_after = (await shared._records(app, "run-forget-fail"))["records"]
        (rec,) = records_after.values()
        sandbox_dir = world.sandboxes.path(rec["reconnect_metadata"]["sandbox"])
        # Because _records.remove failed, the durable record stayed and the bind seal must stay too.
        assert (sandbox_dir / _SYNC_BIND_SEAL_FILENAME).is_file()
        monkeypatch.setattr(SharedAllocationRecords, "remove", original_remove)
        await world.close()

    asyncio.run(scenario())


def test_externally_settled_owner_discards_deferred_seal_cleanup_without_running(
    tmp_path: Path,
) -> None:
    from cayu.runtime._copy_back_claim import CopyBackClaim
    from cayu.runtime._workspace_claims import WorkspaceClaims
    from cayu.storage.sqlite import SQLiteSessionStore

    async def scenario() -> None:
        store = SQLiteSessionStore(str(tmp_path / "claims.sqlite"))
        try:
            claims = WorkspaceClaims(store)
            ran = False

            async def stale_cleanup() -> None:
                nonlocal ran
                ran = True

            claims.defer_after_settlement("sess-1", stale_cleanup)
            settled_owner = SimpleNamespace(
                copy_back_claim=CopyBackClaim(recorded=True, settled=True),
                pending_completion_marker_clear=None,
                cleanup_requires_finalize_retry=False,
            )
            await claims.let_go("sess-1", owner=settled_owner)
            assert not ran
            assert "sess-1" not in claims._post_settlement_cleanups
        finally:
            await store.close()

    asyncio.run(scenario())


def test_deferred_wrapper_finalize_retains_seal_for_retry_then_clears_on_retirement(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="wrapper-defer")
        seal_path = target_root / _SYNC_BIND_SEAL_FILENAME
        assert seal_path.is_file()

        # Mid-session copy-back keeps the seal and does not mark it pending cleanup.
        await target.write_bytes("mid.txt", b"mid")
        await binding._copy_back_while_bound(bound, outcome="completed")
        assert seal_path.is_file()
        await binding._clear_deferred_target_seal(bound)
        assert seal_path.is_file()

        # Wrapper terminal finalize defers release: seal remains for retry until clean retirement.
        await target.write_bytes("final.txt", b"final")
        binding._defer_finalize_release(bound)
        await binding.finalize(bound, outcome="completed")
        assert seal_path.is_file()
        # A retry before wrapper retirement still verifies the seal cleanly.
        await binding.finalize(bound, outcome="completed")
        assert seal_path.is_file()

        # Wrapper clean retirement removes the seal and abandons inner state.
        await binding._clear_deferred_target_seal(bound)
        assert binding.abandon(bound)
        assert not seal_path.exists()
        assert _files(source_root) == {"kept.txt": "kept", "mid.txt": "mid", "final.txt": "final"}

    asyncio.run(scenario())


def test_non_runtime_error_during_target_proof_still_honors_concurrent_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.environments._copy_back_attempt import CopyBackSettled
    from cayu.environments._copy_back_guard import CopyBackGuard, copy_back_guard

    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="settled-oserror")
        calls = 0

        async def check_owed() -> None:
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise CopyBackSettled("settled concurrently")

        async def fail_seal_read() -> str | None:
            raise OSError("target closed by newer worker")

        monkeypatch.setattr(target, "_read_sync_bind_seal", fail_seal_read)
        token = copy_back_guard.set(CopyBackGuard(check_owed))
        try:
            result = await binding.finalize(bound, outcome="completed")
        finally:
            copy_back_guard.reset(token)
        assert result is None
        assert calls == 2
        assert _files(source_root) == {"kept.txt": "kept"}

    asyncio.run(scenario())


def test_unix_socket_at_bind_seal_returns_none_instead_of_enxio() -> None:
    from cayu.environments._sync_target_proof import verify_sync_target_proof

    with tempfile.TemporaryDirectory(prefix="cayu-sock-") as short_dir:
        base = Path(short_dir)
        source_root = base / "src"
        target_root = base / "tgt"
        source_root.mkdir()
        target_root.mkdir()
        (source_root / "kept.txt").write_text("kept")

        source = LocalWorkspace(source_root, workspace_id="source")
        target = LocalWorkspace(target_root, workspace_id="target")
        binding = SyncBinding(target_workspace=target, delete_missing=True)

        async def scenario() -> None:
            bound = await binding.bind(source, None, session_id="socket-seal")
            (state,) = binding._states.values()
            assert state.target_proof is not None
            seal_path = target_root / _SYNC_BIND_SEAL_FILENAME
            seal_path.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.bind(str(seal_path))
                assert await target._read_sync_bind_seal() is None
                await target._clear_sync_bind_seal("any-token")
                # Recovery still hard-refuses a non-regular bind seal as missing.
                with pytest.raises(RuntimeError, match="the bind seal is missing"):
                    await verify_sync_target_proof(
                        target, state.target_resource_key, state.target_proof, recovered=True
                    )
                # Live finalize with an emptied target refuses via the copied-file check.
                (target_root / "kept.txt").unlink()
                with pytest.raises(
                    RuntimeError, match="has none of the .* files that were copied into it"
                ):
                    await binding.finalize(bound, outcome="completed")
                binding.abandon(bound)
            finally:
                sock.close()
            assert _files(source_root) == {"kept.txt": "kept"}

        asyncio.run(scenario())


def test_live_runner_workspace_git_clean_fdx_deleting_seal_still_copies_back(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "app.py").write_text("print('v1')\n")

    source = LocalWorkspace(source_root, workspace_id="source")
    runner = LocalRunner(target_root)
    target = RunnerWorkspace(
        runner,
        cwd=None,
        workspace_id="sandbox",
        excluded_directory_names=(".git", ".cayu"),
    )
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, runner, session_id="live-git-clean")
        seal_path = target_root / _SYNC_BIND_SEAL_FILENAME
        assert seal_path.is_file()

        await initialize_ephemeral_git_baseline(runner, cwd=str(target_root))
        await target.write_bytes("new.py", b"print('new')\n")

        # git clean -fdx removes ignored dotfiles including .cayu-bind-seal while preserving new.py.
        cleaned = await runner.exec_system(
            ExecCommand.process("git", "clean", "-fdx", "-e", "new.py")
        )
        assert cleaned.exit_code == 0
        assert not seal_path.exists()

        # Live non-recovered finalize falls back to copied-file verification and succeeds.
        snapshot = await binding.finalize(bound, outcome="completed")
        assert snapshot is not None
        assert _files(source_root) == {"app.py": "print('v1')\n", "new.py": "print('new')\n"}

    asyncio.run(scenario())


def test_live_finalize_still_refuses_when_bind_seal_belongs_to_another_bind(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="live-wrong-seal")
        await target.write_bytes("edit.txt", b"should not copy back")
        (target_root / _SYNC_BIND_SEAL_FILENAME).write_text(
            "cayu-bind-seal:v1:another-bind-token\n", encoding="ascii"
        )
        # Even though copied-in kept.txt still exists, a mismatched seal is always hard-refused.
        with pytest.raises(RuntimeError, match="the bind seal belongs to another bind"):
            await binding.finalize(bound, outcome="completed")
        binding.abandon(bound)
        assert _files(source_root) == {"kept.txt": "kept"}

    asyncio.run(scenario())


def test_recovered_finalize_still_hard_refuses_missing_seal_when_copied_files_remain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="recovered-missing-seal")
        recovered_state = binding._completion_finalization_recovery_state(bound)
        assert recovered_state is not None
        binding.abandon(bound)

        # Remove only the bind seal while leaving every copied-in file intact.
        (target_root / _SYNC_BIND_SEAL_FILENAME).unlink()
        (target_root / "extra.txt").write_text("from pre-bind copy")

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        recovered_binding = SyncBinding(target_workspace=target, delete_missing=True)
        recovered_bound = await recovered_binding._recover_completion_finalization(
            source,
            None,
            session_id="recovered-missing-seal",
            agent_name=None,
            environment_name=None,
            recovery_state=recovered_state,
        )
        with pytest.raises(RuntimeError, match="the bind seal is missing"):
            await recovered_binding.finalize(recovered_bound, outcome="interrupted")
        recovered_binding.abandon(recovered_bound)
        assert _files(source_root) == {"kept.txt": "kept"}

    asyncio.run(scenario())


def test_live_worker_refuses_in_place_older_snapshot_restore_with_partial_loss(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "kept.txt").write_text("kept")
    (source_root / "recent.txt").write_text("recent")

    source = LocalWorkspace(source_root, workspace_id="source")
    target = LocalWorkspace(target_root, workspace_id="target")
    binding = SyncBinding(target_workspace=target, delete_missing=True)

    async def scenario() -> None:
        bound = await binding.bind(source, None, session_id="live-partial-restore")
        assert (target_root / _SYNC_BIND_SEAL_FILENAME).is_file()

        # Simulate an in-place restore from an older pre-bind snapshot: directory inode
        # stays the same and kept.txt remains, while recent.txt and the bind seal are gone.
        (target_root / _SYNC_BIND_SEAL_FILENAME).unlink()
        (target_root / "recent.txt").unlink()

        with pytest.raises(RuntimeError, match=r"the bind seal is missing.*recent\.txt"):
            await binding.finalize(bound, outcome="completed")
        binding.abandon(bound)
        assert _files(source_root) == {"kept.txt": "kept", "recent.txt": "recent"}

    asyncio.run(scenario())


def test_runner_bind_seal_clear_serialized_against_concurrent_write(tmp_path: Path) -> None:
    from cayu.workspaces._mutations import workspace_path_lock
    from cayu.workspaces.base import _format_sync_bind_seal

    target_root = tmp_path / "target"
    target_root.mkdir()
    runner = LocalRunner(target_root)
    target = RunnerWorkspace(runner, cwd=None, workspace_id="sandbox")

    async def scenario() -> None:
        await target._write_sync_bind_seal("old-token")
        assert await target._read_sync_bind_seal() == "old-token"

        # Hold the shared workspace path lock while starting clear("old-token"), then
        # replace the seal with "new-token" before releasing the lock. Because clear and
        # write serialize on the same flock, the stale clear must never unlink "new-token".
        with workspace_path_lock(target_root, _SYNC_BIND_SEAL_FILENAME):
            clear_task = asyncio.create_task(target._clear_sync_bind_seal("old-token"))
            await asyncio.sleep(0.15)
            assert not clear_task.done()
            (target_root / _SYNC_BIND_SEAL_FILENAME).write_bytes(
                _format_sync_bind_seal("new-token")
            )
        await clear_task
        assert await target._read_sync_bind_seal() == "new-token"

    asyncio.run(scenario())
