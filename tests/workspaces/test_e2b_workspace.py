from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest
from guard_harness import make_local_guard_exec, run_guard_locally

from cayu.runners import E2BRunner, ExecCommand, ExecResult
from cayu.tools.base import ToolContext
from cayu.tools.files import MAX_READ_LIMIT_BYTES, EditFileTool, WriteFileTool
from cayu.tools.patches import ApplyPatchTool
from cayu.workspaces import (
    DEFAULT_E2B_WORKSPACE_LIST_DEPTH,
    E2BWorkspace,
    WorkspaceContentTransferError,
)
from cayu.workspaces._guest_guard import GUEST_PYTHON


class FakeFileType(Enum):
    FILE = "file"
    DIR = "dir"


@dataclass
class FakeEntry:
    path: str
    type: str | FakeFileType
    size: int = 0
    symlink_target: str | None = None


class FakeE2BFs:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.dirs = {"/", "/home", "/home/user", "/home/user/workspace"}
        self.symlinks: dict[str, str] = {}
        self.fail_list_paths: set[str] = set()
        self.fail_info_paths: set[str] = set()
        self.list_calls: list[tuple[str, int | None, dict[str, Any]]] = []

    async def get_info(self, path: str, **kwargs: Any) -> FakeEntry:
        if path in self.fail_info_paths:
            raise RuntimeError("stat failed")
        if path in self.symlinks:
            return FakeEntry(
                path=path,
                type=FakeFileType.FILE,
                size=0,
                symlink_target=self.symlinks[path],
            )
        if path in self.files:
            return FakeEntry(path=path, type=FakeFileType.FILE, size=len(self.files[path]))
        if path in self.dirs:
            return FakeEntry(path=path, type=FakeFileType.DIR, size=0)
        raise FileNotFoundError(path)

    async def list(
        self,
        path: str,
        *,
        depth: int | None,
        **kwargs: Any,
    ) -> Sequence[FakeEntry]:
        self.list_calls.append((path, depth, dict(kwargs)))
        if path in self.fail_list_paths:
            raise RuntimeError("list failed")
        entries: list[FakeEntry] = []
        prefix = path.rstrip("/") + "/"

        def within_depth(candidate: str) -> bool:
            if not candidate.startswith(prefix) or depth is None:
                return candidate.startswith(prefix)
            relative = candidate[len(prefix) :]
            return len(tuple(part for part in relative.split("/") if part)) <= depth

        for directory in self.dirs:
            if directory != path and within_depth(directory):
                entries.append(FakeEntry(path=directory, type=FakeFileType.DIR))
        for file_path, content in self.files.items():
            if within_depth(file_path):
                entries.append(FakeEntry(path=file_path, type=FakeFileType.FILE, size=len(content)))
        for link_path, target in self.symlinks.items():
            if within_depth(link_path):
                entries.append(
                    FakeEntry(
                        path=link_path,
                        type=FakeFileType.FILE,
                        symlink_target=target,
                    )
                )
        return entries


class FakeSandbox:
    def __init__(self, fs: FakeE2BFs) -> None:
        self.sandbox_id = "e2b_workspace"
        self.files = fs


def _workspace(root: str | None = None) -> tuple[E2BWorkspace, FakeE2BFs]:
    fs = FakeE2BFs()
    runner = E2BRunner(FakeSandbox(fs), e2b_module=object())
    kwargs: dict[str, Any] = {}
    if root is not None:
        kwargs["root"] = root
    return (
        E2BWorkspace(
            runner,
            workspace_id="e2b-workspace",
            user="sandbox-user",
            request_timeout_s=5,
            **kwargs,
        ),
        fs,
    )


def _runner_with_capability_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[E2BRunner, list[type[Any]]]:
    runner = E2BRunner(FakeSandbox(FakeE2BFs()), e2b_module=object())
    capability_calls: list[type[Any]] = []
    original = runner.workspace_capability

    def tracked_workspace_capability(capability_type: type[Any]) -> Any:
        capability_calls.append(capability_type)
        return original(capability_type)

    monkeypatch.setattr(runner, "workspace_capability", tracked_workspace_capability)
    return runner, capability_calls


@pytest.mark.parametrize("request_timeout_s", [float("nan"), float("inf"), float("-inf")])
def test_e2b_workspace_rejects_nonfinite_timeout_before_capability_lookup(
    request_timeout_s: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, capability_calls = _runner_with_capability_probe(monkeypatch)

    with pytest.raises(ValueError, match="request_timeout_s"):
        E2BWorkspace(runner, request_timeout_s=request_timeout_s)

    assert capability_calls == []


@pytest.mark.parametrize(
    ("request_timeout_s", "expected"),
    [(None, None), (1, 1.0), (1.25, 1.25)],
)
def test_e2b_workspace_accepts_optional_finite_positive_timeout(
    request_timeout_s: float | None,
    expected: float | None,
) -> None:
    runner = E2BRunner(FakeSandbox(FakeE2BFs()), e2b_module=object())

    workspace = E2BWorkspace(runner, request_timeout_s=request_timeout_s)

    assert workspace.request_timeout_s == expected


@pytest.mark.parametrize(
    ("request_timeout_s", "error_type"),
    [(0, ValueError), (-1, ValueError), (True, TypeError), ("1", TypeError), (object(), TypeError)],
)
def test_e2b_workspace_retains_fail_closed_timeout_types(
    request_timeout_s: object,
    error_type: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, capability_calls = _runner_with_capability_probe(monkeypatch)

    with pytest.raises(error_type, match="request_timeout_s"):
        E2BWorkspace(runner, request_timeout_s=cast("Any", request_timeout_s))

    assert capability_calls == []


def _replace_runner_exec(workspace: E2BWorkspace, func: Any) -> None:
    runner = cast("Any", workspace._control_plane_runner())
    runner.exec = func


def _guard_workspace(
    tmp_path: Path,
    *,
    umask: int = -1,
) -> tuple[E2BWorkspace, Any]:
    """Workspace rooted at tmp_path whose exec runs the real guard locally."""

    workspace, _ = _workspace(root=str(tmp_path))
    fake_exec = make_local_guard_exec(umask=umask)
    _replace_runner_exec(workspace, fake_exec)
    return workspace, fake_exec


def test_e2b_workspace_reads_and_writes_through_guest_guard(tmp_path: Path) -> None:
    workspace, fake_exec = _guard_workspace(tmp_path)

    asyncio.run(workspace.write_bytes("notes/a.txt", b"abcdef"))
    read_result = asyncio.run(workspace.read_bytes("notes/a.txt", max_bytes=3))

    assert (tmp_path / "notes" / "a.txt").read_bytes() == b"abcdef"
    assert read_result.content == b"abc"
    assert read_result.total_bytes == 6
    assert read_result.truncated is True
    assert all(command.argv[0] == GUEST_PYTHON for command in fake_exec.calls)


def test_e2b_workspace_write_refuses_content_that_was_cut_in_transit(tmp_path: Path) -> None:
    workspace, _ = _workspace(root=str(tmp_path))

    async def cut_exec(command: ExecCommand, *, stdin: str, **kwargs: Any) -> ExecResult:
        return run_guard_locally(command, stdin[:-400])

    _replace_runner_exec(workspace, cut_exec)
    (tmp_path / "a.txt").write_bytes(b"before")

    with pytest.raises(WorkspaceContentTransferError):
        asyncio.run(workspace.write_bytes("a.txt", b"x" * 900))

    assert (tmp_path / "a.txt").read_bytes() == b"before"


def _tool_context_cutting_content(root: Path, *cut_paths: str) -> ToolContext:
    workspace, _ = _workspace(root=str(root))

    async def cut_exec(
        command: ExecCommand, *, stdin: str | None = None, **kwargs: Any
    ) -> ExecResult:
        assert command.argv is not None and stdin is not None
        mode, _, rel_path = command.argv[3:6]
        if mode in {"create", "replace"} and rel_path in cut_paths:
            stdin = stdin[:-4]
        return run_guard_locally(command, stdin)

    _replace_runner_exec(workspace, cut_exec)
    return ToolContext(session_id="session", workspace_id=workspace.id, workspace=workspace)


def _revision(content: bytes) -> str:
    return "sha256:" + sha256(content).hexdigest()


@pytest.mark.parametrize("operation", ["create", "overwrite", "edit"])
def test_file_tools_refuse_content_that_was_cut_in_transit(tmp_path: Path, operation: str) -> None:
    before = b"before\n"
    if operation != "create":
        (tmp_path / "a.txt").write_bytes(before)
    args: dict[str, Any] = {"path": "a.txt"}
    if operation != "create":
        args["expected_revision"] = _revision(before)
    if operation == "edit":
        args["edits"] = [{"old_text": "before", "new_text": "after"}]
    else:
        args |= {"mode": operation, "content": "after\n"}
    tool = EditFileTool() if operation == "edit" else WriteFileTool()

    result = asyncio.run(tool.run(_tool_context_cutting_content(tmp_path, "a.txt"), args))

    verb = "Edit" if operation == "edit" else "Write"
    assert result.is_error is True
    assert result.content == (
        f"{verb} refused: the content for a.txt did not reach the workspace intact. "
        "Nothing was changed; the same call can be retried."
    )
    assert result.structured == {
        "path": "a.txt",
        "reason": "content_transfer_failed",
        "mutated": False,
    }
    if operation == "create":
        assert list(tmp_path.iterdir()) == []
    else:
        assert (tmp_path / "a.txt").read_bytes() == before


@pytest.mark.parametrize(
    ("cut_path", "outcome", "statuses"),
    [
        ("a.txt", "failed", ["failed", "not_started"]),
        ("b.txt", "partial", ["applied", "failed"]),
    ],
)
def test_apply_patch_reports_what_was_applied_when_content_is_cut(
    tmp_path: Path, cut_path: str, outcome: str, statuses: list[str]
) -> None:
    before = b"before\n"
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_bytes(before)

    result = asyncio.run(
        ApplyPatchTool().run(
            _tool_context_cutting_content(tmp_path, cut_path),
            {
                "operations": [
                    {
                        "type": "update",
                        "path": name,
                        "expected_revision": _revision(before),
                        "edits": [{"old_text": "before", "new_text": "after"}],
                    }
                    for name in ("a.txt", "b.txt")
                ]
            },
        )
    )

    assert result.is_error is True
    assert result.structured is not None
    assert result.structured["outcome"] == outcome
    assert [operation["status"] for operation in result.structured["operations"]] == statuses
    assert (tmp_path / "a.txt").read_bytes() == (b"after\n" if outcome == "partial" else before)
    assert (tmp_path / "b.txt").read_bytes() == before


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX umask")
def test_e2b_workspace_preserves_conservative_create_modes(tmp_path: Path) -> None:
    workspace, _ = _guard_workspace(tmp_path, umask=0o000)

    asyncio.run(workspace.write_bytes("notes/nested/a.txt", b"content"))

    assert (tmp_path / "notes").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "notes" / "nested").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "notes" / "nested" / "a.txt").stat().st_mode & 0o777 == 0o644


def test_e2b_workspace_read_missing_file_raises_not_found(tmp_path: Path) -> None:
    workspace, _ = _guard_workspace(tmp_path)

    with pytest.raises(FileNotFoundError, match="not found"):
        asyncio.run(workspace.read_bytes("missing.txt"))


def test_e2b_workspace_read_rejects_directory(tmp_path: Path) -> None:
    workspace, _ = _guard_workspace(tmp_path)
    (tmp_path / "notes").mkdir()

    with pytest.raises(FileNotFoundError, match="not found"):
        asyncio.run(workspace.read_bytes("notes"))


def test_e2b_workspace_deletes_files_through_guest_guard(tmp_path: Path) -> None:
    workspace, _ = _guard_workspace(tmp_path)
    target = tmp_path / "notes" / "a.txt"
    target.parent.mkdir()
    target.write_bytes(b"abcdef")

    asyncio.run(workspace.delete("notes/a.txt"))
    asyncio.run(workspace.delete("notes/a.txt"))  # missing file is a no-op

    assert not target.exists()


def test_e2b_workspace_default_read_limit_admits_tool_read_ceiling(tmp_path: Path) -> None:
    workspace, _ = _guard_workspace(tmp_path)

    assert workspace.bounded_read_limit(MAX_READ_LIMIT_BYTES) == MAX_READ_LIMIT_BYTES


def test_e2b_workspace_uses_default_read_limit(tmp_path: Path) -> None:
    workspace, _ = _guard_workspace(tmp_path)
    workspace.default_read_limit_bytes = 4
    (tmp_path / "a.txt").write_bytes(b"abcdef")

    read_result = asyncio.run(workspace.read_bytes("a.txt"))

    assert workspace.bounded_read_limit(10) == 4
    assert workspace.bounded_read_limit(2) == 2
    assert read_result.content == b"abcd"
    assert read_result.total_bytes == 6
    assert read_result.truncated is True


def test_e2b_workspace_list_uses_native_fs_and_default_bounds() -> None:
    workspace, fs = _workspace()
    workspace.default_list_limit = 1
    fs.files["/home/user/workspace/a.txt"] = b"abcdef"
    fs.files["/home/user/workspace/b.txt"] = b""

    list_result = asyncio.run(workspace.list("*.txt"))

    assert len(list_result.paths) == 1
    assert list_result.total_count == 2
    assert list_result.truncated is True
    assert fs.list_calls[-1] == (
        "/home/user/workspace",
        DEFAULT_E2B_WORKSPACE_LIST_DEPTH,
        {"user": "sandbox-user", "request_timeout": 5.0},
    )


def test_e2b_workspace_list_pattern_is_anchored() -> None:
    workspace, fs = _workspace()
    fs.files["/home/user/workspace/root.txt"] = b"root"
    fs.files["/home/user/workspace/notes/a.txt"] = b"nested"
    fs.dirs.add("/home/user/workspace/notes")

    top_level = asyncio.run(workspace.list("*.txt"))
    recursive = asyncio.run(workspace.list("**/*.txt"))

    assert top_level.paths == ("root.txt",)
    assert top_level.total_count == 1
    assert top_level.truncated is False
    assert recursive.paths == ("notes/a.txt", "root.txt")
    assert recursive.total_count == 2
    assert recursive.truncated is False


def test_e2b_workspace_lists_former_guarded_staging_names() -> None:
    workspace, fs = _workspace()
    fs.files["/home/user/workspace/visible.txt"] = b"visible"
    fs.files["/home/user/workspace/.cayu-write-123-" + ("a" * 32)] = b"partial"
    fs.files["/home/user/workspace/.cayu-write-not-internal"] = b"user"

    result = asyncio.run(workspace.list("**/*"))

    assert result.paths == (
        ".cayu-write-123-" + ("a" * 32),
        ".cayu-write-not-internal",
        "visible.txt",
    )
    assert result.total_count == 3


def test_e2b_workspace_list_marks_depth_boundary_incomplete() -> None:
    workspace, fs = _workspace()
    workspace.default_list_depth = 2
    fs.dirs.update(
        {
            "/home/user/workspace/level-one",
            "/home/user/workspace/level-one/level-two",
        }
    )
    fs.files["/home/user/workspace/z-visible.txt"] = b"visible"
    fs.files["/home/user/workspace/a-visible.txt"] = b"visible"
    fs.files["/home/user/workspace/level-one/level-two/hidden.txt"] = b"hidden"

    result = asyncio.run(workspace.list("**/*.txt", limit=1))

    assert result.paths == ("a-visible.txt",)
    assert result.total_count is None
    assert result.truncated is True


def test_e2b_workspace_rejects_path_and_pattern_escape() -> None:
    workspace, _ = _workspace()

    with pytest.raises(ValueError, match="relative"):
        asyncio.run(workspace.read_bytes("/home/user/workspace/file.txt"))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.write_bytes("../outside.txt", b"no"))

    with pytest.raises(ValueError, match="pattern"):
        asyncio.run(workspace.list("../*"))

    with pytest.raises(ValueError, match="absolute"):
        E2BWorkspace(workspace._control_plane_runner(), root="workspace")


def test_e2b_workspace_rejects_symlink_component_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "passwd").write_bytes(b"secret")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "link").symlink_to(outside)
    workspace, _ = _guard_workspace(root)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.read_bytes("link/passwd"))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.write_bytes("link/passwd", b"overwrite"))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.delete("link/passwd"))

    assert (outside / "passwd").read_bytes() == b"secret"


def test_e2b_workspace_rejects_symlink_leaf(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"secret")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "out").symlink_to(outside)
    workspace, _ = _guard_workspace(root)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.read_bytes("out"))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.write_bytes("out", b"overwrite"))

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.delete("out"))

    assert outside.read_bytes() == b"secret"
    assert (root / "out").is_symlink()


def test_e2b_workspace_rejects_symlink_leaf_inside_workspace(tmp_path: Path) -> None:
    (tmp_path / "target.txt").write_bytes(b"keep")
    os.symlink(tmp_path / "target.txt", tmp_path / "link")
    workspace, _ = _guard_workspace(tmp_path)

    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(workspace.write_bytes("link", b"overwrite"))

    assert (tmp_path / "target.txt").read_bytes() == b"keep"


def test_e2b_workspace_rejects_deleting_directory(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    workspace, _ = _guard_workspace(tmp_path)

    with pytest.raises(IsADirectoryError, match="not a file"):
        asyncio.run(workspace.delete("notes"))

    assert (tmp_path / "notes").is_dir()


def test_e2b_workspace_skips_symlinks_when_listing() -> None:
    workspace, fs = _workspace()
    fs.files["/home/user/workspace/a.txt"] = b"a"
    fs.symlinks["/home/user/workspace/link.txt"] = "/etc/passwd"

    result = asyncio.run(workspace.list("*.txt"))

    assert result.paths == ("a.txt",)


def test_e2b_workspace_surfaces_operational_failures() -> None:
    workspace, fs = _workspace()
    fs.fail_list_paths.add("/home/user/workspace")

    with pytest.raises(RuntimeError, match="Failed to list"):
        asyncio.run(workspace.list("**/*"))

    async def failing_exec(command: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(exit_code=1, stderr="disk exploded")

    _replace_runner_exec(workspace, failing_exec)
    with pytest.raises(RuntimeError, match="Failed to write.*disk exploded"):
        asyncio.run(workspace.write_bytes("a.txt", b"no"))


def test_e2b_workspace_surfaces_missing_guest_python() -> None:
    workspace, _ = _workspace()

    async def missing_python_exec(command: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(exit_code=127, stderr="python3: command not found")

    _replace_runner_exec(workspace, missing_python_exec)
    with pytest.raises(RuntimeError, match="python3 is required inside the guest"):
        asyncio.run(workspace.read_bytes("a.txt"))


def test_e2b_workspace_rejects_truncated_guard_output() -> None:
    workspace, _ = _workspace()

    async def truncated_exec(command: Any, **kwargs: Any) -> ExecResult:
        return ExecResult(exit_code=0, stdout="ok 6\nabc", stdout_truncated=True)

    _replace_runner_exec(workspace, truncated_exec)
    with pytest.raises(RuntimeError, match="truncated"):
        asyncio.run(workspace.read_bytes("a.txt"))


def test_e2b_workspace_rejects_closed_runner() -> None:
    workspace, _ = _workspace()
    workspace._control_plane_runner()._closed = True

    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(workspace.list("**/*"))

    with pytest.raises(RuntimeError, match="closed"):
        asyncio.run(workspace.read_bytes("a.txt"))
