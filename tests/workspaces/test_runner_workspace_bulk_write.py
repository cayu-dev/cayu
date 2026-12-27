"""What a bulk write into a runner's workspace does to a file that is already there."""

from __future__ import annotations

import asyncio
import io
import sys
import tarfile
from pathlib import Path

import pytest

from cayu.runners import LocalRunner
from cayu.workspaces import RunnerWorkspace
from cayu.workspaces._mutations import workspace_path_lock


def _archive(mode: int | None = None) -> tuple[io.BytesIO, int]:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        member = tarfile.TarInfo("f.txt")
        member.size = 4
        if mode is not None:
            member.mode, member.uname = mode, "cayu.git-mode.v1"
        tar.addfile(member, io.BytesIO(b"run\n"))
    size = archive.tell()
    archive.seek(0)
    return archive, size


def test_it_waits_for_the_file_somebody_holds(tmp_path: Path) -> None:
    """A conditional delete holds a file from its comparison on."""

    (tmp_path / "f.txt").write_text("given\n")
    archive, size = _archive()

    async def run() -> None:
        workspace = RunnerWorkspace(LocalRunner(tmp_path), cwd=None, workspace_id="source")
        with workspace_path_lock(tmp_path, "f.txt"):
            write = asyncio.create_task(workspace.write_tar_stream(archive, archive_bytes=size))
            done, _ = await asyncio.wait({write}, timeout=2)
            assert not done and (tmp_path / "f.txt").read_text() == "given\n"
        await write
        assert (tmp_path / "f.txt").read_text() == "run\n"

    asyncio.run(run())


@pytest.mark.parametrize(("mode", "refused"), [(0o755, True), (0o644, False), (None, False)])
def test_a_mode_it_cant_set_leaves_the_file_as_it_was(
    tmp_path: Path, mode: int | None, refused: bool
) -> None:
    root, python = tmp_path / "root", tmp_path / "python"
    root.mkdir()
    (root / "f.txt").write_text("given\n")
    (root / "f.txt").chmod(0o644)
    # Only a file's owner may set its mode. Another user can't be had here, so nobody may.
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
    workspace = RunnerWorkspace(
        LocalRunner(root), cwd=None, workspace_id="source", python_executable=str(python)
    )
    archive, size = _archive(mode)

    if refused:
        with pytest.raises(RuntimeError, match="not permitted"):
            asyncio.run(workspace.write_tar_stream(archive, archive_bytes=size))
    else:
        asyncio.run(workspace.write_tar_stream(archive, archive_bytes=size))

    assert (root / "f.txt").read_text() == ("given\n" if refused else "run\n")
