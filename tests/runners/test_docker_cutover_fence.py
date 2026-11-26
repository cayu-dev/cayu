"""Run the Docker cutover fence with synthetic process states."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from cayu.runners.docker import _DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT


@pytest.mark.parametrize("name", [b"worker pool", b"worker ) Z", b"work\t(\n) pool", b"worker\xc3"])
def test_cutover_fence_recognizes_zombies_with_complex_names(tmp_path: Path, name: bytes) -> None:
    proc = tmp_path / "proc"
    for pid, comm, state, command in (
        (7, b"sleep", "S", b"sleep\0infinity\0"),
        (40, name, "S", b"python3\0worker.py\0"),
        (41, name, "Z", b""),
    ):
        entry = proc / str(pid)
        (entry / "task" / str(pid)).mkdir(parents=True)
        (entry / "stat").write_bytes(
            f"{pid} (".encode() + comm + f") {state} 1 ".encode() + b"0 " * 48
        )
        (entry / "cmdline").write_bytes(command)

    prelude = f"""
import os
from pathlib import Path
PROC = Path({str(proc)!r})
os.getpid = lambda: 500
os.getppid = lambda: 0
def kill(pid, signum):
    assert pid == 40, (pid, signum)
    path = PROC / str(pid) / "stat"
    path.write_bytes(path.read_bytes().rsplit(b")", 1)[0] + b") Z 1 " + b"0 " * 48)
os.kill = kill
"""
    program = _DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT.replace('"/proc"', repr(str(proc))).replace(
        'f"/proc/', 'f"' + str(proc) + "/"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", prelude + program],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert completed.returncode == 0, completed.stderr
    assert (proc / "40" / "stat").read_bytes().rsplit(b")", 1)[1].split()[0] == b"Z"
    assert (proc / "7" / "stat").read_bytes().rsplit(b")", 1)[1].split()[0] == b"S"
