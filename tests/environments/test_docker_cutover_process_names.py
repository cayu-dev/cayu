"""Exercise the actual Docker cutover fence against a controlled procfs view."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from cayu.runners.docker import _DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT


def test_cutover_fence_accepts_a_process_name_containing_spaces(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    for pid, name, parent, command in (
        (1, "docker-init", 0, b"/sbin/docker-init\0--\0sleep\0infinity\0"),
        (7, "sleep", 1, b"sleep\0infinity\0"),
        (40, "worker pool", 1, b"python3\0worker.py\0"),
    ):
        entry = proc / str(pid)
        entry.mkdir(parents=True)
        # Linux stat field 2 is parenthesized, not whitespace-delimited.
        (entry / "stat").write_text(
            f"{pid} ({name}) S {parent} " + "0 " * 48 + "\n", encoding="utf-8"
        )
        (entry / "cmdline").write_bytes(command)

    # Keep all process discovery and signals inside the synthetic namespace.
    prelude = f"""
import os, shutil
PROC = {str(proc)!r}
os.getpid = lambda: 500
os.getppid = lambda: 0
def kill(pid, signum):
    assert pid == 40, (pid, signum)
    shutil.rmtree(PROC + '/' + str(pid))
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
    assert not (proc / "40").exists(), "The detached worker must be terminated."
    assert (proc / "7").exists(), "The container keepalive must survive cutover."
