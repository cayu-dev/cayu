"""A zombie thread-group leader does not mean its worker threads have stopped."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from cayu.runners.docker import _DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT

_WORKER = """
import ctypes, threading, time
started = threading.Event()
def work():
    started.set()
    while True:
        time.sleep(.01)
threading.Thread(target=work).start()
started.wait()
# pthread_exit exits only the calling thread, not this process's other thread.
ctypes.CDLL(None).pthread_exit(None)
"""

# Only PID 1, a synthetic Docker sleep keepalive, the target and this fence are
# visible. All signals are restricted to the real test-owned worker process.
_SCOPED_PROC = """
import builtins, io, os, sys
worker = int(sys.argv[1])
original_open = builtins.open
original_listdir = os.listdir
original_kill = os.kill
fake = {
    '/proc/1/stat': '1 (docker-init) S 0 ' + '0 ' * 48,
    '/proc/1/cmdline': b'/sbin/docker-init\\0--\\0sleep\\0infinity\\0',
    '/proc/7/stat': '7 (sleep) S 1 ' + '0 ' * 48,
    '/proc/7/cmdline': b'sleep\\0infinity\\0',
}
def proc_open(path, *args, **kwargs):
    if path in fake:
        value = fake[path]
        mode = args[0] if args else kwargs.get('mode', 'r')
        if 'b' in mode:
            return io.BytesIO(value if isinstance(value, bytes) else value.encode())
        return io.StringIO(value.decode() if isinstance(value, bytes) else value)
    return original_open(path, *args, **kwargs)
def proc_listdir(path):
    if path == '/proc':
        return ['1', '7', str(worker), str(os.getpid())]
    return original_listdir(path)
def kill(pid, signum):
    assert pid == worker, (pid, signum)
    return original_kill(pid, signum)
builtins.open = proc_open
os.listdir = proc_listdir
os.kill = kill
exec(sys.argv[2])
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs and pthread_exit")
def test_cutover_fence_stops_workers_whose_main_thread_has_exited() -> None:
    worker = subprocess.Popen([sys.executable, "-I", "-S", "-c", _WORKER])
    try:
        stat = Path(f"/proc/{worker.pid}/stat")
        deadline = time.monotonic() + 5
        while True:
            state = stat.read_text().rsplit(")", 1)[1].split()[0]
            if state == "Z":
                break
            assert time.monotonic() < deadline, "Worker did not enter leader-zombie state."
            time.sleep(0.01)
        assert worker.poll() is None
        tasks = Path(f"/proc/{worker.pid}/task")
        assert len(list(tasks.iterdir())) >= 2

        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                _SCOPED_PROC,
                str(worker.pid),
                _DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert completed.returncode == 0, completed.stderr
        live_threads = []
        if tasks.exists():
            for task in tasks.iterdir():
                try:
                    state = (task / "stat").read_text().rsplit(")", 1)[1].split()[0]
                except FileNotFoundError:
                    continue
                if state not in {"Z", "X"}:
                    live_threads.append(int(task.name))
        assert not live_threads, (
            f"Fence reported success while worker threads {live_threads} are still alive"
        )
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=5)
