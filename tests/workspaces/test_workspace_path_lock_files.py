import functools
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

import pytest

from cayu.workspaces._guest_guard import GUEST_DESCRIPTOR_GUARD_SOURCE
from cayu.workspaces._mutations import workspace_path_lock

pytestmark = pytest.mark.skipif(os.name == "nt", reason="The guest guard runs on POSIX guests.")


@pytest.fixture
def lock_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    monkeypatch.setenv("TMPDIR", str(temporary))
    return temporary / "cayu-workspace-locks"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.fixture
def guest_lock(root: Path) -> Iterator[Callable[[str], AbstractContextManager[None]]]:
    namespace: dict[str, Any] = {}
    exec(GUEST_DESCRIPTOR_GUARD_SOURCE, namespace)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield functools.partial(namespace["workspace_path_lock"], root_fd)
    finally:
        os.close(root_fd)


def test_host_path_lock_deletes_its_file_on_release(root: Path, lock_directory: Path) -> None:
    with workspace_path_lock(root, "notes/a.txt"):
        assert len(list(lock_directory.iterdir())) == 1
    assert list(lock_directory.iterdir()) == []


def test_guest_path_lock_shares_the_host_file_and_deletes_it(
    root: Path,
    lock_directory: Path,
    guest_lock: Callable[[str], AbstractContextManager[None]],
) -> None:
    with workspace_path_lock(root, "notes/a.txt"):
        (host_file,) = lock_directory.iterdir()
    with guest_lock("notes/a.txt"):
        assert list(lock_directory.iterdir()) == [host_file]
    assert list(lock_directory.iterdir()) == []


def test_guest_lock_stays_in_a_full_temporary_directory(
    root: Path,
    lock_directory: Path,
    guest_lock: Callable[[str], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What tempfile picks when its write probe finds every temporary directory full.
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    with guest_lock("notes/a.txt"):
        assert len(list(lock_directory.iterdir())) == 1
        assert list(root.iterdir()) == []


def test_guest_path_lock_on_a_deleted_file_starts_over(
    lock_directory: Path,
    guest_lock: Callable[[str], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    real_flock = fcntl.flock
    deleted: list[int] = []

    def flock_after_a_holder_deleted_the_file(descriptor: int, operation: int) -> None:
        # Play a holder that released and deleted the file after this process
        # opened it and before its lock was granted.
        if not deleted and not operation & fcntl.LOCK_UN:
            (path,) = lock_directory.iterdir()
            os.unlink(path)
            deleted.append(descriptor)
        real_flock(descriptor, operation)

    monkeypatch.setattr(fcntl, "flock", flock_after_a_holder_deleted_the_file)
    with guest_lock("notes/a.txt"):
        assert deleted
        (lock_file,) = lock_directory.iterdir()
        # The guest holds the file now at the path, so a host acquirer can't.
        descriptor = os.open(lock_file, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                real_flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(descriptor)
    assert list(lock_directory.iterdir()) == []


def test_guest_lock_file_that_cannot_be_deleted_does_not_fail_the_work(
    root: Path,
    lock_directory: Path,
    guest_lock: Callable[[str], AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(path: object) -> None:
        raise PermissionError("unlink refused")

    with monkeypatch.context() as patched:
        patched.setattr(os, "unlink", refuse)
        with guest_lock("notes/a.txt"):
            pass
    assert len(list(lock_directory.iterdir())) == 1
    with workspace_path_lock(root, "notes/a.txt"):
        pass
    assert list(lock_directory.iterdir()) == []


_CRITICAL_SECTION = """
        # O_EXCL fails if another process is inside the lock at the same time.
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        os.unlink(marker)
"""

_HOST_CONTENDER = (
    """
import os, sys
from pathlib import Path
from cayu.workspaces._mutations import workspace_path_lock

root, marker, cycles = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
print("ready", flush=True)
for _ in range(cycles):
    with workspace_path_lock(root, "notes/a.txt"):
"""
    + _CRITICAL_SECTION
    + """
print("done", flush=True)
"""
)

# The guest runs the guard source alone; it imports nothing from the package.
_GUEST_CONTENDER = (
    GUEST_DESCRIPTOR_GUARD_SOURCE
    + """
root_fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY)
marker, cycles = sys.argv[2], int(sys.argv[3])
print("ready", flush=True)
for _ in range(cycles):
    with workspace_path_lock(root_fd, "notes/a.txt"):
"""
    + _CRITICAL_SECTION
    + """
print("done", flush=True)
"""
)


def test_host_and_guest_holders_stay_exclusive_across_deletes(
    tmp_path: Path, root: Path, lock_directory: Path
) -> None:
    marker = tmp_path / "inside"
    environment = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "TMPDIR": str(lock_directory.parent),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    commands = [
        [sys.executable, "-c", _HOST_CONTENDER],
        [sys.executable, "-I", "-c", _GUEST_CONTENDER],
    ] * 2
    contenders = []
    try:
        # Hold the lock until every contender is about to queue on it, so they
        # all start contending at once.
        with workspace_path_lock(root, "notes/a.txt"):
            for command in commands:
                contenders.append(
                    subprocess.Popen(
                        [*command, str(root), str(marker), "200"],
                        env={**environment, "PYTHONPATH": os.pathsep.join(sys.path)},
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )
            for contender in contenders:
                assert contender.stdout is not None
                assert contender.stdout.readline() == "ready\n"
        results = [contender.communicate(timeout=120) for contender in contenders]
    finally:
        for contender in contenders:
            if contender.poll() is None:
                contender.kill()
                contender.wait()
    assert [contender.returncode for contender in contenders] == [0] * 4, results
    assert [stdout for stdout, _ in results] == ["done\n"] * 4
    assert list(lock_directory.iterdir()) == []
