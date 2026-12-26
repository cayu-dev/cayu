import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from cayu import _filesystem_lock as lock_module
from cayu._filesystem_lock import cooperative_path_lock


def test_nonblocking_contention_preserves_owner_and_releases_descriptor(tmp_path: Path) -> None:
    def lock():
        return cooperative_path_lock(
            tmp_path,
            "allocation",
            lock_directory_name="cayu-test-allocation-locks",
            blocking=False,
        )

    with lock():
        for _ in range(3):
            with pytest.raises(BlockingIOError), lock():
                raise AssertionError("Contender entered another owner's lock")
    with lock():
        pass


_POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="Windows keeps lock files.")


@pytest.fixture
def lock_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    return temporary / "cayu-test-removable-locks"


def _lock(
    root: Path,
    *,
    shared: bool = False,
    blocking: bool = True,
    retain_on_exit: Callable[[], bool] | None = None,
    remove_on_release: bool = False,
):
    return cooperative_path_lock(
        root,
        "object",
        lock_directory_name="cayu-test-removable-locks",
        shared=shared,
        blocking=blocking,
        retain_on_exit=retain_on_exit,
        remove_on_release=remove_on_release,
    )


def test_default_lock_keeps_its_file(tmp_path: Path, lock_directory: Path) -> None:
    with _lock(tmp_path):
        pass
    assert len(list(lock_directory.iterdir())) == 1


@_POSIX_ONLY
def test_removing_lock_deletes_its_file_on_release(tmp_path: Path, lock_directory: Path) -> None:
    with _lock(tmp_path, remove_on_release=True):
        assert len(list(lock_directory.iterdir())) == 1
    assert list(lock_directory.iterdir()) == []
    with _lock(tmp_path, remove_on_release=True):
        pass
    assert list(lock_directory.iterdir()) == []


@_POSIX_ONLY
def test_a_lock_file_that_cannot_be_deleted_does_not_fail_the_work(
    tmp_path: Path, lock_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: object) -> None:
        raise PermissionError("unlink refused")

    with monkeypatch.context() as patched:
        patched.setattr(os, "unlink", refuse)
        with _lock(tmp_path, remove_on_release=True):
            pass
    assert len(list(lock_directory.iterdir())) == 1
    with _lock(tmp_path, remove_on_release=True, blocking=False):
        pass
    assert list(lock_directory.iterdir()) == []


def test_removing_lock_refuses_shared_mode(tmp_path: Path, lock_directory: Path) -> None:
    with (
        pytest.raises(ValueError, match="shared"),
        _lock(tmp_path, shared=True, remove_on_release=True),
    ):
        raise AssertionError("A shared lock entered with removal")
    assert not lock_directory.exists()


@_POSIX_ONLY
def test_retained_removing_lock_keeps_its_file(
    tmp_path: Path, lock_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lock_module, "_RETAINED_LOCK_DESCRIPTORS", [])
    with _lock(tmp_path, remove_on_release=True, retain_on_exit=lambda: True):
        pass
    (retained,) = lock_module._RETAINED_LOCK_DESCRIPTORS
    try:
        assert len(list(lock_directory.iterdir())) == 1
        with (
            pytest.raises(BlockingIOError),
            _lock(tmp_path, remove_on_release=True, blocking=False),
        ):
            raise AssertionError("Contender entered a retained lock")
    finally:
        os.close(retained)


@_POSIX_ONLY
def test_removing_lock_contention_raises_without_waiting(
    tmp_path: Path, lock_directory: Path
) -> None:
    with _lock(tmp_path, remove_on_release=True):
        for _ in range(3):
            with (
                pytest.raises(BlockingIOError),
                _lock(tmp_path, remove_on_release=True, blocking=False),
            ):
                raise AssertionError("Contender entered another owner's lock")
        assert len(list(lock_directory.iterdir())) == 1
    assert list(lock_directory.iterdir()) == []


@_POSIX_ONLY
@pytest.mark.parametrize("blocking", [True, False])
def test_lock_on_a_deleted_file_starts_over(
    tmp_path: Path, lock_directory: Path, monkeypatch: pytest.MonkeyPatch, blocking: bool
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
    with _lock(tmp_path, remove_on_release=True, blocking=blocking):
        assert deleted
        assert len(list(lock_directory.iterdir())) == 1
        with (
            pytest.raises(BlockingIOError),
            _lock(tmp_path, remove_on_release=True, blocking=False),
        ):
            raise AssertionError("Contender entered beside a holder of a deleted file")
    assert list(lock_directory.iterdir()) == []


_CONTENDER = """
import os, sys
from pathlib import Path
from cayu._filesystem_lock import cooperative_path_lock

root, marker, cycles = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
print("ready", flush=True)
for _ in range(cycles):
    with cooperative_path_lock(
        root, "object", lock_directory_name="cayu-test-removable-locks", remove_on_release=True
    ):
        # O_EXCL fails if another process is inside the lock at the same time.
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        os.unlink(marker)
print("done", flush=True)
"""


@_POSIX_ONLY
def test_removing_lock_keeps_processes_exclusive(tmp_path: Path, lock_directory: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    marker = tmp_path / "inside"
    environment = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "TMPDIR": str(lock_directory.parent),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    contenders = []
    try:
        # Hold the lock until every contender is about to queue on it, so they
        # all start contending at once.
        with cooperative_path_lock(
            root, "object", lock_directory_name="cayu-test-removable-locks", remove_on_release=True
        ):
            for _ in range(4):
                contenders.append(
                    subprocess.Popen(
                        [sys.executable, "-c", _CONTENDER, str(root), str(marker), "200"],
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )
            for contender in contenders:
                assert contender.stdout is not None
                assert contender.stdout.readline() == "ready\n"
        results = [contender.communicate(timeout=60) for contender in contenders]
    finally:
        for contender in contenders:
            if contender.poll() is None:
                contender.kill()
                contender.wait()
    assert [contender.returncode for contender in contenders] == [0] * 4, results
    assert [stdout for stdout, _ in results] == ["done\n"] * 4
    assert list(lock_directory.iterdir()) == []


def _shared_lock(root: Path, lock_directory: Path):
    return cooperative_path_lock(
        root, "object", lock_directory=lock_directory, blocking=False, remove_on_release=True
    )


def test_lock_directory_excludes_whatever_the_temporary_directory_and_root_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One volume in two containers: other temporary directory, other device numbers.
    roots = [tmp_path / "one", tmp_path / "two"]
    locks = tmp_path / "locks"
    with pytest.raises(FileNotFoundError), _shared_lock(tmp_path, locks):
        raise AssertionError("Entered with a lock folder that doesn't exist")
    for folder in (*roots, locks):
        folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(roots[0]))
    with _shared_lock(roots[0], locks):
        monkeypatch.setattr(tempfile, "tempdir", str(roots[1]))
        with pytest.raises(BlockingIOError), _shared_lock(roots[1], locks):
            raise AssertionError("Contender entered another owner's lock")
        assert len(list(locks.iterdir())) == 1
    with _shared_lock(roots[1], locks):
        pass
    assert [list(root.iterdir()) for root in roots] == [[], []]


@pytest.mark.parametrize("both", [True, False])
def test_lock_needs_exactly_one_place_for_its_files(tmp_path: Path, both: bool) -> None:
    with (
        pytest.raises(ValueError, match="either"),
        cooperative_path_lock(
            tmp_path,
            "object",
            lock_directory_name="cayu-test-locks" if both else None,
            lock_directory=tmp_path / "locks" if both else None,
        ),
    ):
        raise AssertionError("Entered without one lock location")
