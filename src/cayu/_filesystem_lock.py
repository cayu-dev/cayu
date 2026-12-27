from __future__ import annotations

import errno
import hashlib
import os
import tempfile
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

_RETAINED_LOCK_DESCRIPTORS: list[int] = []


@contextmanager
def cooperative_path_lock(
    root: Path,
    relative_path: str,
    *,
    lock_directory_name: str | None = None,
    lock_directory: Path | None = None,
    shared: bool = False,
    blocking: bool = True,
    retain_on_exit: Callable[[], bool] | None = None,
    remove_on_release: bool = False,
) -> Iterator[None]:
    """Serialize cooperative processes addressing one root-relative path.

    Each lock is an empty file under the temporary directory. With
    ``remove_on_release`` the holder deletes that file before it unlocks, so
    lock names that grow with data don't pile up. Deletion is safe only when
    every acquirer of that ``lock_directory_name`` passes the option: after
    locking, each one checks that its descriptor is still the file at the lock
    path and starts over when a releasing holder deleted it in between. Shared
    locks can't take the option, because no shared holder knows whether it is
    the last one. A retained lock keeps its file. On Windows an open file can't
    be deleted, so the option changes nothing there.

    With ``lock_directory`` in place of ``lock_directory_name`` the lock files
    are in that folder and named by the path alone. Processes that share the
    folder then exclude each other even when their temporary directories or the
    device numbers of ``root`` differ, as in two containers with one volume.
    Some container sandboxes and network disks don't share these locks.
    That folder has to exist: made here, it could appear in a place that was
    moved or deleted meanwhile.
    """

    if (lock_directory is None) == (lock_directory_name is None):
        raise ValueError("Pass either lock_directory_name or lock_directory.")
    if remove_on_release and shared:
        raise ValueError("A shared lock cannot remove its lock file on release.")
    remove = remove_on_release and os.name != "nt"
    normalized_path = unicodedata.normalize(
        "NFC",
        relative_path.replace("\\", "/"),
    ).casefold()
    if lock_directory is None:
        assert lock_directory_name is not None
        root_info = root.stat()
        identity = f"{root_info.st_dev}:{root_info.st_ino}\0{normalized_path}"
        lock_root = Path(tempfile.gettempdir()) / lock_directory_name
        lock_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        identity = normalized_path
        lock_root = lock_directory
    key = hashlib.sha256(identity.encode()).hexdigest()
    lock_path = lock_root / key
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    operation_error: BaseException | None = None
    cleanup_errors: list[BaseException] = []
    try:
        try:
            if os.name == "nt":
                import msvcrt

                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                os.lseek(descriptor, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(descriptor, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    if not blocking and error.errno in {errno.EACCES, errno.EAGAIN}:
                        raise BlockingIOError(
                            error.errno, "Filesystem lock is already owned."
                        ) from None
                    raise
            else:
                import fcntl

                operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                if not blocking:
                    operation |= fcntl.LOCK_NB
                fcntl.flock(descriptor, operation)
                # Each pass means another holder deleted the file this
                # descriptor locked, which ends that holder's turn, so the
                # loop needs no bound: it only repeats while others progress.
                while remove and not _descriptor_is_path(descriptor, lock_path):
                    stale = descriptor
                    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                    os.close(stale)
                    fcntl.flock(descriptor, operation)
            acquired = True
            yield
        except BaseException as error:
            # Leave the except block before lock cleanup so a cleanup exception
            # does not acquire the primary error as an implicit context edge.
            operation_error = error
    finally:
        retained = acquired and retain_on_exit is not None and retain_on_exit()
        if retained:
            _RETAINED_LOCK_DESCRIPTORS.append(descriptor)
        elif acquired:
            if remove:
                try:
                    # Delete while still holding the lock; a process waiting on
                    # this file finds it gone once it gets the lock and starts over.
                    if _descriptor_is_path(descriptor, lock_path):
                        os.unlink(lock_path)
                except OSError:
                    # A file that could not be deleted is still the file at the
                    # path, so the next acquirer locks it as before; a leftover
                    # file must not fail work that succeeded.
                    pass
                except BaseException as error:
                    if error.__cause__ is None and error.__context__ is operation_error:
                        error.__context__ = None
                    cleanup_errors.append(error)
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            except BaseException as error:
                if error.__cause__ is None and error.__context__ is operation_error:
                    error.__context__ = None
                cleanup_errors.append(error)
        if not retained:
            try:
                # Closing the descriptor is the final lock-release mechanism and
                # must run even when explicit unlock or acquisition failed.
                os.close(descriptor)
            except BaseException as error:
                if error.__cause__ is None and error.__context__ is operation_error:
                    error.__context__ = None
                cleanup_errors.append(error)

    if operation_error is not None:
        if cleanup_errors:
            previous_evidence = operation_error.__cause__
            if (
                previous_evidence is None
                and operation_error.__context__ is not None
                and not operation_error.__suppress_context__
            ):
                previous_evidence = operation_error.__context__
            evidence = [
                *(() if previous_evidence is None else (previous_evidence,)),
                *cleanup_errors,
            ]
            cause = (
                evidence[0]
                if len(evidence) == 1
                else BaseExceptionGroup(
                    "Filesystem lock operation and cleanup failures.",
                    evidence,
                )
            )
            raise operation_error from cause
        raise operation_error
    if len(cleanup_errors) == 1:
        raise cleanup_errors[0]
    if cleanup_errors:
        primary_cleanup_error, *later_cleanup_errors = cleanup_errors
        cause = (
            later_cleanup_errors[0]
            if len(later_cleanup_errors) == 1
            else BaseExceptionGroup(
                "Additional filesystem lock cleanup failures.",
                later_cleanup_errors,
            )
        )
        raise primary_cleanup_error from cause


def _descriptor_is_path(descriptor: int, path: Path) -> bool:
    opened = os.fstat(descriptor)
    try:
        current = os.stat(path)
    except FileNotFoundError:
        return False
    return (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino)
