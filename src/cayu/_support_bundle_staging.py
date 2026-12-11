"""Naming and cleanup of the staging file a support bundle is published through.

Doctor's reconciliation child imports this module before its deadline-bounded
cleanup runs, so it imports only the standard library. Validating and writing
an archive needs the report models and stays in `cayu.support_bundles`.
"""

from __future__ import annotations

import os
import re
import secrets
import stat
from pathlib import Path, PurePosixPath, PureWindowsPath


def support_bundle_staging_name(path: str | os.PathLike[str]) -> str:
    """Return one opaque publication name for an owning supervisor."""

    destination = Path(path)
    if not destination.name or destination.name in {".", ".."}:
        raise ValueError("support bundle output must name a file.")
    return f".{destination.name}.cayu-doctor-{secrets.token_hex(12)}.tmp"


def _validated_staging_name(value: str, *, destination_name: str) -> str:
    prefix = f".{destination_name}.cayu-doctor-"
    token = value[len(prefix) : -len(".tmp")] if type(value) is str else ""
    if (
        type(value) is not str
        or not value.startswith(prefix)
        or not value.endswith(".tmp")
        or re.fullmatch(r"[0-9a-f]{24}", token) is None
        or PurePosixPath(value).name != value
        or PureWindowsPath(value).name != value
    ):
        raise ValueError("support bundle staging name is invalid.")
    return value


def _open_parent_directory_posix(parent: Path) -> int:
    no_follow = getattr(os, "O_NOFOLLOW", None)
    directory = getattr(os, "O_DIRECTORY", None)
    if no_follow is None or directory is None:
        raise OSError("secure support bundle directory traversal is unavailable.")
    resolved_parent = parent.resolve(strict=True)
    flags = os.O_RDONLY | directory | getattr(os, "O_CLOEXEC", 0) | no_follow
    directory_fd = os.open(resolved_parent.anchor, flags)
    try:
        for part in resolved_parent.parts[1:]:
            child_fd = os.open(part, flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child_fd
        return directory_fd
    except BaseException:
        os.close(directory_fd)
        raise


def cleanup_support_bundle_staging(
    path: str | os.PathLike[str],
    temporary_name: str,
) -> None:
    """Remove one supervisor-owned staging leaf after failed publication."""

    destination = Path(path)
    absolute = destination.absolute()
    if not absolute.name or absolute.name in {".", ".."}:
        raise OSError("support bundle output must name a file.")
    temporary_name = _validated_staging_name(
        temporary_name,
        destination_name=absolute.name,
    )
    parent = absolute.parent
    if os.name == "posix":
        directory_fd = _open_parent_directory_posix(parent)
        try:
            try:
                evidence = os.stat(
                    temporary_name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                return
            if stat.S_ISLNK(evidence.st_mode) or not stat.S_ISREG(evidence.st_mode):
                raise OSError("support bundle staging leaf changed before cleanup.")
            os.unlink(temporary_name, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
        return
    if os.name == "nt":
        from cayu.cli import _guarded_tree_publication as guarded_publication

        parent_identity = guarded_publication._capture_parent(parent)
        with guarded_publication._pinned_parent(
            parent,
            expected=parent_identity,
        ) as guard:
            guard.assert_unchanged()
            temporary = parent / temporary_name
            try:
                _validate_existing_windows_leaf(temporary)
                temporary.unlink()
            except FileNotFoundError:
                return
            guard.assert_unchanged()
        return
    raise OSError("secure support bundle staging cleanup is unavailable.")


def _validate_existing_windows_leaf(path: Path) -> None:
    from cayu.cli import _guarded_tree_publication as guarded_publication

    try:
        evidence = os.lstat(path)
    except FileNotFoundError:
        return
    if (
        stat.S_ISLNK(evidence.st_mode)
        or guarded_publication._is_windows_reparse_point(evidence)
        or not stat.S_ISREG(evidence.st_mode)
    ):
        raise OSError("support bundle output must be a regular file or absent.")
