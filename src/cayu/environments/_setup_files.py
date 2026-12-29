"""Host files staged into a sandbox working directory before setup commands run."""

from __future__ import annotations

import asyncio
import hashlib
import os
import posixpath
import stat
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from cayu._validation import canonical_durable_json_bytes, require_durable_text
from cayu.runners.base import Runner

__all__ = [
    "setup_files_entries_sha256",
    "setup_files_sha256",
    "stage_setup_files",
    "validate_setup_file_path",
    "validate_setup_files",
    "validate_setup_files_bytes",
]


def _has_windows_drive(path: str) -> bool:
    return len(path) >= 2 and path[1] == ":" and path[0].isascii() and path[0].isalpha()


def validate_setup_file_path(path: object) -> str:
    """Validate and normalize one relative POSIX file path for setup staging."""

    if type(path) is not str:
        raise TypeError("setup_files keys must be relative path strings.")
    value = require_durable_text(path, "setup_files path")
    if not value or not value.strip():
        raise ValueError("setup_files path must be nonblank.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("setup_files path must not contain control characters.")
    if "\\" in value:
        raise ValueError(f"setup_files path must use POSIX '/' separators: {value!r}")
    if posixpath.isabs(value) or _has_windows_drive(value):
        raise ValueError(f"setup_files path must be relative: {value!r}")
    if value.endswith("/") or value.endswith("/."):
        raise ValueError(f"setup_files path must name a file, not a directory: {value!r}")
    parts = tuple(part for part in value.split("/") if part)
    if ".." in parts:
        raise ValueError(f"setup_files path must not escape the working directory: {value!r}")
    normalized = posixpath.normpath(value)
    if normalized in {"", "."} or not normalized.strip():
        raise ValueError(f"setup_files path must name a file: {value!r}")
    if posixpath.isabs(normalized) or _has_windows_drive(normalized):
        raise ValueError(f"setup_files path must be relative: {value!r}")
    if normalized == ".." or normalized.startswith("../"):
        raise ValueError(f"setup_files path must not escape the working directory: {value!r}")
    if any(not segment or not segment.strip() for segment in normalized.split("/")):
        raise ValueError(f"setup_files path must not contain blank segments: {value!r}")
    return normalized


def _reject_path_prefix_collisions(sorted_paths: tuple[str, ...]) -> None:
    for index, earlier in enumerate(sorted_paths):
        prefix = earlier + "/"
        for later in sorted_paths[index + 1 :]:
            if later.startswith(prefix):
                raise ValueError(
                    f"setup_files path {earlier!r} conflicts with parent directory of {later!r}."
                )
            if not later.startswith(earlier):
                break


def _read_host_setup_file(path: Path, rel_path: str) -> bytes:
    if not path.exists():
        raise FileNotFoundError(f"setup_files host file for {rel_path!r} does not exist: {path}")
    if not path.is_file():
        raise ValueError(
            f"setup_files host path for {rel_path!r} must be an existing regular file: {path}"
        )
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(
                f"setup_files host path for {rel_path!r} must be an existing regular file: {path}"
            )
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd != -1:
            os.close(fd)


def validate_setup_files(
    files: Mapping[str, bytes | Path] | None,
) -> Mapping[str, bytes]:
    """Validate ``setup_files`` and snapshot host ``Path`` entries into immutable bytes."""

    if files is None:
        return MappingProxyType({})
    if not isinstance(files, Mapping):
        raise TypeError("setup_files must be a mapping from relative paths to bytes or Path.")
    if not files:
        return MappingProxyType({})
    staged: dict[str, bytes] = {}
    for raw_path, raw_value in files.items():
        normalized = validate_setup_file_path(raw_path)
        if normalized in staged:
            raise ValueError(f"setup_files contains duplicate path {normalized!r}.")
        if type(raw_value) is bytes:
            staged[normalized] = raw_value
        elif isinstance(raw_value, Path):
            staged[normalized] = _read_host_setup_file(raw_value, normalized)
        else:
            raise TypeError(f"setup_files value for {normalized!r} must be bytes or pathlib.Path.")
    ordered_paths = tuple(sorted(staged))
    _reject_path_prefix_collisions(ordered_paths)
    return MappingProxyType({path: staged[path] for path in ordered_paths})


def validate_setup_files_bytes(
    files: Mapping[str, bytes] | None,
) -> Mapping[str, bytes]:
    """Validate an already-resolved mapping of relative paths to raw file bytes."""

    if files is None:
        return MappingProxyType({})
    if not isinstance(files, Mapping):
        raise TypeError("setup_files must be a mapping from relative paths to bytes.")
    if not files:
        return MappingProxyType({})
    staged: dict[str, bytes] = {}
    for raw_path, raw_value in files.items():
        normalized = validate_setup_file_path(raw_path)
        if normalized in staged:
            raise ValueError(f"setup_files contains duplicate path {normalized!r}.")
        if type(raw_value) is not bytes:
            raise TypeError(f"setup_files value for {normalized!r} must be bytes.")
        staged[normalized] = raw_value
    ordered_paths = tuple(sorted(staged))
    _reject_path_prefix_collisions(ordered_paths)
    return MappingProxyType({path: staged[path] for path in ordered_paths})


def setup_files_entries_sha256(files: Mapping[str, bytes]) -> list[list[str]]:
    """Return sorted ``[relative_path, sha256_hex]`` pairs for normalized ``files``."""

    validated = validate_setup_files_bytes(files)
    if not validated:
        return []
    return [[path, hashlib.sha256(content).hexdigest()] for path, content in validated.items()]


def setup_files_sha256(files: Mapping[str, bytes]) -> str | None:
    """Return the canonical SHA-256 digest for ``files``, or ``None`` when empty."""

    entries = setup_files_entries_sha256(files)
    if not entries:
        return None
    return hashlib.sha256(canonical_durable_json_bytes(entries, "setup_files")).hexdigest()


async def stage_setup_files(
    runner: Runner,
    files: Mapping[str, bytes],
    *,
    label: str,
    timeout_s: float | None = None,
) -> None:
    """Write ``files`` into ``runner``'s working directory as the sandbox user.

    Uses ``RunnerWorkspace`` through ``runner.exec`` so parent directories are
    created safely and large files respect ``max_exec_stdin_bytes``. Failure
    names only the relative path and exception class, never file content.
    """

    validated = validate_setup_files_bytes(files)
    if not validated:
        return
    from cayu.workspaces.runner import RunnerWorkspace

    workspace = RunnerWorkspace(runner)
    for rel_path, content in validated.items():
        if timeout_s is None:
            try:
                await workspace._write_bytes(
                    rel_path,
                    content,
                    timeout_s=None,
                    discard_on_failure=False,
                    isolated_python=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"{label} failed to write {rel_path!r} ({type(exc).__name__})."
                ) from None
            continue
        write_timeout: asyncio.Timeout | None = None
        try:
            async with asyncio.timeout(timeout_s) as write_timeout:
                await workspace._write_bytes(
                    rel_path,
                    content,
                    timeout_s=timeout_s,
                    discard_on_failure=False,
                    isolated_python=True,
                )
        except TimeoutError:
            if write_timeout is not None and write_timeout.expired():
                raise RuntimeError(
                    f"{label} timed out writing {rel_path!r} after {timeout_s} seconds."
                ) from None
            raise RuntimeError(f"{label} failed to write {rel_path!r} (TimeoutError).") from None
        except Exception as exc:
            raise RuntimeError(
                f"{label} failed to write {rel_path!r} ({type(exc).__name__})."
            ) from None
