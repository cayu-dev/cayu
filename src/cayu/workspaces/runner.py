from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import posixpath
import secrets
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import replace
from hashlib import sha256
from typing import Any, BinaryIO, cast

from cayu._task_wait import join_tasks
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    require_clean_nonblank,
    require_durable_text,
    require_nonblank,
)
from cayu.runners.base import (
    DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ExecCommand,
    RemoteWorkspaceBranchCapability,
    Runner,
)
from cayu.runners.local import LocalRunner
from cayu.tools.files import MAX_READ_LIMIT_BYTES
from cayu.workspaces._guest_guard import (
    GUEST_DESCRIPTOR_GUARD_SOURCE,
    guard_create,
    guard_delete_if_revision,
    guard_edit_text,
    guard_locate_lines,
    guard_move_if_revision,
    guard_read,
    guard_read_files,
    guard_read_limit,
    guard_read_lines,
    guard_replace,
    guard_require_absent,
    guest_program_bootstrap,
)
from cayu.workspaces._tar import tar_archive_size_bound
from cayu.workspaces.base import (
    _SYNC_BIND_SEAL_FILENAME,
    _SYNC_BIND_SEAL_KEY,
    _SYNC_BIND_SEAL_MAX_BYTES,
    BoundedTarReader,
    BoundedTarStreamReader,
    RunnerBoundWorkspace,
    TarStreamReadResult,
    TarStreamWriter,
    TarWriter,
    WorkspaceContentManifest,
    WorkspaceDirectoryPruner,
    WorkspaceFileBatchReader,
    WorkspaceFileReadOutcome,
    WorkspaceFileReadRequest,
    WorkspaceGitEntry,
    WorkspaceGitEntryListResult,
    WorkspaceLineLocator,
    WorkspaceLineRead,
    WorkspaceLineReader,
    WorkspaceLineSpan,
    WorkspaceListResult,
    WorkspaceManifestLimits,
    WorkspaceMoveResult,
    WorkspaceMutationResult,
    WorkspacePathExcludedError,
    WorkspaceReadResult,
    WorkspaceTextEditor,
    WorkspaceTextEditResult,
    WorkspaceTextReplacement,
    _format_sync_bind_seal,
    _is_sync_bind_seal_path,
    _local_resource_key,
    _parse_sync_bind_seal,
    _runner_resource_key,
    _validate_workspace_offset,
    _validate_workspace_positive_limit,
    _validate_workspace_relative_path,
    _validate_workspace_revision,
    matches_list_pattern,
    translate_list_pattern,
    validate_list_pattern,
)
from cayu.workspaces.branches import (
    RemoteWorkspaceBranchAuthorityProvider,
    WorkspaceBranchBindingAuthorityClaimScope,
    WorkspaceBranchBindingAuthorityProvider,
    WorkspaceBranchCapabilities,
    WorkspaceBranchCreationResult,
    WorkspaceBranchLifecycleInspection,
    WorkspaceBranchLifecycleSummary,
    WorkspaceBranchPublicationStrength,
    WorkspaceBranchRecoveryRequest,
    WorkspaceBranchRecoveryResult,
    WorkspaceBranchRecoveryStrength,
    WorkspaceBranchRequest,
    WorkspaceBranchRetentionStrength,
    _WorkspaceBranchLifecycleRegistry,
)

DEFAULT_RUNNER_WORKSPACE_READ_LIMIT_BYTES = MAX_READ_LIMIT_BYTES
DEFAULT_RUNNER_WORKSPACE_LIST_LIMIT = 500
RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES = 4096
RUNNER_WORKSPACE_LIST_PAYLOAD_LIMIT_BYTES = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES
# With manifest limits, listings and manifests may use this many bytes per
# allowed path: a manifest entry is its path plus about 100 bytes of digest,
# size and mode. 100,000 paths come to 25 MiB, within every built-in runner's
# command output.
RUNNER_WORKSPACE_LISTING_BYTES_PER_PATH = 256
# Paths per size measurement, so each command's input stays small.
_RUNNER_WORKSPACE_MEASURE_BATCH_BYTES = 256 * 1024
# The largest streamed tar a guest stages in memory when its temporary storage
# cannot hold it. The guest also refuses less when its memory limit leaves no
# room for the staged archive plus the files it extracts.
RUNNER_WORKSPACE_TAR_MEMORY_STAGING_LIMIT_BYTES = 128 * 1024 * 1024

_RUNNER_WORKSPACE_PROGRAM = (
    GUEST_DESCRIPTOR_GUARD_SOURCE
    + f"""
MEMORY_TAR_STAGING_LIMIT_BYTES = {RUNNER_WORKSPACE_TAR_MEMORY_STAGING_LIMIT_BYTES}
SYNC_BIND_SEAL_KEY = {_SYNC_BIND_SEAL_KEY!r}
"""
    + r"""
import base64
import hashlib
import io
import json
import re
import sys
import tarfile
import tempfile

SYNC_GIT_MODE_TAR_OWNER = "cayu.git-mode.v1"

# Match RunnerWorkspace's historical pathlib creation behavior: missing
# directories and files start from the conventional permissive modes, then the
# guest process's umask determines their effective permissions.
GUARDED_DIRECTORY_CREATE_MODE = 0o777
GUARDED_FILE_CREATE_MODE = 0o666

# CAYU_TEST_BOUNDED_TAR_MEMBER_READS


_BINARY_STDOUT = False


def fail(error_type, message):
    print(
        json.dumps({"ok": False, "error_type": error_type, "message": message}),
        file=sys.stderr if _BINARY_STDOUT else sys.stdout,
    )
    sys.exit(1)


def close_fd(fd):
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def path_matches_excluded_pattern(path, excluded_path_regexes):
    normalized_parts = tuple(
        part.rstrip(" .").casefold()
        for part in path.replace("\\", "/").split("/")
        if part not in ("", ".")
    )
    return any(
        pattern.fullmatch("/".join(normalized_parts[:end]))
        for pattern in excluded_path_regexes
        for end in range(1, len(normalized_parts) + 1)
    )


def directory_name_key(value):
    return value.rstrip(" .").casefold()


def is_sync_bind_seal_path(path):
    for part in path.replace("\\", "/").split("/"):
        if part in ("", "."):
            continue
        return directory_name_key(part) == SYNC_BIND_SEAL_KEY
    return False


def fail_guard(exc, path=None):
    if exc.status == "escape":
        fail("invalid_path", "Workspace path escapes the workspace root.")
    if exc.status == "hardlink":
        fail("invalid_path", f"Workspace file has multiple hard links: {path}")
    if exc.status == "unsupported":
        fail(
            "workspace_error",
            "Runner workspace requires POSIX descriptor-relative filesystem primitives.",
        )
    if exc.status in ("enoent", "notdir"):
        fail("not_found", f"Workspace file not found: {path}")
    if exc.status in ("notfile", "isdir"):
        fail("not_file", f"Workspace path is not a file: {path}")
    fail("workspace_error", f"Unexpected workspace guard status: {exc.status}")


def open_path(root_fd, rel_path, create=False):
    parts = guarded_parts(rel_path)
    return open_guarded_parent(root_fd, parts, create)


def read_operation(root_fd):
    rel_path = sys.argv[2]
    limit = int(sys.argv[3])
    parent_fd = None
    leaf_fd = None
    try:
        parent_fd, leaf_name = open_path(root_fd, rel_path)
        leaf_fd, info = open_guarded_regular(leaf_name, parent_fd)
        chunks = []
        remaining = limit
        while remaining > 0:
            chunk = os.read(leaf_fd, min(remaining, 1 << 16))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        content = b"".join(chunks)
        print(json.dumps({
            "ok": True,
            "content_base64": base64.b64encode(content).decode("ascii"),
            "total_bytes": max(info.st_size, len(content)),
        }))
    except GuardPathError as exc:
        if exc.status == "notfile":
            fail("not_found", f"Workspace file not found: {rel_path}")
        fail_guard(exc, rel_path)
    finally:
        close_fd(leaf_fd)
        close_fd(parent_fd)


def write_operation(root_fd):
    payload = json.loads(sys.stdin.read())
    rel_path = payload["path"]
    content = base64.b64decode(payload["content_base64"], validate=True)
    parent_fd = None
    try:
        with workspace_path_lock(root_fd, rel_path):
            parent_fd, leaf_name = open_path(root_fd, rel_path, create=True)
            write_guarded_regular(leaf_name, parent_fd, (content,))
            print(json.dumps({"ok": True, "bytes": len(content)}))
    except GuardPathError as exc:
        fail_guard(exc, rel_path)
    finally:
        close_fd(parent_fd)


def delete_operation(root_fd):
    rel_path = sys.argv[2]
    parent_fd = None
    try:
        with workspace_path_lock(root_fd, rel_path):
            parent_fd, leaf_name = open_path(root_fd, rel_path)
            deleted = delete_guarded_regular(leaf_name, parent_fd)
            print(json.dumps({"ok": True, "deleted": deleted}))
    except GuardPathError as exc:
        if exc.status in ("enoent", "notdir"):
            print(json.dumps({"ok": True, "deleted": False}))
            return
        fail_guard(exc, rel_path)
    finally:
        close_fd(parent_fd)


def collect_files(
    dir_fd,
    prefix,
    pattern_regex,
    matches,
    ancestor_directories,
    excluded_directory_names,
    excluded_path_regexes,
):
    if os.listdir not in getattr(os, "supports_fd", ()):
        raise GuardPathError("unsupported")
    directory_info = os.fstat(dir_fd)
    identity = (directory_info.st_dev, directory_info.st_ino)
    # CAYU_TEST_DIRECTORY_IDENTITY_ALIAS
    if identity in ancestor_directories:
        return
    ancestor_directories.add(identity)
    try:
        for name in os.listdir(dir_fd):
            rel_path = name if not prefix else prefix + "/" + name
            if not prefix and directory_name_key(name) == SYNC_BIND_SEAL_KEY:
                continue
            if directory_name_key(name) in excluded_directory_names:
                continue
            if path_matches_excluded_pattern(rel_path, excluded_path_regexes):
                continue
            try:
                entry = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except OSError as exc:
                if exc.errno in MISSING_ERRNOS:
                    continue
                raise
            if stat.S_ISLNK(entry.st_mode):
                continue
            if stat.S_ISDIR(entry.st_mode):
                try:
                    child_fd = open_guarded_directory(name, dir_fd, False, True)
                except GuardPathError as exc:
                    if exc.status in ("enoent", "escape"):
                        continue
                    raise
                try:
                    collect_files(
                        child_fd,
                        rel_path,
                        pattern_regex,
                        matches,
                        ancestor_directories,
                        excluded_directory_names,
                        excluded_path_regexes,
                    )
                finally:
                    close_fd(child_fd)
                continue
            if not stat.S_ISREG(entry.st_mode):
                continue
            # Listing is metadata-only: this directory-relative, no-follow
            # stat is the atomic observation of the leaf. Opening the file
            # would unnecessarily require content-read permission.
            if pattern_regex.fullmatch(rel_path):
                matches.append(rel_path)
    finally:
        ancestor_directories.remove(identity)


def list_operation(root_fd):
    pattern_regex = re.compile(sys.argv[2])
    limit = int(sys.argv[3])
    payload_limit = int(sys.argv[4])
    excluded_directory_names = frozenset(json.loads(sys.argv[5]))
    excluded_path_regexes = tuple(map(re.compile, json.loads(sys.argv[6])))
    matches = []
    collect_files(
        root_fd,
        "",
        pattern_regex,
        matches,
        set(),
        excluded_directory_names,
        excluded_path_regexes,
    )
    sorted_matches = sorted(matches)
    paths = sorted_matches[:limit]
    total_count = len(matches)

    def serialize(path_count):
        return json.dumps(
            {"ok": True, "paths": paths[:path_count], "total_count": total_count},
            separators=(",", ":"),
        )

    low = 0
    high = len(paths)
    while low < high:
        candidate = (low + high + 1) // 2
        encoded = (serialize(candidate) + "\n").encode("utf-8")
        if len(encoded) <= payload_limit:
            low = candidate
        else:
            high = candidate - 1
    payload = serialize(low) + "\n"
    if len(payload.encode("utf-8")) > payload_limit:
        fail("workspace_error", "Workspace list result exceeds its transfer limit.")
    sys.stdout.write(payload)


def collect_git_entries(
    dir_fd,
    prefix,
    entries,
    ancestor_directories,
    excluded_directory_names,
    excluded_path_regexes,
    limit,
    regular_files_only=False,
):
    if os.listdir not in getattr(os, "supports_fd", ()):
        raise GuardPathError("unsupported")
    if os.readlink not in getattr(os, "supports_dir_fd", ()):
        raise GuardPathError("unsupported")
    directory_info = os.fstat(dir_fd)
    identity = (directory_info.st_dev, directory_info.st_ino)
    if identity in ancestor_directories:
        raise GuardPathError("escape")
    ancestor_directories.add(identity)
    try:
        for name in sorted(os.listdir(dir_fd)):
            rel_path = name if not prefix else prefix + "/" + name
            if not prefix and directory_name_key(name) == SYNC_BIND_SEAL_KEY:
                continue
            if directory_name_key(name) in excluded_directory_names:
                continue
            if path_matches_excluded_pattern(rel_path, excluded_path_regexes):
                continue
            try:
                entry = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except OSError as exc:
                if exc.errno in MISSING_ERRNOS:
                    fail("workspace_error", "Workspace changed during Git entry observation.")
                raise
            if stat.S_ISLNK(entry.st_mode):
                if regular_files_only:
                    continue
                target = os.fsencode(os.readlink(name, dir_fd=dir_fd))
                entries.append({
                    "path": rel_path,
                    "git_mode": "120000",
                    "symlink_target_sha256": hashlib.sha256(target).hexdigest(),
                    "symlink_target_bytes": len(target),
                })
            elif stat.S_ISDIR(entry.st_mode):
                try:
                    child_fd = open_guarded_directory(name, dir_fd, False, True)
                except GuardPathError as exc:
                    if exc.status in ("enoent", "escape"):
                        fail("workspace_error", "Workspace changed during Git entry observation.")
                    raise
                try:
                    if collect_git_entries(
                        child_fd,
                        rel_path,
                        entries,
                        ancestor_directories,
                        excluded_directory_names,
                        excluded_path_regexes,
                        limit,
                        regular_files_only,
                    ):
                        return True
                finally:
                    close_fd(child_fd)
                continue
            elif stat.S_ISREG(entry.st_mode):
                entries.append({
                    "path": rel_path,
                    "git_mode": "100755" if entry.st_mode & 0o111 else "100644",
                    "symlink_target_sha256": None,
                    "symlink_target_bytes": None,
                })
            else:
                if regular_files_only:
                    continue
                fail(
                    "workspace_error",
                    "Workspace contains an unsupported Git-significant entry type.",
                )
            if len(entries) > limit:
                return True
        return False
    finally:
        ancestor_directories.remove(identity)


def git_entries_operation(root_fd):
    limit = int(sys.argv[2])
    payload_limit = int(sys.argv[3])
    excluded_directory_names = frozenset(json.loads(sys.argv[4]))
    excluded_path_regexes = tuple(map(re.compile, json.loads(sys.argv[5])))
    entries = []
    truncated = collect_git_entries(
        root_fd,
        "",
        entries,
        set(),
        excluded_directory_names,
        excluded_path_regexes,
        limit,
    )
    entries.sort(key=lambda item: item["path"])
    total_count = len(entries)

    def serialize(entry_count):
        return json.dumps(
            {
                "ok": True,
                "entries": entries[:entry_count],
                "total_count": total_count,
                "truncated": truncated or entry_count < total_count,
            },
            separators=(",", ":"),
        )

    low = 0
    high = min(limit, len(entries))
    while low < high:
        candidate = (low + high + 1) // 2
        encoded = (serialize(candidate) + "\n").encode("utf-8")
        if len(encoded) <= payload_limit:
            low = candidate
        else:
            high = candidate - 1
    payload = serialize(low) + "\n"
    if len(payload.encode("utf-8")) > payload_limit:
        fail("workspace_error", "Workspace Git entry result exceeds its transfer limit.")
    sys.stdout.write(payload)


def content_manifest_operation(root_fd):
    revision_only = sys.argv[1] == "revision_manifest"
    limit = int(sys.argv[2])
    max_file_bytes = int(sys.argv[3])
    max_total_bytes = int(sys.argv[4])
    payload_limit = int(sys.argv[5])
    excluded_names = frozenset(json.loads(sys.argv[6]))
    excluded_patterns = tuple(re.compile(p) for p in json.loads(sys.argv[7]))
    max_path_bytes = int(sys.argv[8]) if revision_only else None

    def limit_exceeded(code, message):
        if revision_only:
            print(json.dumps({"ok": True, "limit": code}))
            raise SystemExit(0)
        fail("workspace_error", message)

    def listing():
        entries = []
        truncated = collect_git_entries(
            root_fd, "", entries, set(), excluded_names, excluded_patterns, limit,
            revision_only,
        )
        if truncated or len(entries) > limit:
            limit_exceeded("path_count_limit_exceeded", "Workspace manifest exceeds its path limit.")
        return sorted(entries, key=lambda item: item["path"])

    def identity(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                info.st_mtime_ns, info.st_ctime_ns)

    before = listing()
    entries = []
    observations = []
    total = 0
    for entry in before:
        path = entry["path"]
        if revision_only and len(path.encode("utf-8")) > max_path_bytes:
            limit_exceeded("path_byte_limit_exceeded", "Workspace manifest path is too long.")
        if entry["git_mode"] == "120000":
            size = entry["symlink_target_bytes"]
            digest = entry["symlink_target_sha256"]
        else:
            parent_fd = leaf_fd = None
            try:
                parent_fd, leaf = open_path(root_fd, path)
                leaf_fd, info = open_guarded_regular(leaf, parent_fd)
                mode = "100755" if info.st_mode & 0o111 else "100644"
                if mode != entry["git_mode"]:
                    fail("workspace_error", "Workspace manifest file mode or size is invalid.")
                if info.st_size > min(max_file_bytes, max_total_bytes - total):
                    limit_exceeded(
                        "total_file_byte_limit_exceeded" if max_total_bytes - total < max_file_bytes
                        else "file_byte_limit_exceeded",
                        "Workspace manifest file mode or size is invalid.",
                    )
                if total + info.st_size > max_total_bytes:
                    fail("workspace_error", "Workspace manifest exceeds its byte limit.")
                hasher = hashlib.sha256()
                size = 0
                while True:
                    chunk = os.read(leaf_fd, min(65536, max_file_bytes + 1 - size))
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_file_bytes or total + size > max_total_bytes:
                        limit_exceeded(
                            "total_file_byte_limit_exceeded" if max_total_bytes - total < max_file_bytes
                            else "file_byte_limit_exceeded",
                            "Workspace manifest exceeds its byte limit.",
                        )
                    hasher.update(chunk)
                if size != info.st_size or identity(os.fstat(leaf_fd)) != identity(info):
                    fail("workspace_error", "Workspace changed during content observation.")
                observations.append((path, identity(info)))
                digest = hasher.hexdigest()
            finally:
                close_fd(leaf_fd)
                close_fd(parent_fd)
        total += size
        if size > max_file_bytes or total > max_total_bytes:
            fail("workspace_error", "Workspace manifest exceeds its byte limit.")
        entries.append([path, digest, size, entry["git_mode"]])
    if listing() != before:
        fail("workspace_error", "Workspace changed during content observation.")
    for path, expected in observations:
        parent_fd = leaf_fd = None
        try:
            parent_fd, leaf = open_path(root_fd, path)
            leaf_fd, info = open_guarded_regular(leaf, parent_fd)
            if identity(info) != expected:
                fail("workspace_error", "Workspace changed during content observation.")
        finally:
            close_fd(leaf_fd)
            close_fd(parent_fd)
    payload = json.dumps({"ok": True, "entries": entries, "total_bytes": total}) + "\n"
    if len(payload.encode("utf-8")) > payload_limit:
        limit_exceeded("manifest_byte_limit_exceeded", "Workspace manifest exceeds its transfer limit.")
    sys.stdout.write(payload)


def read_tar_preflight(root_fd):
    payload = json.loads(sys.stdin.read())
    rel_paths = payload["paths"]
    max_file_bytes = payload["max_file_bytes"]
    max_total_bytes = payload["max_total_bytes"]
    max_archive_bytes = payload["max_archive_bytes"]
    archive_overhead_bytes = payload["archive_overhead_bytes"]
    preflight_files = []
    total_bytes = 0
    for rel_path in rel_paths:
        parent_fd = None
        leaf_fd = None
        try:
            parent_fd, leaf_name = open_path(root_fd, rel_path)
            leaf_fd, info = open_guarded_regular(leaf_name, parent_fd)
        except GuardPathError as exc:
            if exc.status == "notfile":
                fail("not_found", f"Workspace file not found: {rel_path}")
            fail_guard(exc, rel_path)
        finally:
            close_fd(leaf_fd)
            close_fd(parent_fd)
        size = info.st_size
        if max_file_bytes is not None and size > max_file_bytes:
            fail(
                "workspace_error",
                f"Workspace file exceeds max_file_bytes={max_file_bytes}: {rel_path}",
            )
        total_bytes += size
        if max_total_bytes is not None and total_bytes > max_total_bytes:
            fail(
                "workspace_error",
                f"Workspace files exceed max_total_bytes={max_total_bytes}.",
            )
        git_mode = 0o755 if info.st_mode & 0o111 else 0o644
        preflight_files.append((rel_path, info.st_dev, info.st_ino, size, git_mode))
    archive_size_bound = total_bytes + archive_overhead_bytes
    if max_archive_bytes is not None and archive_size_bound > max_archive_bytes:
        fail(
            "workspace_error",
            f"Workspace tar exceeds max_archive_bytes={max_archive_bytes}.",
        )

    return rel_paths, preflight_files, total_bytes


def write_tar_from_workspace(root_fd, preflight_files, fileobj, mode):
    with tarfile.open(fileobj=fileobj, mode=mode) as archive:
        for rel_path, expected_dev, expected_ino, size, git_mode in preflight_files:
            parent_fd = None
            leaf_fd = None
            try:
                parent_fd, leaf_name = open_path(root_fd, rel_path)
                leaf_fd, current = open_guarded_regular(leaf_name, parent_fd)
                if (
                    current.st_dev != expected_dev
                    or current.st_ino != expected_ino
                    or current.st_size != size
                    or (0o755 if current.st_mode & 0o111 else 0o644) != git_mode
                ):
                    fail(
                        "workspace_error",
                        f"Workspace file changed during archive preflight: {rel_path}",
                    )
                info = tarfile.TarInfo(name=rel_path)
                info.size = size
                info.mode = git_mode
                info.uname = SYNC_GIT_MODE_TAR_OWNER
                with os.fdopen(leaf_fd, "rb") as file:
                    leaf_fd = None
                    archive.addfile(info, file)
            except GuardPathError as exc:
                if exc.status == "notfile":
                    fail("not_found", f"Workspace file not found: {rel_path}")
                fail_guard(exc, rel_path)
            finally:
                close_fd(leaf_fd)
                close_fd(parent_fd)


def measure_files_operation(root_fd):
    total_bytes = 0
    largest_file_bytes = 0
    for rel_path in json.loads(sys.stdin.read())["paths"]:
        parent_fd = None
        leaf_fd = None
        try:
            parent_fd, leaf_name = open_path(root_fd, rel_path)
            leaf_fd, info = open_guarded_regular(leaf_name, parent_fd)
        except GuardPathError as exc:
            if exc.status == "notfile":
                fail("not_found", f"Workspace file not found: {rel_path}")
            fail_guard(exc, rel_path)
        finally:
            close_fd(leaf_fd)
            close_fd(parent_fd)
        total_bytes += info.st_size
        largest_file_bytes = max(largest_file_bytes, info.st_size)
    print(json.dumps({
        "ok": True,
        "total_bytes": total_bytes,
        "largest_file_bytes": largest_file_bytes,
    }))


def read_tar_operation(root_fd):
    rel_paths, preflight_files, total_bytes = read_tar_preflight(root_fd)
    buffer = io.BytesIO()
    write_tar_from_workspace(root_fd, preflight_files, buffer, "w")
    print(json.dumps({
        "ok": True,
        "tar_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "file_count": len(rel_paths),
        "total_bytes": total_bytes,
    }))


def read_tar_stream_operation(root_fd):
    _, preflight_files, _ = read_tar_preflight(root_fd)
    write_tar_from_workspace(root_fd, preflight_files, sys.stdout.buffer, "w|")


def member_chunks(extracted):
    while True:
        chunk = extracted.read(1 << 16)
        if not chunk:
            return
        yield chunk


def validate_tar_member(member, member_paths, member_parent_paths):
    if not member.isreg():
        fail(
            "invalid_path",
            f"Workspace tar member must be a regular file: {member.name}",
        )
    try:
        parts = tuple(guarded_parts(member.name))
    except GuardPathError:
        fail("invalid_path", "Workspace paths must stay inside the workspace.")
    has_file_ancestor = any(
        parts[:index] in member_paths for index in range(1, len(parts))
    )
    if parts in member_parent_paths or has_file_ancestor:
        fail(
            "invalid_path",
            f"Workspace tar members have conflicting paths: {member.name}",
        )
    member_paths.add(parts)
    member_parent_paths.update(parts[:index] for index in range(1, len(parts)))


def tar_member_git_mode(member):
    if member.uname != SYNC_GIT_MODE_TAR_OWNER:
        return None
    if member.mode not in (0o644, 0o755):
        fail(
            "invalid_path",
            f"Workspace tar member has invalid Git mode authority: {member.name}",
        )
    return member.mode


def preflight_tar_destination(root_fd, rel_path):
    parent_fd = None
    try:
        parent_fd, leaf_name = open_path(root_fd, rel_path)
        inspect_guarded_write_target(leaf_name, parent_fd)
    except GuardPathError as exc:
        if exc.status == "enoent":
            return
        fail_guard(exc, rel_path)
    finally:
        close_fd(parent_fd)


def write_tar_file(
    root_fd,
    fileobj,
    excluded_directory_names,
    excluded_path_regexes,
):
    member_paths = set()
    member_parent_paths = set()
    fileobj.seek(0)
    with tarfile.open(fileobj=fileobj, mode="r") as archive:
        for member in archive:
            validate_tar_member(member, member_paths, member_parent_paths)
            tar_member_git_mode(member)
            if is_sync_bind_seal_path(member.name):
                fail(
                    "invalid_path",
                    f"Workspace tar member is reserved for internal sync metadata: {member.name}",
                )
            if any(
                directory_name_key(part) in excluded_directory_names
                for part in member.name.split("/")
            ):
                fail(
                    "invalid_path",
                    f"Workspace tar member is inside an excluded directory: {member.name}",
                )
            if path_matches_excluded_pattern(member.name, excluded_path_regexes):
                fail(
                    "invalid_path",
                    f"Workspace tar member matches an excluded path pattern: {member.name}",
                )
            extracted = archive.extractfile(member)
            if extracted is None:
                fail(
                    "workspace_error",
                    f"Workspace tar member could not be read: {member.name}",
                )
            try:
                for _ in member_chunks(extracted):
                    pass
            finally:
                extracted.close()
            preflight_tar_destination(root_fd, member.name)

    written_bytes = 0
    written_files = 0
    fileobj.seek(0)
    with tarfile.open(fileobj=fileobj, mode="r") as archive:
        for member in archive:
            extracted = archive.extractfile(member)
            if extracted is None:
                fail(
                    "workspace_error",
                    f"Workspace tar member could not be read: {member.name}",
                )
            parent_fd = None
            try:
                with workspace_path_lock(root_fd, member.name):
                    parent_fd, leaf_name = open_path(root_fd, member.name, create=True)
                    mode = tar_member_git_mode(member)
                    write_guarded_regular(leaf_name, parent_fd, member_chunks(extracted), mode=mode)
            except GuardPathError as exc:
                fail_guard(exc, member.name)
            finally:
                extracted.close()
                close_fd(parent_fd)
            written_files += 1
            written_bytes += member.size
    print(json.dumps({"ok": True, "files": written_files, "bytes": written_bytes}))


def write_tar_operation(root_fd):
    payload = json.loads(sys.stdin.read())
    data = base64.b64decode(payload["tar_base64"], validate=True)
    excluded_directory_names = frozenset(json.loads(sys.argv[2]))
    excluded_path_regexes = tuple(map(re.compile, json.loads(sys.argv[3])))
    write_tar_file(
        root_fd,
        io.BytesIO(data),
        excluded_directory_names,
        excluded_path_regexes,
    )


def guest_memory_headroom():
    # cgroup v2, then v1. None means no limit could be read.
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            with open(limit_path, encoding="ascii") as handle:
                limit = handle.read().strip()
            with open(usage_path, encoding="ascii") as handle:
                usage = int(handle.read().strip())
        except (OSError, ValueError):
            continue
        if limit == "max":
            return None
        try:
            return int(limit) - usage
        except ValueError:
            return None
    return None


def tar_stream_memory_staging(expected_bytes):
    # Fail before reading the stream instead of letting a large archive get
    # guest processes killed for memory.
    if expected_bytes > MEMORY_TAR_STAGING_LIMIT_BYTES:
        fail(
            "workspace_error",
            f"Workspace tar of {expected_bytes} bytes does not fit in the guest's temporary "
            f"storage and exceeds the {MEMORY_TAR_STAGING_LIMIT_BYTES}-byte in-memory staging "
            "limit. Give the guest's temporary directory more space.",
        )
    headroom = guest_memory_headroom()
    # On tmpfs the extracted files use memory too, so leave room for both.
    if headroom is not None and 2 * expected_bytes > headroom:
        fail(
            "workspace_error",
            f"Workspace tar of {expected_bytes} bytes does not fit in the guest's temporary "
            f"storage, and staging it in memory needs about {2 * expected_bytes} bytes but the "
            f"guest's memory limit leaves {max(headroom, 0)}. Give the guest's temporary "
            "directory more space or the guest more memory.",
        )
    return io.BytesIO()


def tar_stream_staging_file(expected_bytes):
    # Keep large streamed imports disk-backed when temporary storage can hold
    # them. Hardened guests can have a /tmp tmpfs smaller than valid workspace
    # archives; only those transfers need the text path's memory fallback.
    try:
        staged = tempfile.TemporaryFile(mode="w+b", prefix="cayu-workspace-tar-")
    except OSError as error:
        if error.errno != errno.ENOSPC:
            raise
        return tar_stream_memory_staging(expected_bytes)
    try:
        capacity = os.fstatvfs(staged.fileno())
    except (AttributeError, OSError):
        return staged
    if expected_bytes > capacity.f_bavail * capacity.f_frsize:
        staged.close()
        return tar_stream_memory_staging(expected_bytes)
    return staged


def write_tar_stream_operation(root_fd):
    excluded_directory_names = frozenset(json.loads(sys.argv[2]))
    excluded_path_regexes = tuple(map(re.compile, json.loads(sys.argv[3])))
    expected_bytes = int(sys.argv[4])
    if expected_bytes < 0:
        fail("workspace_error", "Workspace tar byte count must be non-negative.")
    with tar_stream_staging_file(expected_bytes) as staged:
        remaining = expected_bytes
        while remaining:
            chunk = sys.stdin.buffer.read(min(remaining, 1 << 16))
            if not chunk:
                fail("workspace_error", "Workspace tar stream ended before its declared size.")
            staged.write(chunk)
            remaining -= len(chunk)
        if sys.stdin.buffer.read(1):
            fail("workspace_error", "Workspace tar stream exceeded its declared size.")
        write_tar_file(
            root_fd,
            staged,
            excluded_directory_names,
            excluded_path_regexes,
        )


def prune_empty_tree(parent_fd, name, path, max_directories, require_allowed):
    # Preflight a bounded directory-only tree, then remove it bottom-up.
    remaining = max_directories

    def visit(parent, leaf, relative, remove=False):
        nonlocal remaining
        require_allowed(relative)
        info = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("Workspace restore refuses non-directory descendants.")
        remaining -= 1
        if remaining < 0:
            raise ValueError("Workspace restore exceeds directory policy.")
        descriptor = os.open(leaf, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        try:
            opened = os.fstat(descriptor)
            if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
                raise ValueError("Workspace restore directory identity changed.")
            with os.scandir(descriptor) as entries:
                for entry in entries:
                    visit(descriptor, entry.name, relative + "/" + entry.name, remove)
            if remove:
                current = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
                if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                    raise ValueError("Workspace restore directory identity changed.")
                os.rmdir(leaf, dir_fd=parent)
        finally:
            os.close(descriptor)

    try:
        info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISREG(info.st_mode):
        return
    visit(parent_fd, name, path)
    remaining = max_directories
    visit(parent_fd, name, path, True)


def exclusion_check(names, patterns):
    excluded_names = frozenset(names)
    excluded_patterns = tuple(map(re.compile, patterns))

    def require_allowed(relative):
        if is_sync_bind_seal_path(relative):
            raise ValueError("Workspace restore refuses reserved sync metadata.")
        if any(directory_name_key(part) in excluded_names for part in relative.split("/")):
            raise ValueError("Workspace restore refuses excluded directories.")
        if path_matches_excluded_pattern(relative, excluded_patterns):
            raise ValueError("Workspace restore refuses excluded paths.")

    return require_allowed


def prune_empty_directories_operation(root_fd):
    path = sys.argv[2]
    limit = int(sys.argv[3])
    if limit < 1:
        raise ValueError("max_directories must be positive.")
    require_allowed = exclusion_check(json.loads(sys.argv[4]), json.loads(sys.argv[5]))
    parent_fd = None
    try:
        parent_fd, name = open_path(root_fd, path)
        prune_empty_tree(parent_fd, name, path, limit, require_allowed)
    except GuardPathError as exc:
        if exc.status != "enoent":
            raise
    finally:
        close_fd(parent_fd)
    print(json.dumps({"ok": True}))


def main():
    global _BINARY_STDOUT
    operation = sys.argv[1]
    _BINARY_STDOUT = operation == "read_tar_stream"
    root_fd = None
    try:
        root_fd = open_guard_root(".", operation in ("list", "git_entries", "content_manifest", "revision_manifest"))
        with workspace_source_lock(root_fd, operation == "prune_empty_directories"):
            if operation == "read":
                read_operation(root_fd)
            elif operation == "write":
                write_operation(root_fd)
            elif operation == "delete":
                delete_operation(root_fd)
            elif operation == "prune_empty_directories":
                prune_empty_directories_operation(root_fd)
            elif operation == "list":
                list_operation(root_fd)
            elif operation == "git_entries":
                git_entries_operation(root_fd)
            elif operation in ("content_manifest", "revision_manifest"):
                content_manifest_operation(root_fd)
            elif operation == "measure_files":
                measure_files_operation(root_fd)
            elif operation == "read_tar":
                read_tar_operation(root_fd)
            elif operation == "read_tar_stream":
                read_tar_stream_operation(root_fd)
            elif operation == "write_tar":
                write_tar_operation(root_fd)
            elif operation == "write_tar_stream":
                write_tar_stream_operation(root_fd)
            else:
                raise ValueError("Unknown runner workspace operation: " + operation)
    except GuardPathError as exc:
        fail_guard(exc)
    except Exception as exc:
        fail("workspace_error", str(exc))
    finally:
        close_fd(root_fd)


main()
"""
)


# The operations of a write too large for one command's stdin, sent only with the
# commands that use them, so every other command's program stays as small as it was.
# The file arrives in parts. They gather in a private temporary file outside the
# workspace, so a write that stops halfway leaves nothing in it, and the last part
# publishes the whole file with one rename. The host names both files with a fresh
# random token.
_SPLIT_WRITE_OPERATIONS = frozenset({"write_part", "discard_write"})
_SPLIT_WRITE_SOURCE = r"""
def staging_directories():
    # tempfile's documented order, without its probe: each command is a new process,
    # and the probe skips a directory that has filled up, where the parts may be. It
    # also falls back to the working directory, which is the workspace.
    named = [os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")]
    candidates = [*named, "/tmp", "/var/tmp", "/usr/tmp"]
    return list(dict.fromkeys(path for path in candidates if path and os.path.isabs(path)))


def has_room(directory, size):
    try:
        capacity = os.statvfs(directory)
    except OSError:
        return False
    return size <= capacity.f_bavail * capacity.f_frsize


def staged_write_path(directory, token):
    return os.path.join(directory, "cayu-workspace-write-" + token)


def open_staged_write(token, offset, total_bytes):
    flags = os.O_RDWR | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    directories = staging_directories()
    if offset == 0:
        flags |= os.O_CREAT | os.O_EXCL
        # Those with room for the whole file first, otherwise in order.
        directories.sort(key=lambda directory: not has_room(directory, total_bytes))
    for directory in directories:
        path = staged_write_path(directory, token)
        try:
            return path, os.open(path, flags, 0o600)
        except OSError:
            # Whatever kept this directory from taking the file keeps it from having it.
            continue
    if offset:
        fail("workspace_error", "The earlier parts of a workspace write are gone.")
    fail("workspace_error", "The guest has no temporary directory that takes a workspace write.")


def published_write_name(token):
    return ".cayu-workspace-write-" + token


def write_part_operation(root_fd):
    payload = json.loads(sys.stdin.read())
    offset = payload["offset"]
    total_bytes = payload["total_bytes"]
    content = base64.b64decode(payload["content_base64"], validate=True)
    staged_path, staged_fd = open_staged_write(payload["token"], offset, total_bytes)
    more = False
    try:
        if os.fstat(staged_fd).st_size != offset:
            fail("workspace_error", "A part of a workspace write is missing.")
        os.lseek(staged_fd, offset, os.SEEK_SET)
        write_all(staged_fd, content)
        # CAYU_TEST_AFTER_WRITE_PART
        more = offset + len(content) < total_bytes
        if not more:
            publish_staged_write(
                root_fd, payload["path"], payload["token"], staged_fd, payload["sha256"]
            )
    finally:
        # A failed part ends the write, so only one with more to come keeps the file.
        close_fd(staged_fd)
        if not more:
            # A leftover part must not turn a published file into a failed write.
            try:
                os.unlink(staged_path)
            except OSError:
                pass
    print(json.dumps({"ok": True, "bytes": offset + len(content)}))


def keep_owner_and_mode(temp_fd, before, mode):
    created = os.fstat(temp_fd)
    if (before.st_uid, before.st_gid) != (created.st_uid, created.st_gid):
        try:
            os.fchown(temp_fd, before.st_uid, before.st_gid)
        except OSError:
            # A process that can't give a file away may still keep its group. Without
            # it, the group's permissions would go to another group.
            try:
                os.fchown(temp_fd, -1, before.st_gid)
            except OSError:
                mode &= ~0o070
    os.fchmod(temp_fd, mode)


def publish_staged_write(root_fd, rel_path, token, staged_fd, expected_sha256):
    parent_fd = None
    temp_fd = None
    temp_name = published_write_name(token)
    try:
        with workspace_path_lock(root_fd, rel_path):
            parent_fd, leaf_name = open_path(root_fd, rel_path, create=True)
            mode = inspect_guarded_write_target(leaf_name, parent_fd)
            try:
                temp_fd = os.open(
                    temp_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
                    # A file being replaced may be private, and an open copy stays readable.
                    GUARDED_FILE_CREATE_MODE if mode is None else 0o600,
                    dir_fd=parent_fd,
                )
                digest = hashlib.sha256()
                os.lseek(staged_fd, 0, os.SEEK_SET)
                while True:
                    chunk = os.read(staged_fd, 1 << 16)
                    if not chunk:
                        break
                    digest.update(chunk)
                    write_all(temp_fd, chunk)
                if digest.hexdigest() != expected_sha256:
                    fail("workspace_error", "The parts of a workspace write changed in the guest.")
                if mode is not None:
                    keep_owner_and_mode(temp_fd, guarded_lstat(leaf_name, parent_fd), mode)
                # CAYU_TEST_BEFORE_WRITE_PUBLISH
                os.rename(temp_name, leaf_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            finally:
                try:
                    os.unlink(temp_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
    except GuardPathError as exc:
        fail_guard(exc, rel_path)
    finally:
        close_fd(temp_fd)
        close_fd(parent_fd)


def discard_write_operation(root_fd):
    # Both names carry the write's own token, so this can't touch another's files.
    rel_path, token = sys.argv[2], sys.argv[3]
    for directory in staging_directories():
        try:
            os.unlink(staged_write_path(directory, token))
        except OSError:
            pass
    parent_fd = None
    try:
        with workspace_path_lock(root_fd, rel_path):
            parent_fd, _ = open_path(root_fd, rel_path)
            os.unlink(published_write_name(token), dir_fd=parent_fd)
    except (FileNotFoundError, GuardPathError):
        pass
    finally:
        close_fd(parent_fd)
    print(json.dumps({"ok": True}))


def split_write_main():
    root_fd = None
    try:
        root_fd = open_guard_root(".")
        with workspace_source_lock(root_fd, False):
            if sys.argv[1] == "write_part":
                write_part_operation(root_fd)
            else:
                discard_write_operation(root_fd)
    except GuardPathError as exc:
        fail_guard(exc)
    except Exception as exc:
        fail("workspace_error", str(exc))
    finally:
        close_fd(root_fd)


split_write_main()
"""


# What keeps a copy-back's writes from their place, sent only with the command that asks.
_WRITE_OBSTACLE_OPERATION = "find_write_obstacle"
_WRITE_OBSTACLE_SOURCE = r"""
# What an open says about the path itself: no permission, a flag like "immutable", a file
# system mounted read-only, a program that runs, a pipe nobody reads, a name too long to
# hold. Links and folders have their own answer. Others (no descriptor left, an I/O
# error) say nothing about the path, so they are raised.
OBSTACLE_ERRNOS = (
    errno.EACCES,
    errno.EPERM,
    errno.EROFS,
    errno.ETXTBSY,
    errno.ENXIO,
    errno.ENAMETOOLONG,
)


def acts_as_owner(*infos):
    # For what only a file's owner may do. Root without that capability may not either.
    if os.geteuid() in [info.st_uid for info in infos]:
        return True
    try:
        with open("/proc/self/status", encoding="ascii", errors="replace") as status:
            for line in status:
                if line.startswith("CapEff:"):
                    return bool(int(line.split()[1], 16) & 1 << 3)  # CAP_FOWNER
    except OSError:
        pass
    return os.geteuid() == 0


def entry_is_fixed(parent, info=None):
    # Whether the directory lets no entry be added, or this one be removed.
    if not os.access(".", os.W_OK | os.X_OK, dir_fd=parent):
        return True
    if info is None:
        return False
    here = os.fstat(parent)
    return bool(here.st_mode & stat.S_ISVTX) and not acts_as_owner(here, info)


def find_write_obstacle(
    root_fd,
    paths,
    removed,
    absent,
    require_allowed,
    conditional_writes,
    conditional_deletes,
    git_modes,
):
    # What keeps files from being written at the paths once the removed ones are gone.
    # It asks the functions that the writes and the deletes themselves ask first.
    directories = []

    def visit(parent, name, relative, rest):
        try:
            return look(parent, name, relative, rest)
        except GuardPathError as exc:
            return None if exc.status == "enoent" else relative
        except OSError as exc:
            if exc.errno in OBSTACLE_ERRNOS:
                return relative
            raise

    def look_at_nothing(parent, relative, rest, info=None):
        # Nothing is here, or nothing will be once the entry in ``info`` is deleted.
        for new in rest or ():
            with contextlib.suppress(GuardPathError):
                guarded_lstat(new, parent)  # Raises when the name can't be held.
        gone = rest is None and info is None
        return relative if not gone and entry_is_fixed(parent, info) else None

    def look(parent, name, relative, rest):
        # ``rest`` leads on to the destination: empty at it, None below it.
        if rest is None:
            try:
                require_allowed(relative)
            except ValueError:
                return relative
        try:
            info = guarded_lstat(name, parent)
        except GuardPathError:
            return look_at_nothing(parent, relative, rest)
        if stat.S_ISREG(info.st_mode):
            if relative in removed:
                reads = conditional_deletes
            elif rest != [] or relative in absent:
                return relative
            elif conditional_writes:
                reads = True
            else:
                inspect_guarded_write_target(name, parent)  # Written in place.
                # Git has two modes, and a file that has one of them may keep it.
                kept = not git_modes or stat.S_IMODE(info.st_mode) in (0o644, 0o755)
                return None if kept or acts_as_owner(info) else relative
            if reads:
                os.close(open_guarded_regular(name, parent, True)[0])
            return look_at_nothing(parent, relative, rest, info)
        if not stat.S_ISDIR(info.st_mode):
            return relative
        if rest:
            descriptor = open_guarded_directory(name, parent, False)
        else:
            if rest == []:
                directories.append(relative)
            if entry_is_fixed(parent, info):
                return relative
            descriptor = open_guarded_directory(name, parent, False, True)
        try:
            if rest:
                return visit(descriptor, rest[0], relative + "/" + rest[0], rest[1:])
            for child in sorted(os.listdir(descriptor)):
                found = visit(descriptor, child, relative + "/" + child, None)
                if found is not None:
                    return found
        finally:
            os.close(descriptor)
        return None

    for path in paths:
        first, *rest = path.split("/")
        found = visit(root_fd, first, first, rest)
        if found is not None:
            return found, directories
    # Only a write below a removed file can have made a directory of it.
    above = {new[:end] for new in paths for end, char in enumerate(new) if char == "/"}
    for path in sorted(removed):
        parent = None
        try:
            parent, name = open_guarded_parent(root_fd, path.split("/"), False)
            info = guarded_lstat(name, parent)
            file = stat.S_ISREG(info.st_mode)
            made_way = stat.S_ISDIR(info.st_mode) and path in above
            if conditional_writes and not file and not made_way:
                return path, directories
            if conditional_deletes:
                os.close(open_guarded_regular(name, parent, conditional_writes)[0])
            if file and entry_is_fixed(parent, info):
                return path, directories
        except GuardPathError as exc:
            if exc.status == "hardlink" or conditional_writes and exc.status == "escape":
                return path, directories
            continue  # It's gone, or isn't that file any more.
        except OSError as exc:
            if exc.errno in OBSTACLE_ERRNOS:
                return path, directories
            raise
        finally:
            close_fd(parent)
    return None, directories


def find_write_obstacle_operation(root_fd):
    request = json.loads(sys.stdin.read())
    obstacle, directories = find_write_obstacle(
        root_fd,
        request["paths"],
        frozenset(request["removed"]),
        frozenset(request["absent"]),
        exclusion_check(json.loads(sys.argv[2]), json.loads(sys.argv[3])),
        request["conditional_writes"],
        request["conditional_deletes"],
        request["git_modes"],
    )
    print(json.dumps({"ok": True, "obstacle": obstacle, "directories": directories}))


def write_obstacle_main():
    root_fd = None
    try:
        root_fd = open_guard_root(".")
        with workspace_source_lock(root_fd, False):
            find_write_obstacle_operation(root_fd)
    except GuardPathError as exc:
        fail_guard(exc)
    except Exception as exc:
        fail("workspace_error", str(exc))
    finally:
        close_fd(root_fd)


write_obstacle_main()
"""

_SYNC_BIND_SEAL_OPERATIONS = frozenset({"write_bind_seal", "read_bind_seal", "clear_bind_seal"})
_SYNC_BIND_SEAL_PROGRAM = (
    f"""import base64, contextlib, errno, fcntl, hashlib, json, os, secrets, stat, sys, tempfile
NAME = {_SYNC_BIND_SEAL_FILENAME!r}
MAX_BYTES = {_SYNC_BIND_SEAL_MAX_BYTES}
"""
    + r"""
OPEN_DIR = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
OPEN_RO = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
OPEN_TMP = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
OPEN_LOCK = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)


def fail(error_type, message):
    print(json.dumps({"ok": False, "error_type": error_type, "message": message}))
    sys.exit(1)


def lock_parent():
    for path in (*map(os.environ.get, ("TMPDIR", "TEMP", "TMP")), "/tmp", "/var/tmp"):
        if path and os.path.isdir(path) and os.access(path, os.W_OK | os.X_OK):
            return path
    return tempfile.gettempdir()


def lock_file_is_path(lock_fd, lock_path):
    opened = os.fstat(lock_fd)
    try:
        current = os.stat(lock_path)
    except FileNotFoundError:
        return False
    return (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino)


@contextlib.contextmanager
def seal_lock(root_fd):
    info = os.fstat(root_fd)
    lock_name = hashlib.sha256(f"{info.st_dev}:{info.st_ino}\0{NAME.casefold()}".encode()).hexdigest()
    lock_root = os.path.join(lock_parent(), "cayu-workspace-locks")
    os.makedirs(lock_root, mode=0o700, exist_ok=True)
    lock_path = os.path.join(lock_root, lock_name)
    lock_fd = os.open(lock_path, OPEN_LOCK, 0o600)
    acquired = False
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        while not lock_file_is_path(lock_fd, lock_path):
            stale_fd = lock_fd
            lock_fd = os.open(lock_path, OPEN_LOCK, 0o600)
            os.close(stale_fd)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        acquired = True
        yield
    finally:
        if acquired:
            try:
                if lock_file_is_path(lock_fd, lock_path):
                    os.unlink(lock_path)
            except OSError:
                pass
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def read_seal(root_fd):
    try:
        linfo = os.stat(NAME, dir_fd=root_fd, follow_symlinks=False)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return None
        raise
    if not stat.S_ISREG(linfo.st_mode) or linfo.st_size > MAX_BYTES:
        return None
    fd = None
    try:
        fd = os.open(NAME, OPEN_RO, dir_fd=root_fd)
        finfo = os.fstat(fd)
        if not stat.S_ISREG(finfo.st_mode) or (finfo.st_dev, finfo.st_ino) != (
            linfo.st_dev,
            linfo.st_ino,
        ):
            return None
        chunks = []
        remaining = MAX_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        content = b"".join(chunks)
        return None if len(content) > MAX_BYTES else content
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR, errno.ELOOP, errno.ENXIO):
            return None
        raise
    finally:
        if fd is not None:
            os.close(fd)


def write_seal(root_fd, content):
    tmp = f".cayu-bind-seal.tmp.{secrets.token_hex(8)}"
    fd = os.open(tmp, OPEN_TMP, 0o600, dir_fd=root_fd)
    try:
        view = memoryview(content)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    except BaseException:
        os.close(fd)
        try:
            os.unlink(tmp, dir_fd=root_fd)
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(tmp, NAME, src_dir_fd=root_fd, dst_dir_fd=root_fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=root_fd)
        except OSError:
            pass
        raise


def main():
    operation = sys.argv[1]
    root_fd = None
    try:
        try:
            root_fd = os.open(".", OPEN_DIR)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                if operation == "read_bind_seal":
                    print(json.dumps({"ok": True, "content_base64": None}))
                    return
                if operation == "clear_bind_seal":
                    print(json.dumps({"ok": True, "deleted": False}))
                    return
            raise
        if operation == "write_bind_seal":
            payload = json.loads(sys.stdin.read())
            content = base64.b64decode(payload["content_base64"], validate=True)
            with seal_lock(root_fd):
                write_seal(root_fd, content)
            print(json.dumps({"ok": True}))
        elif operation == "read_bind_seal":
            with seal_lock(root_fd):
                content = read_seal(root_fd)
            encoded = None if content is None else base64.b64encode(content).decode("ascii")
            print(json.dumps({"ok": True, "content_base64": encoded}))
        elif operation == "clear_bind_seal":
            payload = json.loads(sys.stdin.read())
            expected = base64.b64decode(payload["expected_base64"], validate=True)
            deleted = False
            with seal_lock(root_fd):
                if read_seal(root_fd) == expected:
                    try:
                        os.unlink(NAME, dir_fd=root_fd)
                        deleted = True
                    except OSError as exc:
                        if exc.errno not in (errno.ENOENT, errno.ENOTDIR):
                            raise
            print(json.dumps({"ok": True, "deleted": deleted}))
        else:
            raise ValueError("Unknown sync bind seal operation: " + operation)
    except Exception as exc:
        fail("workspace_error", str(exc))
    finally:
        if root_fd is not None:
            os.close(root_fd)


main()
"""
)


class RunnerWorkspace(
    WorkspaceDirectoryPruner,
    WorkspaceLineLocator,
    WorkspaceLineReader,
    WorkspaceFileBatchReader,
    WorkspaceTextEditor,
    RunnerBoundWorkspace,
    BoundedTarReader,
    TarWriter,
    BoundedTarStreamReader,
    TarStreamWriter,
):
    """Workspace whose descriptor-guarded file operations execute through a runner.

    The configured ``cwd`` is trusted operator input. Each operation pins that
    root and opens every guest-controlled component relative to the preceding
    directory descriptor with ``O_NOFOLLOW``. Within one traversal, an opened
    descriptor authorizes that inode even if another guest process later
    relocates it. Multi-pass operations start each later traversal from the
    pinned root and reject replacement symlinks. Guests without the required
    POSIX descriptor-relative primitives fail closed.
    """

    def __init__(
        self,
        runner: Runner,
        *,
        cwd: str | None = None,
        workspace_id: str | None = None,
        python_executable: str = "python3",
        default_read_limit_bytes: int = DEFAULT_RUNNER_WORKSPACE_READ_LIMIT_BYTES,
        default_list_limit: int = DEFAULT_RUNNER_WORKSPACE_LIST_LIMIT,
        excluded_directory_names: Iterable[str] = (),
        excluded_path_patterns: Iterable[str] = (),
        enable_workspace_branches: bool = False,
        branch_operation_timeout_s: int = 300,
        branch_authority_resolver: WorkspaceBranchBindingAuthorityProvider | None = None,
        manifest_limits: WorkspaceManifestLimits | None = None,
    ) -> None:
        if not isinstance(runner, Runner):
            raise TypeError("RunnerWorkspace runner must be a Runner.")
        if manifest_limits is not None and type(manifest_limits) is not WorkspaceManifestLimits:
            raise TypeError("RunnerWorkspace manifest_limits must be WorkspaceManifestLimits.")
        # The bounds a command's complete workspace manifest is captured within.
        self.manifest_limits = manifest_limits
        self._list_payload_limit_bytes = (
            RUNNER_WORKSPACE_LIST_PAYLOAD_LIMIT_BYTES
            if manifest_limits is None
            else max(
                RUNNER_WORKSPACE_LIST_PAYLOAD_LIMIT_BYTES,
                manifest_limits.max_paths * RUNNER_WORKSPACE_LISTING_BYTES_PER_PATH,
            )
        )
        self._runner = runner
        self.cwd = _validate_optional_cwd(cwd)
        self.python_executable = require_clean_nonblank(python_executable, "python_executable")
        self.default_read_limit_bytes = _validate_required_limit(
            default_read_limit_bytes,
            "default_read_limit_bytes",
        )
        self.default_list_limit = _validate_required_limit(default_list_limit, "default_list_limit")
        self.excluded_directory_names = _validate_excluded_directory_names(excluded_directory_names)
        self._excluded_directory_keys = frozenset(
            _directory_name_key(value) for value in self.excluded_directory_names
        )
        self.excluded_path_patterns = _validate_excluded_path_patterns(excluded_path_patterns)
        self._excluded_path_pattern_keys = tuple(
            _normalized_exclusion_path(pattern) for pattern in self.excluded_path_patterns
        )
        self._excluded_path_regexes = tuple(
            translate_list_pattern(pattern) for pattern in self._excluded_path_pattern_keys
        )
        if (
            self.excluded_directory_names or self.excluded_path_patterns
        ) and enable_workspace_branches:
            raise ValueError(
                "RunnerWorkspace path exclusions cannot be combined with workspace branches."
            )
        if type(enable_workspace_branches) is not bool:
            raise TypeError("RunnerWorkspace enable_workspace_branches must be a bool.")
        self.branch_operation_timeout_s = _validate_required_limit(
            branch_operation_timeout_s,
            "branch_operation_timeout_s",
        )
        self._branch_capability = (
            runner.workspace_capability(RemoteWorkspaceBranchCapability)
            if enable_workspace_branches
            else None
        )
        if branch_authority_resolver is not None and not isinstance(
            branch_authority_resolver,
            WorkspaceBranchBindingAuthorityProvider,
        ):
            raise TypeError(
                "RunnerWorkspace branch_authority_resolver must own binding-generation claims."
            )
        self._branch_authority_resolver = branch_authority_resolver
        self._branch_lifecycle_registry = _WorkspaceBranchLifecycleRegistry()
        if branch_authority_resolver is None:
            self._branch_claim_scope = None
        else:
            try:
                self._branch_claim_scope = WorkspaceBranchBindingAuthorityClaimScope(
                    branch_authority_resolver.claim_scope
                )
            except Exception:
                raise TypeError(
                    "RunnerWorkspace branch_authority_resolver must declare its claim scope."
                ) from None
        if workspace_id is None:
            self.id = f"runner:{getattr(runner, 'isolation', 'unknown')}:{self.cwd or '.'}"
        else:
            self.id = require_clean_nonblank(workspace_id, "workspace_id")
        self.workspace_id_explicit = workspace_id is not None

    @property
    def resource_key(self) -> tuple[object, ...] | None:
        runner = self._runner
        # LocalRunner reads/writes the host filesystem directly, so a RunnerWorkspace over it aliases
        # the same directory a LocalWorkspace addresses. Emit the canonical host-fs key so SyncBinding
        # detects that alias and refuses to clear one view while the other is the source.
        if isinstance(runner, LocalRunner):
            host_dir = runner.root if self.cwd is None else (runner.root / self.cwd).resolve()
            return _local_resource_key(host_dir)
        # Check identity first so an indeterminate runner fails closed (None) without calling resolve_cwd.
        runner_key = _runner_resource_key(runner)
        if runner_key is None:
            return None
        # Key by the runner's resolved absolute working directory so this RunnerWorkspace and the native
        # wrapper (for example E2BWorkspace) over the same sandbox directory produce equal keys.
        return ("runner", runner_key, runner.resolve_cwd(self.cwd))

    def is_bound_to_runner(self, runner: Runner) -> bool:
        return self._runner is runner

    def _control_plane_runner(self) -> Runner:
        """Return the runner for Cayu-owned bindings without publishing it to tools."""

        return self._runner

    @property
    def runner_cwd(self) -> str:
        return self._runner.resolve_cwd(self.cwd)

    @property
    def bound_runner_resource_key(self) -> tuple[object, ...] | None:
        return _runner_resource_key(self._runner)

    def bounded_read_limit(self, max_bytes: int) -> int:
        limit = min(
            self.default_read_limit_bytes,
            _validate_required_limit(max_bytes, "max_bytes"),
        )
        # One read must fit in one command's output.
        runner_limit = guard_read_limit(self._runner)
        return limit if runner_limit is None else min(limit, runner_limit)

    def line_locator(self) -> WorkspaceLineLocator:
        return self

    async def locate_lines(
        self,
        path: str,
        *,
        start_line: int,
        end_line: int | None = None,
    ) -> WorkspaceLineSpan:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        return await guard_locate_lines(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            start_line=start_line,
            end_line=end_line,
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )

    def line_reader(self) -> WorkspaceLineReader | None:
        # A subclass that changes how files are read keeps the separate steps.
        if not _inherits_runner_methods(self, "read_bytes", "locate_lines"):
            return None
        return self

    async def read_lines(
        self,
        path: str,
        *,
        start_line: int,
        end_line: int | None = None,
        before_bytes: int = 0,
        after_bytes: int = 0,
        max_bytes: int,
        head_bytes: int = 0,
    ) -> WorkspaceLineRead:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        for value, name in (
            (before_bytes, "before_bytes"),
            (after_bytes, "after_bytes"),
            (head_bytes, "head_bytes"),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"RunnerWorkspace {name} must be a non-negative integer.")
        return await guard_read_lines(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            start_line=start_line,
            end_line=end_line,
            before_bytes=before_bytes,
            after_bytes=after_bytes,
            limit=_validate_required_limit(max_bytes, "max_bytes"),
            head_limit=head_bytes,
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )

    def file_batch_reader(self) -> WorkspaceFileBatchReader | None:
        # A subclass that changes how files are read keeps one read per file.
        if not _inherits_runner_methods(self, "read_bytes", "locate_lines", "read_lines"):
            return None
        return self

    async def read_files(
        self, requests: Sequence[WorkspaceFileReadRequest]
    ) -> tuple[WorkspaceFileReadOutcome, ...]:
        requests = tuple(requests)
        outcomes: list[WorkspaceFileReadOutcome] = [None] * len(requests)
        sent: list[tuple[int, WorkspaceFileReadRequest]] = []
        for index, request in enumerate(requests):
            if type(request) is not WorkspaceFileReadRequest:
                raise TypeError("RunnerWorkspace read_files takes WorkspaceFileReadRequest values.")
            # A path its single read would refuse is refused here, for that file only.
            try:
                path = _validate_relative_path(request.path)
                self._require_path_allowed(path)
            except ValueError as exc:
                outcomes[index] = exc
                continue
            sent.append((index, replace(request, path=path)))
        if sent:
            read = await guard_read_files(
                self._runner,
                root=self._runner.resolve_cwd(self.cwd),
                requests=[request for _, request in sent],
                backend="Runner",
                python_executable=self.python_executable,
            )
            for (index, _), outcome in zip(sent, read, strict=True):
                outcomes[index] = outcome
        return tuple(outcomes)

    def text_editor(self) -> WorkspaceTextEditor | None:
        # A subclass that changes how files are read or replaced keeps the
        # separate steps.
        if not _inherits_runner_methods(self, "read_bytes", "replace_bytes"):
            return None
        return self

    async def edit_text(
        self,
        path: str,
        replacements: Sequence[WorkspaceTextReplacement],
        *,
        expected_revision: str,
        max_bytes: int,
    ) -> WorkspaceTextEditResult:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        replacements = tuple(replacements)
        if not replacements or any(
            type(replacement) is not WorkspaceTextReplacement for replacement in replacements
        ):
            raise TypeError(
                "RunnerWorkspace replacements must be a non-empty sequence of "
                "WorkspaceTextReplacement values."
            )
        max_bytes = _validate_required_limit(max_bytes, "max_bytes")
        edited = await guard_edit_text(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            replacements=replacements,
            expected_revision=_validate_workspace_revision(
                expected_revision, owner="RunnerWorkspace"
            ),
            max_bytes=max_bytes,
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )
        if edited is None:
            # Edit text too large for one command: read here, and the caller
            # replaces the file itself.
            return WorkspaceTextEditResult(
                read=await self.read_bytes(path, max_bytes=max_bytes), mutation=None
            )
        return edited

    def branch_capabilities(self) -> WorkspaceBranchCapabilities:
        if type(self) is not RunnerWorkspace or self._branch_capability is None:
            return WorkspaceBranchCapabilities()
        durable = (
            isinstance(
                self._branch_authority_resolver,
                RemoteWorkspaceBranchAuthorityProvider,
            )
            and self._branch_claim_scope is WorkspaceBranchBindingAuthorityClaimScope.DURABLE
        )
        return WorkspaceBranchCapabilities(
            isolation=True,
            net_changes=True,
            publication=WorkspaceBranchPublicationStrength.COOPERATIVE_ATOMIC,
            recovery=(
                WorkspaceBranchRecoveryStrength.DURABLE
                if durable
                else WorkspaceBranchRecoveryStrength.PROCESS_LOCAL
            ),
            retention=(
                WorkspaceBranchRetentionStrength.DURABLE
                if durable
                else WorkspaceBranchRetentionStrength.PROCESS_LOCAL
            ),
            lifecycle_inspection=(
                WorkspaceBranchLifecycleInspection.RECOVERABLE_BY_ID
                if durable
                else WorkspaceBranchLifecycleInspection.ATTACHED
            ),
            detail_code=(
                "durable_remote_runner_workspace_branches"
                if durable
                else "process_local_remote_runner_workspace_branches"
            ),
        )

    def branch_lifecycle_summary(self) -> WorkspaceBranchLifecycleSummary:
        if type(self) is not RunnerWorkspace:
            return WorkspaceBranchLifecycleSummary(
                attached_count=0,
                statuses=(),
                truncated=False,
            )
        return self._branch_lifecycle_registry.summary()

    async def create_branch(
        self,
        request: WorkspaceBranchRequest,
    ) -> WorkspaceBranchCreationResult:
        from cayu.workspaces._runner_branch import create_runner_workspace_branch

        result = await create_runner_workspace_branch(self, request)
        self._branch_lifecycle_registry.attach(result.branch)
        return result

    async def recover_branch(
        self,
        request: WorkspaceBranchRecoveryRequest,
    ) -> WorkspaceBranchRecoveryResult:
        from cayu.workspaces._runner_branch import recover_runner_workspace_branch

        result = await recover_runner_workspace_branch(self, request)
        self._branch_lifecycle_registry.attach(result.branch)
        return result

    async def read_bytes(
        self,
        path: str,
        *,
        offset: int = 0,
        max_bytes: int | None = None,
    ) -> WorkspaceReadResult:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        offset = _validate_workspace_offset(offset, owner="RunnerWorkspace")
        limit = (
            self.default_read_limit_bytes
            if max_bytes is None
            else _validate_required_limit(max_bytes, "max_bytes")
        )
        content, total_bytes, revision, digest, git_mode = await guard_read(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            offset=offset,
            limit=limit,
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )
        complete = offset == 0 and total_bytes == len(content)
        return WorkspaceReadResult(
            content=content,
            total_bytes=max(total_bytes, offset + len(content)),
            truncated=total_bytes > offset + len(content),
            offset=offset,
            # Identity describes the complete file, never one bounded page. A
            # remote guard may observe a file changing between its identity
            # snapshot and the bounded read result; do not let stale identity
            # metadata turn a valid partial page into an invalid value object.
            revision=revision if complete else None,
            sha256=digest if complete else None,
            git_mode=git_mode if complete else None,
        )

    async def write_bytes(self, path: str, content: bytes) -> None:
        """Write one file, in as many commands as the runner's stdin bound needs.

        A file that fits one command's stdin is written directly. A larger one is
        sent in parts that gather outside the workspace, and one rename then makes
        the whole file visible: until it, readers see what was there before, also
        when the write fails, is cancelled, or the process sending it dies.
        """

        await self._write_bytes(path, content, timeout_s=None, discard_on_failure=True)

    async def _write_bytes(
        self,
        path: str,
        content: bytes,
        *,
        timeout_s: float | None,
        discard_on_failure: bool,
        isolated_python: bool = False,
    ) -> None:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        if type(content) is not bytes:
            raise TypeError("Workspace write content must be bytes.")
        deadline = None if timeout_s is None else asyncio.get_running_loop().time() + timeout_s
        if self._exceeds_stdin_bound(path, content):
            await self._write_parts(
                path,
                content,
                deadline=deadline,
                discard_on_failure=discard_on_failure,
                isolated_python=isolated_python,
            )
            return
        payload = {
            "path": path,
            "content_base64": base64.b64encode(content).decode("ascii"),
        }
        try:
            await self._run_json_operation(
                "write",
                stdin=json.dumps(payload),
                output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
                timeout_s=self._remaining_exec_timeout_s(deadline),
                isolated_python=isolated_python,
            )
        except ValueError:
            # A deferred runner knows its bound only once a command has started it. A
            # command over the bound was refused before it ran, so nothing was written.
            if not self._exceeds_stdin_bound(path, content):
                raise
        else:
            return
        await self._write_parts(
            path,
            content,
            deadline=deadline,
            discard_on_failure=discard_on_failure,
            isolated_python=isolated_python,
        )

    @staticmethod
    def _remaining_exec_timeout_s(deadline: float | None) -> int | None:
        if deadline is None:
            return None
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("Workspace write deadline expired.")
        return max(1, math.ceil(remaining))

    def _exceeds_stdin_bound(self, path: str, content: bytes) -> bool:
        bound = self._runner.max_exec_stdin_bytes
        if bound is None:
            return False
        request = _stdin_request_bytes(
            _RUNNER_WORKSPACE_PROGRAM, {"path": path, "content_base64": ""}
        )
        return request + 4 * ((len(content) + 2) // 3) > bound

    async def _write_parts(
        self,
        path: str,
        content: bytes,
        *,
        deadline: float | None = None,
        discard_on_failure: bool = True,
        isolated_python: bool = False,
    ) -> None:
        bound = self._runner.max_exec_stdin_bytes
        assert bound is not None
        token = secrets.token_hex(16)
        digest = sha256(content).hexdigest()
        # The longest request around a part: the last one, at the highest offset.
        around = _stdin_request_bytes(
            _split_write_program(_RUNNER_WORKSPACE_PROGRAM),
            {
                "path": path,
                "token": token,
                "offset": len(content),
                "total_bytes": len(content),
                "content_base64": "",
                "sha256": digest,
            },
        )
        part_bytes = (bound - around) // 4 * 3
        if part_bytes <= 0:
            raise RuntimeError(
                f"The runner takes {bound} bytes of command stdin, which leaves no room for "
                "file content beside the workspace program."
            )
        try:
            for offset in range(0, len(content), part_bytes):
                part = content[offset : offset + part_bytes]
                payload: dict[str, Any] = {
                    "path": path,
                    "token": token,
                    "offset": offset,
                    "total_bytes": len(content),
                    "content_base64": base64.b64encode(part).decode("ascii"),
                }
                if offset + len(part) == len(content):
                    payload["sha256"] = digest
                await self._run_json_operation(
                    "write_part",
                    stdin=json.dumps(payload),
                    output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
                    timeout_s=self._remaining_exec_timeout_s(deadline),
                    isolated_python=isolated_python,
                )
        except BaseException as leaving:
            if not discard_on_failure:
                raise
            # Best effort: a runner that can't run this keeps only the staged parts, in
            # the guest's temporary directory, until its sandbox ends. In a task of its
            # own, so a second cancellation doesn't stop it.
            cleanup = asyncio.create_task(
                self._run_json_operation(
                    "discard_write",
                    path,
                    token,
                    output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
                )
            )
            await join_tasks((cleanup,), leaving=leaving)
            raise

    async def delete(self, path: str) -> None:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        await self._run_json_operation(
            "delete",
            path,
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )

    async def create_bytes(self, path: str, content: bytes) -> WorkspaceMutationResult:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        if type(content) is not bytes:
            raise TypeError("Workspace create content must be bytes.")
        return await guard_create(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            content=content,
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )

    async def replace_bytes(
        self,
        path: str,
        content: bytes,
        *,
        expected_revision: str,
    ) -> WorkspaceMutationResult:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        if type(content) is not bytes:
            raise TypeError("Workspace replace content must be bytes.")
        return await guard_replace(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            content=content,
            expected_revision=_validate_workspace_revision(
                expected_revision, owner="RunnerWorkspace"
            ),
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )

    async def delete_if_revision(
        self,
        path: str,
        *,
        expected_revision: str,
    ) -> WorkspaceMutationResult:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        return await guard_delete_if_revision(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            expected_revision=_validate_workspace_revision(
                expected_revision, owner="RunnerWorkspace"
            ),
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )

    async def require_absent(self, path: str) -> None:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        await guard_require_absent(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            rel_path=path,
            original_path=path,
            backend="Runner",
            python_executable=self.python_executable,
        )

    async def find_write_obstacle(
        self,
        paths: tuple[str, ...],
        *,
        removed: Collection[str] = (),
        absent: Collection[str] = (),
        conditional_writes: bool = False,
        conditional_deletes: bool = True,
        git_modes: bool = False,
    ) -> tuple[str | None, tuple[str, ...]]:
        written = sorted({_validate_relative_path(path) for path in paths})
        gone = {_validate_relative_path(path) for path in removed}
        new = {_validate_relative_path(path) for path in absent}
        for path in sorted({*written, *gone}):
            try:
                self._require_path_allowed(path)
            except WorkspacePathExcludedError:
                return path, ()
        # Each path goes with the removed files above it and below it, which its answer needs.
        related: dict[str, list[str]] = {
            path: [name for name in (*_paths_above(path), path) if name in gone] for path in written
        }
        for path in sorted(gone):
            for above in _paths_above(path):
                if above in related:
                    related[above].append(path)
        apart = sorted(gone.difference(*related.values()))
        requests = [
            (batch, sorted({name for path in batch for name in related[path]}))
            for batch in _path_batches((path, (path, *related[path])) for path in related)
        ]
        requests += [([], batch) for batch in _path_batches((path, (path,)) for path in apart)]
        found: list[str] = []
        for batch, going in requests:
            result = await self._run_json_operation(
                _WRITE_OBSTACLE_OPERATION,
                json.dumps(tuple(sorted(self._excluded_directory_keys))),
                json.dumps(self._excluded_path_regexes),
                stdin=json.dumps(
                    {
                        "paths": batch,
                        "removed": going,
                        "absent": sorted(new.intersection(batch)),
                        "conditional_writes": conditional_writes,
                        "conditional_deletes": conditional_deletes,
                        "git_modes": git_modes,
                    }
                ),
                output_limit_bytes=self._json_list_output_limit(),
            )
            obstacle, directories = result.get("obstacle"), result.get("directories")
            if not isinstance(obstacle, str | None) or type(directories) is not list:
                raise RuntimeError("Runner workspace returned an invalid write obstacle.")
            found.extend(directories)
            if obstacle is not None:
                return obstacle, tuple(found)
        return None, tuple(found)

    async def move_if_revision(
        self,
        source_path: str,
        destination_path: str,
        *,
        expected_source_revision: str,
        require_destination_absent: bool = True,
    ) -> WorkspaceMoveResult:
        if type(require_destination_absent) is not bool:
            raise TypeError("Workspace require_destination_absent must be a bool.")
        if not require_destination_absent:
            raise ValueError("Workspace moves must require an absent destination.")
        source = _validate_relative_path(source_path)
        destination = _validate_relative_path(destination_path)
        self._require_path_allowed(source)
        self._require_path_allowed(destination)
        return await guard_move_if_revision(
            self._runner,
            root=self._runner.resolve_cwd(self.cwd),
            source_rel_path=source,
            destination_rel_path=destination,
            expected_revision=_validate_workspace_revision(
                expected_source_revision,
                owner="RunnerWorkspace",
            ),
            original_source_path=source,
            original_destination_path=destination,
            backend="Runner",
            python_executable=self.python_executable,
        )

    async def list(
        self,
        pattern: str = "**/*",
        *,
        limit: int | None = None,
    ) -> WorkspaceListResult:
        pattern = validate_list_pattern(pattern)
        effective_limit = (
            self.default_list_limit if limit is None else _validate_required_limit(limit, "limit")
        )
        result = await self._run_json_operation(
            "list",
            translate_list_pattern(pattern),
            str(effective_limit),
            str(self._list_payload_limit_bytes),
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            output_limit_bytes=self._json_list_output_limit(),
        )
        validated = _validate_workspace_list_result(
            result,
            pattern=pattern,
            effective_limit=effective_limit,
            excluded_directory_keys=self._excluded_directory_keys,
            excluded_path_pattern_keys=self._excluded_path_pattern_keys,
        )
        del result
        if isinstance(validated, Exception):
            raise validated from None
        return validated

    async def prune_empty_directories(self, path: str, *, max_directories: int) -> None:
        path = _validate_relative_path(path)
        self._require_path_allowed(path)
        limit = _validate_required_limit(max_directories, "max_directories")
        await self._run_json_operation(
            "prune_empty_directories",
            path,
            str(limit),
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )

    async def list_git_entries(self, *, limit: int) -> WorkspaceGitEntryListResult:
        effective_limit = _validate_required_limit(limit, "limit")
        result = await self._run_json_operation(
            "git_entries",
            str(effective_limit),
            str(self._list_payload_limit_bytes),
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            output_limit_bytes=self._json_list_output_limit(),
        )
        validated = _validate_workspace_git_entry_result(
            result,
            effective_limit=effective_limit,
            excluded_directory_keys=self._excluded_directory_keys,
            excluded_path_pattern_keys=self._excluded_path_pattern_keys,
        )
        del result
        if isinstance(validated, Exception):
            raise validated from None
        return validated

    async def capture_content_manifest(
        self,
        *,
        max_paths: int,
        max_file_bytes: int,
        max_total_bytes: int,
    ) -> WorkspaceContentManifest:
        """Hash the complete guarded workspace in one bounded guest operation."""
        limits = tuple(
            _validate_required_limit(value, name)
            for value, name in (
                (max_paths, "max_paths"),
                (max_file_bytes, "max_file_bytes"),
                (max_total_bytes, "max_total_bytes"),
            )
        )
        result = await self._run_json_operation(
            "content_manifest",
            *(str(value) for value in limits),
            str(self._list_payload_limit_bytes),
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            output_limit_bytes=self._json_list_output_limit(),
        )
        raw_entries = result.get("entries")
        if type(raw_entries) is not list or any(type(row) is not list for row in raw_entries):
            raise RuntimeError("Workspace manifest returned invalid entries.")
        total_bytes = result.get("total_bytes")
        if type(total_bytes) is not int:
            raise RuntimeError("Workspace manifest returned invalid byte accounting.")
        manifest = WorkspaceContentManifest(
            entries=tuple(tuple(row) for row in raw_entries),
            total_bytes=total_bytes,
        )
        if (
            len(manifest.entries) > max_paths
            or manifest.total_bytes > max_total_bytes
            or any(row[2] > max_file_bytes for row in manifest.entries)
        ):
            raise RuntimeError("Workspace manifest exceeds its limits.")
        for path, *_ in manifest.entries:
            self._require_path_allowed(path)
        return manifest

    async def _capture_revision_manifest(
        self,
        *,
        max_paths: int,
        max_path_bytes: int,
        max_file_bytes: int,
        max_total_bytes: int,
    ) -> WorkspaceContentManifest | str:
        """Observe regular files in one guest call, matching list/read semantics."""
        result = await self._run_json_operation(
            "revision_manifest",
            str(_validate_required_limit(max_paths, "max_paths")),
            str(_validate_required_limit(max_file_bytes, "max_file_bytes")),
            str(_validate_required_limit(max_total_bytes, "max_total_bytes")),
            str(self._list_payload_limit_bytes),
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            str(_validate_required_limit(max_path_bytes, "max_path_bytes")),
            output_limit_bytes=self._json_list_output_limit(),
        )
        if "limit" in result:
            code = result["limit"]
            if (
                type(code) is not str
                or code
                not in {
                    "path_count_limit_exceeded",
                    "path_byte_limit_exceeded",
                    "file_byte_limit_exceeded",
                    "total_file_byte_limit_exceeded",
                    "manifest_byte_limit_exceeded",
                }
                or set(result) != {"ok", "limit"}
            ):
                raise RuntimeError("Invalid workspace revision limit evidence.")
            return code
        rows = result.get("entries")
        if type(rows) is not list or any(type(row) is not list for row in rows):
            raise RuntimeError("Invalid workspace revision manifest entries.")
        total_bytes = result.get("total_bytes")
        if type(total_bytes) is not int:
            raise RuntimeError("Invalid workspace revision byte accounting.")
        manifest = WorkspaceContentManifest(tuple(tuple(row) for row in rows), total_bytes)
        if len(manifest.entries) > max_paths or manifest.total_bytes > max_total_bytes:
            raise RuntimeError("Workspace revision manifest exceeds its limits.")
        for path, _, size, mode in manifest.entries:
            self._require_path_allowed(path)
            if (
                len(path.encode("utf-8")) > max_path_bytes
                or size > max_file_bytes
                or mode == "120000"
            ):
                raise RuntimeError("Workspace revision manifest contains an invalid file.")
        return manifest

    def _require_path_allowed(self, path: str) -> None:
        if _is_sync_bind_seal_path(path):
            raise WorkspacePathExcludedError(
                "Workspace path is reserved for internal sync metadata."
            )
        if _path_has_excluded_directory(path, self._excluded_directory_keys):
            raise WorkspacePathExcludedError("Workspace path is inside an excluded directory.")
        if _path_matches_excluded_pattern(path, self._excluded_path_pattern_keys):
            raise WorkspacePathExcludedError("Workspace path matches an excluded path pattern.")

    def _supports_sync_bind_seal(self) -> bool:
        return True

    async def _write_sync_bind_seal(self, token: str) -> None:
        content = _format_sync_bind_seal(token)
        await self._run_json_operation(
            "write_bind_seal",
            stdin=json.dumps({"content_base64": base64.b64encode(content).decode("ascii")}),
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )

    async def _read_sync_bind_seal(self) -> str | None:
        result = await self._run_json_operation(
            "read_bind_seal",
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )
        encoded = result.get("content_base64")
        if encoded is None:
            return None
        if type(encoded) is not str:
            return None
        try:
            content = base64.b64decode(encoded, validate=True)
        except Exception:
            return None
        return _parse_sync_bind_seal(content)

    async def _clear_sync_bind_seal(self, expected_token: str) -> None:
        if getattr(self._runner, "is_closed", False):
            return
        expected = _format_sync_bind_seal(expected_token)
        await self._run_json_operation(
            "clear_bind_seal",
            stdin=json.dumps({"expected_base64": base64.b64encode(expected).decode("ascii")}),
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )

    def tar_copy_policy_identity(self) -> tuple[object, ...]:
        return (
            "cayu-runner-workspace-tar-v2",
            tuple(sorted(self._excluded_directory_keys)),
            tuple(sorted(self._excluded_path_pattern_keys)),
        )

    def bounded_tar_stream_reader(self) -> BoundedTarStreamReader | None:
        return self if self._runner.binary_stream_capability() is not None else None

    def tar_stream_writer(self) -> TarStreamWriter | None:
        return self if self._runner.binary_stream_capability() is not None else None

    async def read_tar_stream(
        self,
        paths: Sequence[str],
        destination: BinaryIO,
        *,
        max_file_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_archive_bytes: int | None = None,
    ) -> TarStreamReadResult:
        """Stream one preflight-bounded uncompressed tar into a private sink."""

        runner = self._runner.binary_stream_capability()
        if runner is None:
            raise RuntimeError("RunnerWorkspace runner does not support binary streams.")
        if isinstance(destination, (str, bytes, bytearray, memoryview)) or not callable(
            getattr(destination, "write", None)
        ):
            raise TypeError("RunnerWorkspace tar destination must be a binary stream.")
        validated_paths = _validate_tar_paths(paths)
        for path in validated_paths:
            self._require_path_allowed(path)
        per_file_limit = (
            self.default_read_limit_bytes
            if max_file_bytes is None
            else _validate_required_limit(max_file_bytes, "max_file_bytes")
        )
        total_limit = _validate_optional_limit(max_total_bytes, "max_total_bytes")
        archive_limit = _validate_optional_limit(max_archive_bytes, "max_archive_bytes")
        archive_overhead_bytes = tar_archive_size_bound(0, validated_paths)
        logical_size_bound = per_file_limit * len(validated_paths)
        if total_limit is not None:
            logical_size_bound = min(logical_size_bound, total_limit)
        raw_size_bound = tar_archive_size_bound(logical_size_bound, validated_paths)
        if archive_limit is not None:
            raw_size_bound = min(raw_size_bound, archive_limit)
        payload = {
            "paths": list(validated_paths),
            "max_file_bytes": per_file_limit,
            "max_total_bytes": total_limit,
            "max_archive_bytes": archive_limit,
            "archive_overhead_bytes": archive_overhead_bytes,
        }
        command, program = _runner_workspace_command(self.python_executable, "read_tar_stream")
        result = await runner.exec_stream(
            command,
            cwd=self.cwd,
            stdin=io.BytesIO((program + json.dumps(payload)).encode("utf-8")),
            stdout=destination,
            stdout_limit_bytes=raw_size_bound,
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )
        if result.stdout_truncated:
            raise RuntimeError("Runner workspace tar exceeded its transfer limit.")
        if result.exit_code != 0:
            try:
                error_payload = _parse_json_object(result.stderr)
            except (RuntimeError, TypeError):
                raise RuntimeError(
                    f"Runner workspace operation failed with exit code {result.exit_code}: "
                    f"{result.stderr.strip()}"
                ) from None
            _raise_workspace_error(error_payload)
        archive_bytes = result.stdout_bytes
        if type(archive_bytes) is not int or archive_bytes < 0:
            raise RuntimeError("Runner workspace stream returned invalid byte accounting.")
        return TarStreamReadResult(archive_bytes=archive_bytes)

    async def read_tar_bytes(
        self,
        paths: Sequence[str],
        *,
        max_file_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_archive_bytes: int | None = None,
    ) -> bytes:
        """Read many workspace files in one runner exec as an uncompressed tar.

        This is the bulk-transfer fast path used by SyncBinding: one guest
        process archives every requested file instead of one exec per file.
        Each file is capped at ``max_file_bytes`` (``default_read_limit_bytes``
        when omitted), and their combined logical size is capped at
        ``max_total_bytes`` when provided. An oversized transfer fails before
        the guest allocates the tar buffer. ``max_archive_bytes`` independently
        caps the conservative size of the raw tar, including framing and path
        metadata.
        """

        validated_paths = _validate_tar_paths(paths)
        for path in validated_paths:
            self._require_path_allowed(path)
        per_file_limit = (
            self.default_read_limit_bytes
            if max_file_bytes is None
            else _validate_required_limit(max_file_bytes, "max_file_bytes")
        )
        total_limit = _validate_optional_limit(max_total_bytes, "max_total_bytes")
        archive_limit = _validate_optional_limit(max_archive_bytes, "max_archive_bytes")
        archive_overhead_bytes = tar_archive_size_bound(0, validated_paths)
        payload = {
            "paths": list(validated_paths),
            "max_file_bytes": per_file_limit,
            "max_total_bytes": total_limit,
            "max_archive_bytes": archive_limit,
            "archive_overhead_bytes": archive_overhead_bytes,
        }
        logical_size_bound = per_file_limit * len(validated_paths)
        if total_limit is not None:
            logical_size_bound = min(logical_size_bound, total_limit)
        raw_size_bound = (
            archive_limit
            if archive_limit is not None
            else tar_archive_size_bound(logical_size_bound, validated_paths)
        )
        result = await self._run_json_operation(
            "read_tar",
            stdin=json.dumps(payload),
            output_limit_bytes=_json_read_output_limit(raw_size_bound),
        )
        data = _decode_base64(result["tar_base64"], "tar_base64")
        if archive_limit is not None and len(data) > archive_limit:
            raise RuntimeError(f"Runner workspace tar exceeds max_archive_bytes={archive_limit}.")
        return data

    async def write_tar_bytes(self, data: bytes) -> None:
        """Write many workspace files in one runner exec from an uncompressed tar.

        Members must be regular files with workspace-relative paths; symlink,
        absolute, and ``..`` members are rejected inside the guest. Every
        member and its content is validated before the first file mutation.
        """

        if type(data) is not bytes:
            raise TypeError("Workspace tar content must be bytes.")
        payload = {"tar_base64": base64.b64encode(data).decode("ascii")}
        await self._run_json_operation(
            "write_tar",
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            stdin=json.dumps(payload),
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )

    def _require_tar_fits(self, archive_bytes: int) -> None:
        """Refuse what :meth:`write_tar_bytes` can't send, before anything is changed for it."""

        bound = self._runner.max_exec_stdin_bytes
        if bound is None:
            return
        request = _stdin_request_bytes(_RUNNER_WORKSPACE_PROGRAM, {"tar_base64": ""})
        if request + 4 * ((archive_bytes + 2) // 3) > bound:
            raise RuntimeError(
                f"A workspace tar of {archive_bytes} bytes doesn't fit in the {bound} bytes one "
                "command of this runner takes, and the runner doesn't stream."
            )

    async def write_tar_stream(self, source: BinaryIO, *, archive_bytes: int) -> None:
        """Stream a tar through runner stdin and spool it privately in the guest."""

        runner = self._runner.binary_stream_capability()
        if runner is None:
            raise RuntimeError("RunnerWorkspace runner does not support binary streams.")
        if isinstance(source, (str, bytes, bytearray, memoryview)) or not callable(
            getattr(source, "read", None)
        ):
            raise TypeError("RunnerWorkspace tar source must be a binary stream.")
        if type(archive_bytes) is not int:
            raise TypeError("RunnerWorkspace archive_bytes must be an integer.")
        if archive_bytes < 0:
            raise ValueError("RunnerWorkspace archive_bytes must be non-negative.")
        command, program = _runner_workspace_command(
            self.python_executable,
            "write_tar_stream",
            json.dumps(tuple(sorted(self._excluded_directory_keys))),
            json.dumps(self._excluded_path_regexes),
            str(archive_bytes),
        )
        result = await runner.exec_stream(
            command,
            cwd=self.cwd,
            stdin=cast("BinaryIO", _ProgramThenStream(program.encode("utf-8"), source)),
            output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
        )
        if result.stdout_truncated:
            raise RuntimeError("Runner workspace operation output exceeded its transfer limit.")
        try:
            payload = _parse_json_object(result.stdout)
        except RuntimeError:
            if result.exit_code != 0:
                raise RuntimeError(
                    f"Runner workspace operation failed with exit code {result.exit_code}: "
                    f"{result.stderr.strip() or result.stdout.strip()}"
                ) from None
            raise
        if payload.get("ok") is not True:
            _raise_workspace_error(payload)
        if result.exit_code != 0:
            raise RuntimeError(
                f"Runner workspace operation failed with exit code {result.exit_code}: "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )

    def _json_list_output_limit(self) -> int:
        return self._list_payload_limit_bytes + RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES

    async def _observe_transfer_sizes(self, paths: tuple[str, ...]) -> tuple[int, int]:
        """Return the total and largest size of regular files, measured in the guest.

        SyncBinding sizes its staging reservation from this; it reads nothing.
        """
        validated_paths = _validate_tar_paths(paths)
        for path in validated_paths:
            self._require_path_allowed(path)
        total_bytes = 0
        largest_file_bytes = 0
        batch: list[str] = []
        batch_bytes = len('{"paths": []}')
        for index, path in enumerate(validated_paths):
            batch.append(path)
            # json.dumps escapes non-ASCII and control characters. Count the
            # serialized request, including separators and its object envelope.
            batch_bytes += len(json.dumps(path)) + 2
            if (
                index + 1 < len(validated_paths)
                and batch_bytes + len(json.dumps(validated_paths[index + 1])) + 2
                <= _RUNNER_WORKSPACE_MEASURE_BATCH_BYTES
            ):
                continue
            result = await self._run_json_operation(
                "measure_files",
                stdin=json.dumps({"paths": batch}),
                output_limit_bytes=RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES,
            )
            measured_total = result.get("total_bytes")
            measured_largest = result.get("largest_file_bytes")
            if (
                type(measured_total) is not int
                or type(measured_largest) is not int
                or not 0 <= measured_largest <= measured_total
            ):
                raise RuntimeError("Runner workspace returned invalid file sizes.")
            total_bytes += measured_total
            largest_file_bytes = max(largest_file_bytes, measured_largest)
            batch = []
            batch_bytes = len('{"paths": []}')
        return total_bytes, largest_file_bytes

    async def _run_json_operation(
        self,
        operation: str,
        *args: str,
        stdin: str | None = None,
        output_limit_bytes: int,
        timeout_s: int | None = None,
        isolated_python: bool = False,
    ) -> dict[str, Any]:
        command, program = _runner_workspace_command(
            self.python_executable,
            operation,
            *args,
            isolated_python=isolated_python,
        )
        exec_kwargs: dict[str, Any] = {
            "cwd": self.cwd,
            "stdin": program + (stdin or ""),
            "output_limit_bytes": output_limit_bytes,
        }
        if timeout_s is not None:
            exec_kwargs["timeout_s"] = timeout_s
        exec_result = await self._runner.exec(command, **exec_kwargs)
        if exec_result.stdout_truncated:
            raise RuntimeError("Runner workspace operation output exceeded its transfer limit.")
        try:
            payload = _parse_json_object(exec_result.stdout)
        except RuntimeError:
            if exec_result.exit_code != 0:
                raise RuntimeError(
                    f"Runner workspace operation failed with exit code {exec_result.exit_code}: "
                    f"{exec_result.stderr.strip() or exec_result.stdout.strip()}"
                ) from None
            raise
        if payload.get("ok") is not True:
            _raise_workspace_error(payload)
        if exec_result.exit_code != 0:
            raise RuntimeError(
                f"Runner workspace operation failed with exit code {exec_result.exit_code}: "
                f"{exec_result.stderr.strip() or exec_result.stdout.strip()}"
            )
        return payload


def _runner_workspace_command(
    python_executable: str,
    *args: str,
    isolated_python: bool = False,
) -> tuple[ExecCommand, str]:
    """Return one operation's command and the program to send ahead of its stdin.

    The program embeds the descriptor guard and is close to the largest single
    argument Docker admits, so it travels on stdin behind a fixed-size
    bootstrap instead; see ``guest_program_bootstrap``.
    """

    program = _RUNNER_WORKSPACE_PROGRAM
    if args[0] in _SPLIT_WRITE_OPERATIONS:
        program = _split_write_program(program)
    elif args[0] == _WRITE_OBSTACLE_OPERATION:
        program = _program_with(program, _WRITE_OBSTACLE_SOURCE)
    elif args[0] in _SYNC_BIND_SEAL_OPERATIONS:
        program = _SYNC_BIND_SEAL_PROGRAM
    python_flags = ("-I", "-c") if isolated_python else ("-c",)
    command = ExecCommand.process(
        python_executable,
        *python_flags,
        guest_program_bootstrap(program),
        *args,
    )
    return command, program


def _split_write_program(program: str) -> str:
    """The workspace program with the split-write operations in place of ``main()``."""

    return _program_with(program, _SPLIT_WRITE_SOURCE)


def _paths_above(path: str) -> list[str]:
    return [path[:at] for at, character in enumerate(path) if character == "/"]


def _path_batches(paths: Iterable[tuple[str, tuple[str, ...]]]) -> Iterator[list[str]]:
    """The first of each pair, in requests whose second ones a runner's command input holds."""

    batch: list[str] = []
    size = 0
    for path, sent in paths:
        added = sum(len(json.dumps(name)) + 2 for name in sent)
        if batch and size + added > _RUNNER_WORKSPACE_MEASURE_BATCH_BYTES:
            yield batch
            batch, size = [], 0
        batch.append(path)
        size += added
    if batch:
        yield batch


def _program_with(program: str, operations: str) -> str:
    """The workspace program with ``operations`` in place of ``main()``."""

    functions = program.removesuffix("\nmain()\n")
    if functions == program:
        raise RuntimeError("The runner workspace program must end by calling main().")
    return functions + operations


def _stdin_request_bytes(program: str, payload: dict[str, Any]) -> int:
    """The stdin bytes of a JSON operation: the program, then the request."""

    return len(program.encode("utf-8")) + len(json.dumps(payload))


class _ProgramThenStream(io.RawIOBase):
    """Read ``program``, then ``source``, never more of either than asked.

    The guest bootstrap takes exactly the program's length, and the tar stream
    carries its own declared length, so neither is read as the other. The
    caller keeps ownership of ``source``; closing this reader leaves it open.
    """

    def __init__(self, program: bytes, source: BinaryIO) -> None:
        super().__init__()
        self._program = program
        self._offset = 0
        self._source = source

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int | None:
        view = memoryview(buffer).cast("B")
        if self._offset < len(self._program):
            chunk = self._program[self._offset : self._offset + len(view)]
            self._offset += len(chunk)
        else:
            chunk = self._source.read(len(view))
            if chunk is None:
                return None
        view[: len(chunk)] = chunk
        return len(chunk)


def _inherits_runner_methods(workspace: RunnerWorkspace, *names: str) -> bool:
    return all(getattr(type(workspace), name) is getattr(RunnerWorkspace, name) for name in names)


def _validate_optional_cwd(cwd: str | None) -> str | None:
    if cwd is None:
        return None
    value = require_nonblank(cwd, "cwd")
    if posixpath.isabs(value):
        raise ValueError("RunnerWorkspace cwd must be relative to the runner root.")
    normalized = posixpath.normpath(value)
    if normalized == ".":
        return None
    if normalized == ".." or normalized.startswith("../"):
        raise ValueError("RunnerWorkspace cwd escapes the runner root.")
    return normalized


def _validate_relative_path(path: str) -> str:
    return _validate_workspace_relative_path(path)


def _validate_workspace_list_result(
    result: dict[str, Any],
    *,
    pattern: str,
    effective_limit: int,
    excluded_directory_keys: frozenset[str],
    excluded_path_pattern_keys: tuple[str, ...],
) -> WorkspaceListResult | TypeError | ValueError:
    paths = result.get("paths")
    total_count = result.get("total_count")
    if type(paths) is not list:
        return TypeError("Runner workspace list returned invalid paths.")
    if type(total_count) is not int:
        return TypeError("Runner workspace list returned invalid total_count.")

    validated_paths: list[str] = []
    for path in paths:
        if type(path) is not str:
            return TypeError("Runner workspace list returned a non-string path.")
        try:
            path = require_durable_text(path, "Runner workspace list path")
            normalized = _validate_relative_path(path)
        except (TypeError, ValueError):
            return ValueError("Runner workspace list returned an invalid path.")
        if path != normalized:
            return ValueError("Runner workspace list returned a non-normalized path.")
        if _path_has_excluded_directory(path, excluded_directory_keys):
            return ValueError("Runner workspace list returned an excluded path.")
        if _path_matches_excluded_pattern(path, excluded_path_pattern_keys):
            return ValueError("Runner workspace list returned an excluded path.")
        validated_paths.append(path)

    if len(set(validated_paths)) != len(validated_paths):
        return ValueError("Runner workspace list returned duplicate paths.")
    if validated_paths != sorted(validated_paths):
        return ValueError("Runner workspace list returned paths in non-deterministic order.")
    if any(not matches_list_pattern(path, pattern) for path in validated_paths):
        return ValueError("Runner workspace list returned a path outside the requested pattern.")
    if total_count < 0:
        return ValueError("Runner workspace list returned a negative total_count.")
    if total_count > MAX_DURABLE_JSON_INTEGER:
        return ValueError("Runner workspace list returned an oversized total_count.")
    if total_count < len(validated_paths):
        return ValueError("Runner workspace list total_count is smaller than its paths.")
    if len(validated_paths) > effective_limit:
        return ValueError("Runner workspace list returned more paths than the effective limit.")

    return WorkspaceListResult(
        paths=tuple(validated_paths),
        total_count=total_count,
        truncated=total_count > len(validated_paths),
    )


def _validate_workspace_git_entry_result(
    result: dict[str, Any],
    *,
    effective_limit: int,
    excluded_directory_keys: frozenset[str],
    excluded_path_pattern_keys: tuple[str, ...],
) -> WorkspaceGitEntryListResult | TypeError | ValueError:
    raw_entries = result.get("entries")
    total_count = result.get("total_count")
    truncated = result.get("truncated")
    if type(raw_entries) is not list or type(total_count) is not int or type(truncated) is not bool:
        return TypeError("Runner workspace returned invalid Git entry evidence.")
    entries: list[WorkspaceGitEntry] = []
    for raw_entry in raw_entries:
        if type(raw_entry) is not dict or set(raw_entry) != {
            "path",
            "git_mode",
            "symlink_target_sha256",
            "symlink_target_bytes",
        }:
            return TypeError("Runner workspace returned an invalid Git entry.")
        path = raw_entry.get("path")
        if type(path) is not str:
            return TypeError("Runner workspace returned an invalid Git entry path.")
        try:
            path = require_durable_text(path, "Runner workspace Git entry path")
            normalized = _validate_relative_path(path)
            entry = WorkspaceGitEntry(
                path=path,
                git_mode=raw_entry.get("git_mode"),
                symlink_target_sha256=raw_entry.get("symlink_target_sha256"),
                symlink_target_bytes=raw_entry.get("symlink_target_bytes"),
            )
        except (TypeError, ValueError):
            return ValueError("Runner workspace returned invalid Git entry evidence.")
        if (
            path != normalized
            or _path_has_excluded_directory(path, excluded_directory_keys)
            or _path_matches_excluded_pattern(path, excluded_path_pattern_keys)
        ):
            return ValueError("Runner workspace returned an inadmissible Git entry path.")
        entries.append(entry)
    if total_count < len(entries) or total_count > effective_limit + 1:
        return ValueError("Runner workspace returned an invalid Git entry count.")
    if len(entries) > effective_limit or (not truncated and total_count != len(entries)):
        return ValueError("Runner workspace returned inconsistent Git entry truncation.")
    try:
        return WorkspaceGitEntryListResult(
            entries=tuple(entries),
            total_count=total_count,
            truncated=truncated,
        )
    except (TypeError, ValueError) as exc:
        return type(exc)("Runner workspace returned invalid Git entry evidence.")


def _validate_required_limit(value: int, field_name: str) -> int:
    return _validate_workspace_positive_limit(value, field_name, owner="RunnerWorkspace")


def _validate_optional_limit(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    return _validate_required_limit(value, field_name)


def _validate_excluded_directory_names(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str | bytes):
        raise TypeError("RunnerWorkspace excluded_directory_names must be an iterable of strings.")
    try:
        names = tuple(values)
    except TypeError as exc:
        raise TypeError(
            "RunnerWorkspace excluded_directory_names must be an iterable of strings."
        ) from exc
    normalized: dict[str, str] = {}
    for index, name in enumerate(names):
        value = require_clean_nonblank(name, f"excluded_directory_names[{index}]")
        if value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError(
                "RunnerWorkspace excluded directory names must be single path segments."
            )
        key = _directory_name_key(value)
        if key in normalized:
            raise ValueError(
                "RunnerWorkspace excluded directory names must be case-insensitively unique."
            )
        normalized[key] = value
    return tuple(normalized[key] for key in sorted(normalized))


def _validate_excluded_path_patterns(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str | bytes):
        raise TypeError("RunnerWorkspace excluded_path_patterns must be an iterable of strings.")
    try:
        patterns = tuple(values)
    except TypeError as exc:
        raise TypeError(
            "RunnerWorkspace excluded_path_patterns must be an iterable of strings."
        ) from exc
    normalized: dict[str, str] = {}
    for index, pattern in enumerate(patterns):
        value = require_clean_nonblank(pattern, f"excluded_path_patterns[{index}]")
        require_durable_text(value, f"excluded_path_patterns[{index}]")
        if "\\" in value:
            raise ValueError("RunnerWorkspace excluded path patterns must use POSIX separators.")
        value = validate_list_pattern(value)
        key = _normalized_exclusion_path(value)
        if key in normalized:
            raise ValueError(
                "RunnerWorkspace excluded path patterns must be case-insensitively unique."
            )
        normalized[key] = value
    return tuple(normalized[key] for key in sorted(normalized))


def _path_has_excluded_directory(path: str, excluded_directory_keys: frozenset[str]) -> bool:
    return any(_directory_name_key(part) in excluded_directory_keys for part in path.split("/"))


def _directory_name_key(value: str) -> str:
    return value.rstrip(" .").casefold()


def _normalized_exclusion_path(value: str) -> str:
    return "/".join(
        part.rstrip(" .").casefold()
        for part in value.replace("\\", "/").split("/")
        if part not in {"", "."}
    )


def _path_matches_excluded_pattern(
    path: str,
    excluded_path_pattern_keys: tuple[str, ...],
) -> bool:
    normalized_parts = tuple(part for part in _normalized_exclusion_path(path).split("/") if part)
    return any(
        matches_list_pattern("/".join(normalized_parts[:end]), pattern)
        for pattern in excluded_path_pattern_keys
        for end in range(1, len(normalized_parts) + 1)
    )


def _validate_tar_paths(paths: Sequence[str]) -> tuple[str, ...]:
    if isinstance(paths, str) or not isinstance(paths, Sequence):
        raise TypeError("RunnerWorkspace read_tar_bytes paths must be a sequence of strings.")
    if not paths:
        raise ValueError("RunnerWorkspace read_tar_bytes requires at least one path.")
    return tuple(_validate_relative_path(path) for path in paths)


def _json_read_output_limit(max_bytes: int) -> int:
    return (4 * ((max_bytes + 2) // 3)) + RUNNER_WORKSPACE_SCRIPT_OUTPUT_OVERHEAD_BYTES


def _decode_base64(value: Any, field_name: str) -> bytes:
    if type(value) is not str:
        raise TypeError(f"Runner workspace returned invalid {field_name}.")
    return base64.b64decode(value.encode("ascii"), validate=True)


def _parse_json_object(stdout: str) -> dict[str, Any]:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Runner workspace operation returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise TypeError("Runner workspace operation returned invalid JSON object.")
    return payload


def _raise_workspace_error(payload: dict[str, Any]) -> None:
    error_type = payload.get("error_type")
    message = payload.get("message")
    if type(message) is not str or not message:
        message = "Runner workspace operation failed."
    if error_type == "not_found":
        raise FileNotFoundError(message)
    if error_type in {"invalid_path", "invalid_pattern"}:
        raise ValueError(message)
    if error_type == "not_file":
        raise IsADirectoryError(message)
    raise RuntimeError(message)
