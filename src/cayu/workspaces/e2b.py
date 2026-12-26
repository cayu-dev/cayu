from __future__ import annotations

import math
import posixpath
from typing import Any

from cayu._validation import require_clean_nonblank, require_positive_finite_seconds
from cayu.runners import DEFAULT_E2B_CWD, E2BWorkspaceCapability, Runner, RunnerClosedError
from cayu.tools.files import MAX_READ_LIMIT_BYTES
from cayu.workspaces._guest_guard import (
    guard_create,
    guard_delete,
    guard_delete_if_revision,
    guard_move_if_revision,
    guard_read,
    guard_replace,
    guard_require_absent,
    guard_write,
)
from cayu.workspaces.base import (
    RunnerBoundWorkspace,
    WorkspaceListResult,
    WorkspaceMoveResult,
    WorkspaceMutationResult,
    WorkspaceReadResult,
    _validate_absolute_guest_root,
    _validate_workspace_offset,
    _validate_workspace_positive_limit,
    _validate_workspace_relative_path,
    _validate_workspace_revision,
    _WorkspaceListCollector,
    matches_list_pattern,
    validate_list_pattern,
)

DEFAULT_E2B_WORKSPACE_READ_LIMIT_BYTES = MAX_READ_LIMIT_BYTES
DEFAULT_E2B_WORKSPACE_LIST_LIMIT = 500
DEFAULT_E2B_WORKSPACE_LIST_DEPTH = 64


class E2BWorkspace(RunnerBoundWorkspace):
    """Workspace backed by an E2B sandbox.

    ``read_bytes``/``write_bytes``/``delete`` run through a guest-side guard
    program (see :mod:`cayu.workspaces._guest_guard`) that resolves and opens
    every path component atomically with ``O_NOFOLLOW`` inside the sandbox, so
    a co-resident guest process cannot race a host-side symlink check
    (TOCTOU). Those operations require ``python3`` inside the guest and run as
    the runner's default exec user (the ``user`` override applies only to
    ``list``). ``list`` uses E2B's native filesystem API and is advisory:
    symlinked entries are skipped best-effort, and any subsequent read is
    re-checked by the guard. If the native traversal reaches
    ``default_list_depth``, the result is explicitly marked incomplete because
    the SDK does not report whether deeper entries were omitted.
    """

    def __init__(
        self,
        runner: Runner,
        *,
        root: str = DEFAULT_E2B_CWD,
        workspace_id: str | None = None,
        default_read_limit_bytes: int = DEFAULT_E2B_WORKSPACE_READ_LIMIT_BYTES,
        default_list_limit: int = DEFAULT_E2B_WORKSPACE_LIST_LIMIT,
        default_list_depth: int = DEFAULT_E2B_WORKSPACE_LIST_DEPTH,
        user: str | None = None,
        request_timeout_s: float | None = None,
    ) -> None:
        if not isinstance(runner, Runner):
            raise TypeError("E2BWorkspace runner must be a Runner.")
        request_timeout_s = _validate_optional_timeout(request_timeout_s)
        capability = runner.workspace_capability(E2BWorkspaceCapability)
        if capability is None:
            raise TypeError("E2BWorkspace runner does not expose E2BWorkspaceCapability.")
        self._runner = runner
        self._capability = capability
        self.root = _validate_guest_root(root)
        self.default_read_limit_bytes = _validate_required_limit(
            default_read_limit_bytes,
            "default_read_limit_bytes",
        )
        self.default_list_limit = _validate_required_limit(default_list_limit, "default_list_limit")
        self.default_list_depth = _validate_required_limit(default_list_depth, "default_list_depth")
        self.user = _validate_optional_user(user)
        self.request_timeout_s = request_timeout_s
        if workspace_id is None:
            self.id = f"e2b:{capability.sandbox_id}:{self.root}"
        else:
            self.id = require_clean_nonblank(workspace_id, "workspace_id")
        self.workspace_id_explicit = workspace_id is not None

    @property
    def resource_key(self) -> tuple[object, ...] | None:
        return ("runner", self._capability.resource_key, str(self.root))

    def is_bound_to_runner(self, runner: Runner) -> bool:
        return self._runner is runner

    def _control_plane_runner(self) -> Runner:
        return self._runner

    @property
    def runner_cwd(self) -> str:
        return self.root

    @property
    def bound_runner_resource_key(self) -> tuple[object, ...]:
        return self._capability.resource_key

    def bounded_read_limit(self, max_bytes: int) -> int:
        return min(
            self.default_read_limit_bytes,
            _validate_required_limit(max_bytes, "max_bytes"),
        )

    async def read_bytes(
        self,
        path: str,
        *,
        offset: int = 0,
        max_bytes: int | None = None,
    ) -> WorkspaceReadResult:
        rel_path = self._contained_rel_path(path)
        offset = _validate_workspace_offset(offset, owner="E2BWorkspace")
        content, total_bytes, revision, digest, git_mode = await guard_read(
            self._runner,
            root=self.root,
            rel_path=rel_path,
            offset=offset,
            limit=self._effective_read_limit(max_bytes),
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )
        return WorkspaceReadResult(
            content=content,
            total_bytes=max(total_bytes, len(content)),
            truncated=total_bytes > offset + len(content),
            offset=offset,
            revision=revision,
            sha256=digest,
            git_mode=git_mode,
        )

    async def write_bytes(self, path: str, content: bytes) -> None:
        rel_path = self._contained_rel_path(path)
        if type(content) is not bytes:
            raise TypeError("Workspace write content must be bytes.")
        await guard_write(
            self._runner,
            root=self.root,
            rel_path=rel_path,
            content=content,
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

    async def delete(self, path: str) -> None:
        rel_path = self._contained_rel_path(path)
        await guard_delete(
            self._runner,
            root=self.root,
            rel_path=rel_path,
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

    async def create_bytes(self, path: str, content: bytes) -> WorkspaceMutationResult:
        if type(content) is not bytes:
            raise TypeError("Workspace create content must be bytes.")
        return await guard_create(
            self._runner,
            root=self.root,
            rel_path=self._contained_rel_path(path),
            content=content,
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

    async def replace_bytes(
        self,
        path: str,
        content: bytes,
        *,
        expected_revision: str,
    ) -> WorkspaceMutationResult:
        if type(content) is not bytes:
            raise TypeError("Workspace replace content must be bytes.")
        return await guard_replace(
            self._runner,
            root=self.root,
            rel_path=self._contained_rel_path(path),
            content=content,
            expected_revision=_validate_workspace_revision(expected_revision, owner="E2BWorkspace"),
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

    async def delete_if_revision(
        self,
        path: str,
        *,
        expected_revision: str,
    ) -> WorkspaceMutationResult:
        return await guard_delete_if_revision(
            self._runner,
            root=self.root,
            rel_path=self._contained_rel_path(path),
            expected_revision=_validate_workspace_revision(expected_revision, owner="E2BWorkspace"),
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

    async def require_absent(self, path: str) -> None:
        relative = self._contained_rel_path(path)
        await guard_require_absent(
            self._runner,
            root=self.root,
            rel_path=relative,
            original_path=path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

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
        return await guard_move_if_revision(
            self._runner,
            root=self.root,
            source_rel_path=self._contained_rel_path(source_path),
            destination_rel_path=self._contained_rel_path(destination_path),
            expected_revision=_validate_workspace_revision(
                expected_source_revision,
                owner="E2BWorkspace",
            ),
            original_source_path=source_path,
            original_destination_path=destination_path,
            backend="E2B",
            timeout_s=self._guard_timeout_s(),
        )

    async def list(
        self,
        pattern: str = "**/*",
        *,
        limit: int | None = None,
    ) -> WorkspaceListResult:
        if self._runner.is_closed:
            raise RunnerClosedError(f"{type(self._runner).__name__} is closed.")
        pattern = validate_list_pattern(pattern)
        effective_limit = (
            self.default_list_limit if limit is None else _validate_required_limit(limit, "limit")
        )
        await self._reject_symlink_path(self.root, allow_missing_suffix=False)
        try:
            entries = await self._capability.list_entries(
                self.root,
                depth=self.default_list_depth,
                user=self.user,
                request_timeout_s=self.request_timeout_s,
            )
        except Exception as exc:
            if _is_path_not_found_error(exc):
                raise FileNotFoundError(f"Workspace path not found: {self.root}") from exc
            raise RuntimeError(f"Failed to list E2B workspace path: {self.root}") from exc

        collector = _WorkspaceListCollector(effective_limit)
        depth_incomplete = False
        for entry in entries:
            entry_type = _entry_type(entry)
            if _is_symlink(entry):
                continue
            guest_path = _entry_guest_path(getattr(entry, "path", None))
            if guest_path is None or not _is_same_or_child(guest_path, self.root):
                continue
            rel_path = posixpath.relpath(guest_path, self.root)
            if entry_type == "dir":
                if _relative_path_depth(rel_path) >= self.default_list_depth:
                    depth_incomplete = True
                continue
            if entry_type != "file":
                continue
            if matches_list_pattern(rel_path, pattern):
                collector.add(rel_path)
        result = collector.result()
        if not depth_incomplete:
            return result
        return WorkspaceListResult(
            paths=result.paths,
            total_count=None,
            truncated=True,
        )

    def resolve(self, path: str) -> str:
        rel_path = _validate_relative_path(path)
        resolved = posixpath.normpath(posixpath.join(self.root, rel_path))
        if not _is_same_or_child(resolved, self.root):
            raise ValueError("Workspace path escapes the workspace root.")
        return resolved

    def _contained_rel_path(self, path: str) -> str:
        return posixpath.relpath(self.resolve(path), self.root)

    def _guard_timeout_s(self) -> int | None:
        if self.request_timeout_s is None:
            return None
        return max(1, math.ceil(self.request_timeout_s))

    def _effective_read_limit(self, max_bytes: int | None) -> int:
        if max_bytes is None:
            return self.default_read_limit_bytes
        return _validate_required_limit(max_bytes, "max_bytes")

    async def _reject_symlink_path(self, guest_path: str, *, allow_missing_suffix: bool) -> None:
        current = "/"
        parts = [part for part in guest_path.split("/") if part]
        for part in parts:
            current = posixpath.join(current, part)
            try:
                info = await self._capability.get_info(
                    current,
                    user=self.user,
                    request_timeout_s=self.request_timeout_s,
                )
            except Exception as exc:
                if allow_missing_suffix and _is_path_not_found_error(exc):
                    return
                if _is_path_not_found_error(exc):
                    raise FileNotFoundError(f"Workspace path not found: {guest_path}") from exc
                raise RuntimeError(f"Failed to inspect E2B workspace path: {current}") from exc
            if _is_symlink(info):
                raise ValueError("Workspace path escapes the workspace root.")


def _entry_guest_path(entry_path: Any) -> str | None:
    if type(entry_path) is not str or not entry_path:
        return None
    if not posixpath.isabs(entry_path):
        return None
    return posixpath.normpath(entry_path)


def _relative_path_depth(path: str) -> int:
    if path in {"", "."}:
        return 0
    return len(tuple(part for part in path.split("/") if part))


def _entry_type(entry: Any) -> str | None:
    value = getattr(entry, "type", None)
    if type(value) is str:
        return value
    enum_value = getattr(value, "value", None)
    if type(enum_value) is str:
        return enum_value
    return None


def _is_symlink(entry: Any) -> bool:
    symlink_target = getattr(entry, "symlink_target", None)
    return type(symlink_target) is str and bool(symlink_target)


def _validate_guest_root(path: str) -> str:
    return _validate_absolute_guest_root(path, owner="E2BWorkspace")


def _validate_relative_path(path: str) -> str:
    return _validate_workspace_relative_path(path)


def _validate_required_limit(value: int, field_name: str) -> int:
    return _validate_workspace_positive_limit(value, field_name, owner="E2BWorkspace")


def _validate_optional_user(user: str | None) -> str | None:
    if user is None:
        return None
    return require_clean_nonblank(user, "user")


def _validate_optional_timeout(timeout_s: float | None) -> float | None:
    if timeout_s is None:
        return None
    return require_positive_finite_seconds(timeout_s, "E2BWorkspace request_timeout_s")


def _is_same_or_child(path: str, root: str) -> bool:
    if root == "/":
        return posixpath.isabs(path)
    return path == root or path.startswith(f"{root.rstrip('/')}/")


def _is_path_not_found_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    return type(exc).__name__ in {"FileNotFoundException", "PathNotFoundError"}
