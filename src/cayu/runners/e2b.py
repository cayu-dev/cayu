from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import importlib
import posixpath
import shlex
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal, cast
from uuid import uuid4

from cayu._exception_groups import add_exception_note_safely, exception_tree_contains
from cayu._task_wait import (
    await_shielded_task_outcome,
    capture_awaitable_outcome,
    restore_task_cancellation_requests,
)
from cayu._validation import (
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_positive_finite_seconds,
)
from cayu.extensions.runners import (
    DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
    RUNNER_CLEANUP_ARTIFACT_TYPE,
    RedactedOutputCapture,
    RunnerCleanupResult,
    cleanup_runner_command_with_diagnostic,
    copy_runner_env,
    remove_runner_env,
    validate_cancel_timeout,
    validate_output_limit,
    validate_runner_cleanup_policy,
    validate_stdin,
    validate_timeout,
)
from cayu.runners import (
    DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
    DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
    RunnerCleanupPolicy,
)
from cayu.runners._creation_cleanup import (
    CreationCleanupProgress,
    drain_creation_cleanups,
    require_creation_cleanup_settled,
    retain_creation_cleanup,
    settle_creation_cleanup,
)
from cayu.runners.base import (
    DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ExecCommand,
    ExecResult,
    RemoteWorkspaceBranchCapability,
    Runner,
    RunnerClosedError,
    RunnerExecutionError,
    RunnerWorkspaceCapability,
    RunnerWorkspaceCapabilityT,
    _clean_runner_preflight,
    _clear_preflight_traceback_frames,
    _contains_runner_fatal_signal,
    attach_cancellation_artifacts,
    copy_exec_command,
    runner_execution_error,
)
from cayu.vaults import SecretRedactor

DEFAULT_E2B_CWD = "/home/user/workspace"
E2B_SANDBOX_ID_MAX_BYTES = 256
E2B_LATE_START_CLEANUP_TIMEOUT_MULTIPLIER = 4.0
DEFAULT_E2B_HANDOFF_TIMEOUT_SECONDS = 120.0
DEFAULT_E2B_HANDOFF_CLEANUP_TIMEOUT_SECONDS = 15.0
DEFAULT_E2B_PROTECTED_FILE_MAX_BYTES = 64 * 1024 * 1024
_E2B_GUEST_HANDOFF_METADATA_KEY = "cayu_guest_handoff_id"
_E2B_HANDOFF_RECONCILIATION_TIMEOUT = (
    "E2B guest handoff allocation reconciliation remained ambiguous."
)
_E2B_CONNECTION_OPTION_KEYS = frozenset(
    {
        "api_headers",
        "api_key",
        "api_url",
        "debug",
        "domain",
        "headers",
        "proxy",
        "request_timeout",
        "sandbox_url",
    }
)
_E2B_PROVISIONER_CONSTRUCTION_TOKEN = object()
_E2B_HANDOFF_COMMAND_ENV = {
    "BASH_ENV": "/dev/null",
    "ENV": "/dev/null",
    "IFS": " \t\n",
    "LD_LIBRARY_PATH": "",
    "LD_PRELOAD": "",
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "PYTHONHOME": "",
    "PYTHONNOUSERSITE": "1",
    "PYTHONPATH": "",
    "PYTHONSAFEPATH": "1",
}

E2BCloseAction = Literal["kill", "detach", "none"]
E2BGuestHandoffPhase = Literal[
    "hardening",
    "bootstrap",
    "guest_setup",
    "guest_probe",
    "verification",
]

_HARDEN_GUEST_SCRIPT = r"""
set -eu
test "$(id -u)" -eq 0
test -x /usr/sbin/iptables
guest="$CAYU_GUEST_USER"
id "$guest" >/dev/null
/usr/sbin/iptables -I OUTPUT 1 -d 169.254.169.254/32 -j REJECT
for group in sudo wheel; do
  if id -nG "$guest" | tr ' ' '\n' | grep -qx "$group"; then
    gpasswd -d "$guest" "$group"
  fi
done
for path in /usr/bin/sudo /bin/su /usr/bin/su; do
  if [ -e "$path" ]; then
    chown root:root "$path"
    chmod 0700 "$path"
  fi
done
""".strip()

_VERIFY_GUEST_HANDOFF_SCRIPT = r"""
set -u
if [ "$(id -u)" -eq 0 ]; then
  exit 41
fi
if [ "$(id -un)" != "$CAYU_GUEST_USER" ]; then
  exit 46
fi
if command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
  exit 42
fi
if command -v su >/dev/null 2>&1 && su -c true root >/dev/null 2>&1; then
  exit 43
fi
if /usr/sbin/iptables -D OUTPUT -d 169.254.169.254/32 -j REJECT >/dev/null 2>&1; then
  exit 44
fi
python3 - <<'PY'
import socket
try:
    connection = socket.create_connection(("169.254.169.254", 80), timeout=1)
except OSError:
    raise SystemExit(0)
connection.close()
raise SystemExit(45)
PY
""".strip()

_INSTALL_PROTECTED_DIRECTORY_SCRIPT = r"""
import os
import stat

path = os.environ["CAYU_PROTECTED_PATH"]
mode = int(os.environ["CAYU_PROTECTED_MODE"], 8)
allow_existing_exact = os.environ.get("CAYU_PROTECTED_ALLOW_EXISTING_EXACT") == "1"
parts = [part for part in path.split("/") if part]
current = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    for index, part in enumerate(parts):
        final = index == len(parts) - 1
        created = False
        if final:
            try:
                os.mkdir(part, mode, dir_fd=current)
                created = True
            except FileExistsError:
                if not allow_existing_exact:
                    raise
            child = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=current,
            )
        else:
            try:
                child = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=current,
                )
            except FileNotFoundError:
                os.mkdir(part, 0o755, dir_fd=current)
                child = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=current,
                )
        info = os.fstat(child)
        if info.st_uid != 0 or stat.S_IMODE(info.st_mode) & 0o022:
            raise PermissionError("protected path has a guest-writable or non-root ancestor")
        if final:
            if created:
                os.fchown(child, 0, 0)
                os.fchmod(child, mode)
            elif stat.S_IMODE(info.st_mode) != mode:
                raise PermissionError("existing protected directory metadata differs")
        os.close(current)
        current = child
finally:
    os.close(current)
""".strip()

_INSTALL_PROTECTED_FILE_SCRIPT = r"""
import os
import stat

path = os.environ["CAYU_PROTECTED_PATH"]
stage = os.environ["CAYU_PROTECTED_STAGE"]
mode = int(os.environ["CAYU_PROTECTED_MODE"], 8)
allow_existing_exact = os.environ.get("CAYU_PROTECTED_ALLOW_EXISTING_EXACT") == "1"
parts = [part for part in path.split("/") if part]
current = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
try:
    for part in parts[:-1]:
        try:
            child = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=current,
            )
        except FileNotFoundError:
            os.mkdir(part, 0o755, dir_fd=current)
            child = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=current,
            )
        info = os.fstat(child)
        if info.st_uid != 0 or stat.S_IMODE(info.st_mode) & 0o022:
            raise PermissionError("protected path has a guest-writable or non-root ancestor")
        os.close(current)
        current = child
    source = os.open(stage, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        try:
            target = os.open(
                parts[-1],
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                mode,
                dir_fd=current,
            )
        except FileExistsError:
            if not allow_existing_exact:
                raise
            target = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=current)
            try:
                info = os.fstat(target)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != 0
                    or stat.S_IMODE(info.st_mode) != mode
                    or info.st_nlink != 1
                ):
                    raise PermissionError("existing protected file metadata differs")
                while True:
                    source_chunk = os.read(source, 1024 * 1024)
                    target_chunk = os.read(target, 1024 * 1024)
                    if source_chunk != target_chunk:
                        raise PermissionError("existing protected file content differs")
                    if not source_chunk:
                        break
            finally:
                os.close(target)
        else:
            try:
                while chunk := os.read(source, 1024 * 1024):
                    view = memoryview(chunk)
                    while view:
                        written = os.write(target, view)
                        view = view[written:]
                os.fchown(target, 0, 0)
                os.fchmod(target, mode)
                os.fsync(target)
            finally:
                os.close(target)
    finally:
        os.close(source)
finally:
    os.close(current)
    try:
        os.unlink(stage)
    except FileNotFoundError:
        pass
""".strip()

_VERIFY_PROTECTED_ASSET_MUTATION_SCRIPT = r"""
set -u
path="$CAYU_PROTECTED_PATH"
kind="$CAYU_PROTECTED_KIND"
tmp="$(mktemp /tmp/cayu-protected.XXXXXX)"
if [ "$kind" = "file" ]; then
  if printf x >>"$path" 2>/dev/null; then exit 53; fi
  if rm -f -- "$path" 2>/dev/null; then exit 54; fi
  if mv -- "$path" "$path.cayu-moved" 2>/dev/null; then exit 55; fi
  if mv -f -- "$tmp" "$path" 2>/dev/null; then exit 56; fi
else
  if touch -- "$path/cayu-write-probe" 2>/dev/null; then exit 57; fi
  if rmdir -- "$path" 2>/dev/null; then exit 58; fi
  if mv -- "$path" "$path.cayu-moved" 2>/dev/null; then exit 59; fi
fi
rm -f -- "$tmp"
""".strip()

_VERIFY_PROTECTED_ASSET_METADATA_SCRIPT = r"""
set -u
path="$CAYU_PROTECTED_PATH"
expected_mode="$CAYU_PROTECTED_MODE"
test "$(stat -c %u -- "$path")" = "0" || exit 51
test "$(stat -c %a -- "$path")" = "$expected_mode" || exit 52
""".strip()


class E2BGuestHandoffError(RuntimeError):
    """A secret-safe failure while establishing the E2B guest boundary."""

    def __init__(
        self,
        *,
        phase: E2BGuestHandoffPhase,
        reason: str,
        exit_code: int | None = None,
    ) -> None:
        self.phase = phase
        self.reason = require_clean_nonblank(reason, "reason")
        self.exit_code = exit_code
        detail = f" (exit_code={exit_code})" if exit_code is not None else ""
        super().__init__(f"E2B guest handoff {phase} failed: {self.reason}{detail}.")


class _E2BHandoffRollbackCancelledError(RuntimeError):
    """Rollback stopped itself without a supervising cancellation request."""


@dataclass(frozen=True)
class _E2BProtectedAsset:
    path: str
    mode: int
    kind: Literal["file", "directory"]


class E2BGuestProvisioner:
    """Short-lived typed root capability issued during trusted E2B bootstrap.

    Instances are created only by :meth:`E2BRunner.create_hardened` and are
    sealed before guest callbacks run. The capability intentionally exposes no
    arbitrary root command or native filesystem handle.
    """

    def __init__(
        self,
        sandbox: Any,
        *,
        default_cwd: str,
        guest_user: str,
        operation_timeout_s: float,
        max_file_bytes: int,
        allow_existing_exact: bool = False,
        _construction_token: object | None = None,
    ) -> None:
        if _construction_token is not _E2B_PROVISIONER_CONSTRUCTION_TOKEN:
            raise TypeError("E2BGuestProvisioner is issued only by E2BRunner.create_hardened().")
        self._sandbox = sandbox
        self._default_cwd = default_cwd
        self._guest_user = guest_user
        self._operation_timeout_s = operation_timeout_s
        self._max_file_bytes = max_file_bytes
        self._allow_existing_exact = allow_existing_exact
        self._lock = asyncio.Lock()
        self._sealed = False
        self._assets: list[_E2BProtectedAsset] = []
        self._staging_root = f"/root/.cayu-handoff-{uuid4().hex}"

    @classmethod
    def _create(
        cls,
        sandbox: Any,
        *,
        default_cwd: str,
        guest_user: str,
        operation_timeout_s: float,
        max_file_bytes: int,
        allow_existing_exact: bool = False,
    ) -> E2BGuestProvisioner:
        return cls(
            sandbox,
            default_cwd=default_cwd,
            guest_user=guest_user,
            operation_timeout_s=operation_timeout_s,
            max_file_bytes=max_file_bytes,
            allow_existing_exact=allow_existing_exact,
            _construction_token=_E2B_PROVISIONER_CONSTRUCTION_TOKEN,
        )

    @property
    def is_sealed(self) -> bool:
        return self._sealed

    async def install_directory(self, path: str, *, mode: int = 0o755) -> None:
        """Create one protected root-owned directory and register its verification."""

        protected_path = _validate_protected_path(
            path,
            default_cwd=self._default_cwd,
            guest_user=self._guest_user,
        )
        protected_mode = _validate_protected_mode(mode, directory=True)
        async with self._lock:
            self._ensure_active()
            self._ensure_unregistered_path(protected_path)
            await _run_handoff_command(
                self._sandbox.commands.run(
                    f"python3 -c {shlex.quote(_INSTALL_PROTECTED_DIRECTORY_SCRIPT)}",
                    user="root",
                    envs=_handoff_command_env(
                        CAYU_PROTECTED_PATH=protected_path,
                        CAYU_PROTECTED_MODE=f"{protected_mode:o}",
                        CAYU_PROTECTED_ALLOW_EXISTING_EXACT=(
                            "1" if self._allow_existing_exact else "0"
                        ),
                    ),
                    timeout=self._operation_timeout_s,
                ),
                phase="bootstrap",
                reason="protected directory installation",
            )
            self._ensure_active()
            self._assets.append(
                _E2BProtectedAsset(
                    path=protected_path,
                    mode=protected_mode,
                    kind="directory",
                )
            )

    async def install_file(
        self,
        path: str,
        content: str | bytes,
        *,
        mode: int = 0o444,
    ) -> None:
        """Install one protected root-owned file and register its verification."""

        protected_path = _validate_protected_path(
            path,
            default_cwd=self._default_cwd,
            guest_user=self._guest_user,
        )
        protected_mode = _validate_protected_mode(mode, directory=False)
        if type(content) is str:
            payload = content.encode("utf-8")
        elif type(content) is bytes:
            payload = bytes(content)
        else:
            raise TypeError("E2B protected file content must be str or bytes.")
        if len(payload) > self._max_file_bytes:
            raise ValueError(f"E2B protected file content exceeds {self._max_file_bytes} bytes.")
        async with self._lock:
            self._ensure_active()
            self._ensure_unregistered_path(protected_path)
            stage_path = f"{self._staging_root}/{uuid4().hex}"
            await _run_handoff_command(
                self._sandbox.commands.run(
                    f"/bin/mkdir -p {shlex.quote(self._staging_root)}"
                    f" && /bin/chmod 0700 {shlex.quote(self._staging_root)}",
                    user="root",
                    envs=_handoff_command_env(),
                    timeout=self._operation_timeout_s,
                ),
                phase="bootstrap",
                reason="protected file staging",
            )
            self._ensure_active()
            try:
                await self._sandbox.files.write(
                    stage_path,
                    payload,
                    user="root",
                    request_timeout=self._operation_timeout_s,
                )
            except Exception:
                raise E2BGuestHandoffError(
                    phase="bootstrap",
                    reason="protected file transfer",
                ) from None
            self._ensure_active()
            await _run_handoff_command(
                self._sandbox.commands.run(
                    f"python3 -c {shlex.quote(_INSTALL_PROTECTED_FILE_SCRIPT)}",
                    user="root",
                    envs=_handoff_command_env(
                        CAYU_PROTECTED_PATH=protected_path,
                        CAYU_PROTECTED_STAGE=stage_path,
                        CAYU_PROTECTED_MODE=f"{protected_mode:o}",
                        CAYU_PROTECTED_ALLOW_EXISTING_EXACT=(
                            "1" if self._allow_existing_exact else "0"
                        ),
                    ),
                    timeout=self._operation_timeout_s,
                ),
                phase="bootstrap",
                reason="protected file installation",
            )
            self._ensure_active()
            self._assets.append(
                _E2BProtectedAsset(
                    path=protected_path,
                    mode=protected_mode,
                    kind="file",
                )
            )

    async def _seal(self) -> tuple[_E2BProtectedAsset, ...]:
        async with self._lock:
            self._sealed = True
            return tuple(self._assets)

    def _invalidate(self) -> None:
        self._sealed = True

    def _ensure_active(self) -> None:
        if self._sealed:
            raise RuntimeError("E2B guest provisioning capability is sealed.")

    def _ensure_unregistered_path(self, path: str) -> None:
        if any(asset.path == path for asset in self._assets):
            raise ValueError(f"E2B protected path {path!r} is already registered.")


class E2BWorkspaceCapability(RunnerWorkspaceCapability):
    """Native E2B filesystem access without runner lifecycle authority."""

    @property
    @abstractmethod
    def sandbox_id(self) -> str:
        """Provider sandbox id used for truthful workspace identity."""

    @abstractmethod
    async def get_info(
        self,
        path: str,
        *,
        user: str | None,
        request_timeout_s: float | None,
    ) -> E2BWorkspaceEntry:
        """Return a normalized Cayu-owned entry for one guest path."""

    @abstractmethod
    async def list_entries(
        self,
        path: str,
        *,
        depth: int,
        user: str | None,
        request_timeout_s: float | None,
    ) -> Sequence[E2BWorkspaceEntry]:
        """List normalized Cayu-owned entries below one guest path."""


class _E2BWorkspaceCapability(E2BWorkspaceCapability):
    def __init__(self, runner: E2BRunner) -> None:
        self._runner = runner

    @property
    def sandbox_id(self) -> str:
        return self._runner.sandbox_id

    @property
    def resource_key(self) -> tuple[object, ...]:
        return ("e2b", self._runner.sandbox_id)

    async def get_info(
        self,
        path: str,
        *,
        user: str | None,
        request_timeout_s: float | None,
    ) -> E2BWorkspaceEntry:
        resolved_user = self._runner._workspace_filesystem_user(user)
        entry = await self._runner._native_filesystem().get_info(
            path,
            user=resolved_user,
            request_timeout=request_timeout_s,
        )
        return E2BWorkspaceEntry.from_provider_entry(entry)

    async def list_entries(
        self,
        path: str,
        *,
        depth: int,
        user: str | None,
        request_timeout_s: float | None,
    ) -> Sequence[E2BWorkspaceEntry]:
        resolved_user = self._runner._workspace_filesystem_user(user)
        entries = await self._runner._native_filesystem().list(
            path,
            depth=depth,
            user=resolved_user,
            request_timeout=request_timeout_s,
        )
        return tuple(E2BWorkspaceEntry.from_provider_entry(entry) for entry in entries)


class _E2BRemoteWorkspaceBranchCapability(RemoteWorkspaceBranchCapability):
    """E2B's retained allocation filesystem for the guest branch protocol."""

    def __init__(self, runner: E2BRunner) -> None:
        self._runner = runner

    @property
    def resource_key(self) -> tuple[object, ...]:
        return ("e2b", self._runner.sandbox_id)

    @property
    def allocation_fingerprint(self) -> str:
        encoded = f"e2b\0{self._runner.sandbox_id}".encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class E2BWorkspaceEntry:
    """Cayu-owned normalized view of one E2B filesystem entry."""

    path: str | None
    type: str | None
    symlink_target: str | None = None

    @classmethod
    def from_provider_entry(cls, entry: Any) -> E2BWorkspaceEntry:
        path = getattr(entry, "path", None)
        entry_type = getattr(entry, "type", None)
        if type(entry_type) is not str:
            entry_type = getattr(entry_type, "value", None)
        symlink_target = getattr(entry, "symlink_target", None)
        return cls(
            path=path if type(path) is str else None,
            type=entry_type if type(entry_type) is str else None,
            symlink_target=symlink_target if type(symlink_target) is str else None,
        )


class _StdinLostError(Exception):
    """Sending a command's stdin failed, and the command is known to have ended."""

    def __init__(self, failure: Exception) -> None:
        super().__init__("command stdin was not sent")
        self.failure = failure


class E2BRunner(Runner):
    """Executes commands in an E2B cloud sandbox.

    E2B's command API executes command strings through Bash. Cayu preserves its
    process-form contract by shell-quoting argv with `shlex.join(...)` before
    handing the command to E2B.
    """

    pending_command_settlement_cancellation_safe = True
    isolation = "e2b"

    def __init__(
        self,
        sandbox: Any,
        *,
        sandbox_id: str | None = None,
        default_cwd: str = DEFAULT_E2B_CWD,
        close_action: E2BCloseAction = "none",
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        env_overlay: Mapping[str, str] | None = None,
        exec_user: str | None = None,
        e2b_module: ModuleType | Any | None = None,
    ) -> None:
        if sandbox is None:
            raise TypeError("E2BRunner sandbox cannot be None.")
        resolved_id = sandbox_id or getattr(sandbox, "sandbox_id", None)
        if type(resolved_id) is not str:
            raise ValueError("E2BRunner sandbox_id is required.")
        self.sandbox_id = _validate_sandbox_id(resolved_id)
        self.default_cwd = _validate_guest_root(default_cwd)
        self.close_action = _validate_close_action(close_action)
        self.cancel_timeout_s = validate_cancel_timeout(cancel_timeout_s)
        self.cancellation_cleanup = validate_runner_cleanup_policy(
            cancellation_cleanup, "cancellation_cleanup"
        )
        self.timeout_cleanup = validate_runner_cleanup_policy(timeout_cleanup, "timeout_cleanup")
        self.env_overlay = dict(env_overlay) if env_overlay else {}
        self.exec_user = _validate_exec_user(exec_user)
        self._sandbox = sandbox
        self._e2b_module = e2b_module
        self._late_start_cleanup_timeout_s = self.cancel_timeout_s * (
            E2B_LATE_START_CLEANUP_TIMEOUT_MULTIPLIER
        )
        self._late_start_cleanup_tasks: set[asyncio.Task[bool]] = set()
        self._command_settlement_uncertain = False
        self._hardened_guest_user: str | None = None

    @classmethod
    async def create(
        cls,
        *,
        template: str | None = None,
        sandbox_timeout_s: int | None = None,
        default_cwd: str = DEFAULT_E2B_CWD,
        close_action: E2BCloseAction = "kill",
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        ensure_default_cwd: bool = True,
        metadata: dict[str, str] | None = None,
        envs: dict[str, str] | None = None,
        env_overlay: Mapping[str, str] | None = None,
        exec_user: str | None = None,
        secure: bool = True,
        allow_internet_access: bool = True,
        network: Any | None = None,
        lifecycle: Any | None = None,
        volume_mounts: Any | None = None,
        e2b_module: ModuleType | Any | None = None,
        **api_options: Any,
    ) -> E2BRunner:
        """Create an E2B sandbox and return a runner bound to it.

        Provider-specific options intentionally pass through to E2B so Cayu does
        not invent a weaker abstraction over templates, networking, lifecycle,
        or volumes.
        """

        module = _e2b_module(e2b_module)
        guest_root = _validate_guest_root(default_cwd)
        _validate_close_action(close_action)
        cancel_timeout = validate_cancel_timeout(cancel_timeout_s)
        execution_user = _validate_exec_user(exec_user)
        environment_overlay = dict(env_overlay) if env_overlay else {}
        cancellation_policy = validate_runner_cleanup_policy(
            cancellation_cleanup, "cancellation_cleanup"
        )
        timeout_policy = validate_runner_cleanup_policy(timeout_cleanup, "timeout_cleanup")
        if type(ensure_default_cwd) is not bool:
            raise TypeError("E2BRunner ensure_default_cwd must be a bool.")
        if type(secure) is not bool:
            raise TypeError("E2BRunner secure must be a bool.")
        if type(allow_internet_access) is not bool:
            raise TypeError("E2BRunner allow_internet_access must be a bool.")
        timeout = _validate_sandbox_timeout(sandbox_timeout_s)

        create_options: dict[str, Any] = {
            "secure": secure,
            "allow_internet_access": allow_internet_access,
        }
        _set_option(create_options, "template", template)
        _set_option(create_options, "timeout", timeout)
        _set_option(create_options, "metadata", _copy_string_dict(metadata, "metadata"))
        _set_option(create_options, "envs", _copy_string_dict(envs, "envs"))
        _set_option(create_options, "network", network)
        _set_option(create_options, "lifecycle", lifecycle)
        _set_option(create_options, "volume_mounts", volume_mounts)
        create_options.update(dict(api_options))

        sandbox = await module.AsyncSandbox.create(**create_options)
        try:
            if ensure_default_cwd:
                await sandbox.commands.run(
                    f"mkdir -p {shlex.quote(guest_root)}",
                    cwd="/",
                    timeout=60,
                )
        except asyncio.CancelledError as exc:
            await _cleanup_created_sandbox_after_failure(
                sandbox,
                exc,
                "E2B setup was cancelled and cleanup failed.",
                timeout_s=cancel_timeout,
            )
            raise
        except BaseException as exc:
            await _cleanup_created_sandbox_after_failure(
                sandbox,
                exc,
                "E2B setup failed and cleanup failed.",
                timeout_s=cancel_timeout,
            )
            raise
        return cls(
            sandbox,
            default_cwd=guest_root,
            close_action=close_action,
            cancel_timeout_s=cancel_timeout,
            cancellation_cleanup=cancellation_policy,
            timeout_cleanup=timeout_policy,
            env_overlay=environment_overlay,
            exec_user=execution_user,
            e2b_module=module,
        )

    @classmethod
    async def create_hardened(
        cls,
        *,
        template: str | None = None,
        sandbox_timeout_s: int | None = None,
        default_cwd: str = DEFAULT_E2B_CWD,
        close_action: E2BCloseAction = "kill",
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        metadata: dict[str, str] | None = None,
        env_overlay: Mapping[str, str] | None = None,
        guest_user: str = "user",
        network: Any | None = None,
        lifecycle: Any | None = None,
        volume_mounts: Any | None = None,
        handoff_timeout_s: float = DEFAULT_E2B_HANDOFF_TIMEOUT_SECONDS,
        _probe_timeout_s: float | None = None,
        cleanup_timeout_s: float = DEFAULT_E2B_HANDOFF_CLEANUP_TIMEOUT_SECONDS,
        max_protected_file_bytes: int = DEFAULT_E2B_PROTECTED_FILE_MAX_BYTES,
        bootstrap: Callable[[E2BGuestProvisioner], Awaitable[None]] | None = None,
        guest_setup: Callable[[E2BRunner], Awaitable[None]] | None = None,
        guest_probe: Callable[[E2BRunner], Awaitable[None]] | None = None,
        handoff_id: str | None = None,
        e2b_module: ModuleType | Any | None = None,
        **api_options: Any,
    ) -> E2BRunner:
        """Create, harden, verify, and complete a one-way capability handoff.

        ``bootstrap`` receives the only public privileged capability. It may
        install protected files or directories, then is sealed before
        ``guest_setup`` and ``guest_probe`` run through the guest-pinned runner.
        The complete create/handoff sequence is bounded by ``handoff_timeout_s``.
        Any failure performs bounded sandbox rollback; an ambiguous create is
        reconciled by a unique provider metadata marker.

        Public Internet access is always disabled. ``network`` remains available
        for explicit provider-native allowlists, such as the one proxy endpoint
        used by Cayu's virtual-egress adapter.
        """

        resolved_guest = _validate_hardened_guest_user(guest_user)
        handoff_timeout = _validate_handoff_timeout(handoff_timeout_s, "handoff_timeout_s")
        probe_timeout = (
            handoff_timeout
            if _probe_timeout_s is None
            else min(
                handoff_timeout,
                _validate_handoff_timeout(_probe_timeout_s, "_probe_timeout_s"),
            )
        )
        cleanup_timeout = _validate_handoff_timeout(cleanup_timeout_s, "cleanup_timeout_s")
        max_file_bytes = _validate_max_protected_file_bytes(max_protected_file_bytes)
        guest_root = _validate_guest_root(default_cwd)
        _validate_close_action(close_action)
        validate_cancel_timeout(cancel_timeout_s)
        validate_runner_cleanup_policy(cancellation_cleanup, "cancellation_cleanup")
        validate_runner_cleanup_policy(timeout_cleanup, "timeout_cleanup")
        _validate_sandbox_timeout(sandbox_timeout_s)
        _validate_handoff_callback(bootstrap, "bootstrap")
        _validate_handoff_callback(guest_setup, "guest_setup")
        _validate_handoff_callback(guest_probe, "guest_probe")
        reserved_api_options = sorted(
            {
                "allow_internet_access",
                "ensure_default_cwd",
                "envs",
                "exec_user",
                "secure",
            }.intersection(api_options)
        )
        if reserved_api_options:
            raise ValueError(
                "E2B create_hardened owns provider options: " + ", ".join(reserved_api_options)
            )
        supplied_metadata = _copy_string_dict(metadata, "metadata") or {}
        if _E2B_GUEST_HANDOFF_METADATA_KEY in supplied_metadata:
            raise ValueError(f"E2B metadata key {_E2B_GUEST_HANDOFF_METADATA_KEY!r} is Cayu-owned.")
        resolved_handoff_id = (
            uuid4().hex
            if handoff_id is None
            else require_durable_clean_nonblank(handoff_id, "handoff_id")
        )
        supplied_metadata[_E2B_GUEST_HANDOFF_METADATA_KEY] = resolved_handoff_id
        module = _e2b_module(e2b_module)
        connection_options = {
            key: value for key, value in api_options.items() if key in _E2B_CONNECTION_OPTION_KEYS
        }

        runner: E2BRunner | None = None
        provisioner: E2BGuestProvisioner | None = None
        finished_at: float | None = None
        handoff_revoked = False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + handoff_timeout

        async def perform_handoff() -> E2BRunner:
            nonlocal runner, provisioner, finished_at
            try:
                runner = await cls.create(
                    template=template,
                    sandbox_timeout_s=sandbox_timeout_s,
                    default_cwd=guest_root,
                    close_action=close_action,
                    cancel_timeout_s=cancel_timeout_s,
                    cancellation_cleanup=cancellation_cleanup,
                    timeout_cleanup=timeout_cleanup,
                    ensure_default_cwd=False,
                    metadata=supplied_metadata,
                    env_overlay=env_overlay,
                    exec_user=resolved_guest,
                    secure=True,
                    allow_internet_access=False,
                    network=network,
                    lifecycle=lifecycle,
                    volume_mounts=volume_mounts,
                    e2b_module=module,
                    **api_options,
                )
                if handoff_revoked:
                    # Allocation acknowledgement arrived after the supervising
                    # caller had already timed out or been cancelled. Never run
                    # a sandbox command or publish this late-owned resource.
                    runner._closed = True
                    await _kill_late_handoff_runner(
                        runner,
                        timeout_s=cleanup_timeout,
                    )
                    raise asyncio.CancelledError
                # Pin every guest-facing command and filesystem operation as
                # soon as allocation completes. The runner is never exposed
                # with a mutable user-selection gap between bootstrap phases.
                runner._hardened_guest_user = resolved_guest
                await _run_handoff_command(
                    runner._sandbox.commands.run(
                        f"/bin/mkdir -p {shlex.quote(runner.default_cwd)}",
                        cwd="/",
                        user=resolved_guest,
                        envs=_handoff_command_env(),
                        timeout=probe_timeout,
                    ),
                    phase="hardening",
                    reason="guest workspace setup",
                )
                provisioner = E2BGuestProvisioner._create(
                    runner._sandbox,
                    default_cwd=runner.default_cwd,
                    guest_user=resolved_guest,
                    operation_timeout_s=probe_timeout,
                    max_file_bytes=max_file_bytes,
                )
                await _run_handoff_command(
                    runner._sandbox.commands.run(
                        _HARDEN_GUEST_SCRIPT,
                        user="root",
                        envs=_handoff_command_env(CAYU_GUEST_USER=resolved_guest),
                        timeout=probe_timeout,
                    ),
                    phase="hardening",
                    reason="metadata and privilege hardening",
                )
                if bootstrap is not None:
                    await bootstrap(provisioner)
                protected_assets = await provisioner._seal()
                # Prove the privilege, metadata, and protected-asset boundary
                # before exposing the runner to any guest-controlled callback.
                # A successful hardening command is not itself proof that all
                # postconditions hold in the selected template.
                await _verify_guest_handoff(
                    runner,
                    protected_assets=protected_assets,
                    timeout_s=probe_timeout,
                )
                if guest_setup is not None:
                    await guest_setup(runner)
                if guest_probe is not None:
                    await guest_probe(runner)
                # Guest callbacks must not weaken the established boundary.
                # Repeat the same proof before publishing the runner.
                await _verify_guest_handoff(
                    runner,
                    protected_assets=protected_assets,
                    timeout_s=probe_timeout,
                )
                return runner
            finally:
                finished_at = loop.time()

        handoff_task = asyncio.create_task(
            perform_handoff(),
            name=f"cayu-e2b-handoff-{resolved_handoff_id}",
        )
        try:
            done, _ = await asyncio.wait({handoff_task}, timeout=handoff_timeout)
            if handoff_task in done and finished_at is not None and finished_at <= deadline:
                return handoff_task.result()
            raise TimeoutError("E2B guest handoff timed out.")
        except BaseException as original:
            handoff_revoked = True
            failure = original
            if (
                handoff_task.done()
                and handoff_task.cancelling() > 0
                and not _contains_cancellation(original)
            ):
                # A callback can request cancellation and synchronously raise a
                # different primary failure before cancellation is injected at
                # an await. Preserve both signals across the supervision task.
                failure = BaseExceptionGroup(
                    "E2B guest handoff failed with pending cancellation.",
                    [original, asyncio.CancelledError()],
                )
            if provisioner is not None:
                provisioner._invalidate()
            if runner is not None:
                # Revoke guest-facing capabilities before cancellation can
                # wake a non-cooperative callback during rollback.
                runner._closed = True
            if not handoff_task.done():
                handoff_task.cancel()
            handoff_task.add_done_callback(_consume_task_outcome)
            await _cleanup_handoff_failure(
                module=module,
                runner=runner,
                handoff_id=resolved_handoff_id,
                connection_options=connection_options,
                original_error=failure,
                timeout_s=cleanup_timeout,
            )
            if failure is not original:
                raise failure from None
            raise

    @classmethod
    async def recover_hardened(
        cls,
        handoff_id: str,
        *,
        sandbox_timeout_s: int | None = None,
        default_cwd: str = DEFAULT_E2B_CWD,
        close_action: E2BCloseAction = "kill",
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        env_overlay: Mapping[str, str] | None = None,
        guest_user: str = "user",
        handoff_timeout_s: float = DEFAULT_E2B_HANDOFF_TIMEOUT_SECONDS,
        _probe_timeout_s: float | None = None,
        cleanup_timeout_s: float = DEFAULT_E2B_HANDOFF_CLEANUP_TIMEOUT_SECONDS,
        bootstrap: Callable[[E2BGuestProvisioner], Awaitable[None]] | None = None,
        guest_setup: Callable[[E2BRunner], Awaitable[None]] | None = None,
        guest_probe: Callable[[E2BRunner], Awaitable[None]] | None = None,
        e2b_module: ModuleType | Any | None = None,
        **api_options: Any,
    ) -> E2BRunner:
        """Reattach only to the unique sandbox owned by a durable handoff id.

        Recovery never creates.  Absence therefore remains ambiguous instead
        of authorizing a second provider allocation after acknowledgement loss.
        """

        resolved_handoff_id = require_durable_clean_nonblank(handoff_id, "handoff_id")
        resolved_guest = _validate_hardened_guest_user(guest_user)
        handoff_timeout = _validate_handoff_timeout(handoff_timeout_s, "handoff_timeout_s")
        probe_timeout = (
            handoff_timeout
            if _probe_timeout_s is None
            else min(
                handoff_timeout,
                _validate_handoff_timeout(_probe_timeout_s, "_probe_timeout_s"),
            )
        )
        _validate_handoff_timeout(cleanup_timeout_s, "cleanup_timeout_s")
        _validate_handoff_callback(bootstrap, "bootstrap")
        module = _e2b_module(e2b_module)
        connection_options = {
            key: value for key, value in api_options.items() if key in _E2B_CONNECTION_OPTION_KEYS
        }
        sandbox_ids = await _handoff_sandbox_ids_by_metadata(
            module,
            handoff_id=resolved_handoff_id,
            connection_options=connection_options,
        )
        if len(sandbox_ids) != 1:
            reason = (
                "durable allocation is not yet observable"
                if not sandbox_ids
                else "durable allocation identity matched multiple sandboxes"
            )
            raise E2BGuestHandoffError(phase="verification", reason=reason)
        runner: E2BRunner | None = None
        provisioner: E2BGuestProvisioner | None = None
        try:
            runner = await cls.from_existing(
                sandbox_ids[0],
                sandbox_timeout_s=sandbox_timeout_s,
                default_cwd=default_cwd,
                close_action=close_action,
                cancel_timeout_s=cancel_timeout_s,
                cancellation_cleanup=cancellation_cleanup,
                timeout_cleanup=timeout_cleanup,
                ensure_default_cwd=False,
                env_overlay=env_overlay,
                exec_user=resolved_guest,
                e2b_module=module,
                **api_options,
            )
            runner._hardened_guest_user = resolved_guest
            await runner.fence_guest_processes_for_egress_cutover()
            await _run_handoff_command(
                runner._sandbox.commands.run(
                    _HARDEN_GUEST_SCRIPT,
                    user="root",
                    envs=_handoff_command_env(CAYU_GUEST_USER=resolved_guest),
                    timeout=probe_timeout,
                ),
                phase="hardening",
                reason="recovered guest privilege hardening",
            )
            provisioner = E2BGuestProvisioner._create(
                runner._sandbox,
                default_cwd=runner.default_cwd,
                guest_user=resolved_guest,
                operation_timeout_s=probe_timeout,
                max_file_bytes=DEFAULT_E2B_PROTECTED_FILE_MAX_BYTES,
                allow_existing_exact=True,
            )
            if bootstrap is not None:
                await bootstrap(provisioner)
            protected_assets = await provisioner._seal()
            await _verify_guest_handoff(
                runner,
                protected_assets=protected_assets,
                timeout_s=probe_timeout,
            )
            if guest_setup is not None:
                await guest_setup(runner)
            if guest_probe is not None:
                await guest_probe(runner)
            await _verify_guest_handoff(
                runner,
                protected_assets=protected_assets,
                timeout_s=probe_timeout,
            )
            return runner
        except BaseException:
            if provisioner is not None:
                provisioner._invalidate()
            if runner is not None:
                # Recovery owns only a reconnectable local capability. Keep the
                # exact provider allocation intact when re-hardening or
                # verification cannot be proven; the durable DISPATCHED intent
                # remains the sole retry owner.
                runner._closed = True
            raise

    @classmethod
    async def from_existing(
        cls,
        sandbox_id: str,
        *,
        sandbox_timeout_s: int | None = None,
        default_cwd: str = DEFAULT_E2B_CWD,
        close_action: E2BCloseAction = "none",
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        ensure_default_cwd: bool = True,
        env_overlay: Mapping[str, str] | None = None,
        exec_user: str | None = None,
        e2b_module: ModuleType | Any | None = None,
        **api_options: Any,
    ) -> E2BRunner:
        """Attach to an existing E2B sandbox by id."""

        module = _e2b_module(e2b_module)
        resolved_id = _validate_sandbox_id(sandbox_id)
        require_creation_cleanup_settled("e2b", resolved_id)
        guest_root = _validate_guest_root(default_cwd)
        _validate_close_action(close_action)
        cancel_timeout = validate_cancel_timeout(cancel_timeout_s)
        execution_user = _validate_exec_user(exec_user)
        environment_overlay = dict(env_overlay) if env_overlay else {}
        cancellation_policy = validate_runner_cleanup_policy(
            cancellation_cleanup, "cancellation_cleanup"
        )
        timeout_policy = validate_runner_cleanup_policy(timeout_cleanup, "timeout_cleanup")
        if type(ensure_default_cwd) is not bool:
            raise TypeError("E2BRunner ensure_default_cwd must be a bool.")
        timeout = _validate_sandbox_timeout(sandbox_timeout_s)
        connect_options = dict(api_options)
        _set_option(connect_options, "timeout", timeout)
        sandbox = await module.AsyncSandbox.connect(resolved_id, **connect_options)
        require_creation_cleanup_settled("e2b", resolved_id)
        if ensure_default_cwd:
            await sandbox.commands.run(
                f"mkdir -p {shlex.quote(guest_root)}",
                cwd="/",
                timeout=60,
            )
        require_creation_cleanup_settled("e2b", resolved_id)
        return cls(
            sandbox,
            sandbox_id=resolved_id,
            default_cwd=guest_root,
            close_action=close_action,
            cancel_timeout_s=cancel_timeout,
            cancellation_cleanup=cancellation_policy,
            timeout_cleanup=timeout_policy,
            env_overlay=environment_overlay,
            exec_user=execution_user,
            e2b_module=module,
        )

    @property
    def resource_key(self) -> tuple[object, ...]:
        return ("e2b", self.sandbox_id)

    def _answered_resource_key(self) -> tuple[object, ...] | None:
        # ``sandbox_id`` may be what a caller passed. The sandbox object has the service's own
        # answer.
        answered = getattr(self._sandbox, "sandbox_id", None)
        return ("e2b", answered) if type(answered) is str and answered else None

    def _ensure_exec_open(self) -> None:
        super()._ensure_exec_open()
        require_creation_cleanup_settled("e2b", self.sandbox_id)

    def workspace_capability(
        self,
        capability_type: type[RunnerWorkspaceCapabilityT],
    ) -> RunnerWorkspaceCapabilityT | None:
        if capability_type is E2BWorkspaceCapability:
            capability = _E2BWorkspaceCapability(self)
            return cast("RunnerWorkspaceCapabilityT", capability)
        if type(self) is E2BRunner and capability_type is RemoteWorkspaceBranchCapability:
            capability = _E2BRemoteWorkspaceBranchCapability(self)
            return cast("RunnerWorkspaceCapabilityT", capability)
        return super().workspace_capability(capability_type)

    @classmethod
    async def drain_failed_creations(
        cls, *, timeout_s: float = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS
    ) -> int:
        """Retry retained process-local constructor rollback; return unsettled count."""
        return await drain_creation_cleanups("e2b", timeout_s=timeout_s)

    async def close(self) -> None:
        """Apply the configured lifecycle action once."""

        action = self.close_action
        await self._settle_terminal_lifecycle(
            lambda: self._close_owned(action), action=action, timeout_s=2 * self.cancel_timeout_s
        )

    async def _close_owned(self, action: E2BCloseAction) -> None:
        await self._wait_for_late_start_cleanup_tasks()
        if action in {"none", "detach"}:
            return
        if action == "kill":
            await _kill_sandbox_confirmed(self._sandbox)
            return
        raise AssertionError(f"Unsupported E2B close action: {action}")

    async def detach_preserving_allocation(self) -> None:
        """Close this local capability without deleting the provider sandbox."""

        await self._settle_terminal_lifecycle(
            self._detach_preserving_allocation_owned,
            action="detach",
            timeout_s=self.cancel_timeout_s,
        )

    async def _detach_preserving_allocation_owned(self) -> None:
        if not await self.await_pending_command_settlement():
            raise RuntimeError("E2B command settlement is uncertain at allocation detach.")

    async def await_pending_command_settlement(self) -> bool:
        """Wait for every deferred late-start cleanup known to this runner."""

        tasks = tuple(self._late_start_cleanup_tasks)
        if tasks:
            results = await asyncio.gather(
                *(asyncio.shield(task) for task in tasks),
                return_exceptions=True,
            )
            if any(result is not True for result in results):
                self._command_settlement_uncertain = True
        return not self._command_settlement_uncertain

    async def fence_guest_processes_for_egress_cutover(self) -> None:
        """Terminate guest-owned processes while preserving sandbox/workspace identity."""

        self._ensure_exec_open()
        if self._hardened_guest_user is None:
            raise RuntimeError("E2B egress cutover requires a hardened guest handoff.")
        if not await self.await_pending_command_settlement():
            raise RuntimeError("E2B command settlement is uncertain at egress cutover.")
        guest_user = shlex.quote(self._hardened_guest_user)
        result = await self._sandbox.commands.run(
            "if ! command -v pkill >/dev/null 2>&1 "
            "|| ! command -v pgrep >/dev/null 2>&1; then exit 127; fi; "
            f"pkill -KILL -u {guest_user} 2>/dev/null; kill_status=$?; "
            'if [ "$kill_status" -gt 1 ]; then exit "$kill_status"; fi; '
            f'remaining="$(pgrep -u {guest_user} 2>/dev/null)"; probe_status=$?; '
            'if [ "$probe_status" -gt 1 ]; then exit "$probe_status"; fi; '
            'test "$probe_status" -eq 1 || test -z "$remaining"',
            cwd="/",
            user="root",
            envs=_handoff_command_env(),
            timeout=DEFAULT_E2B_HANDOFF_TIMEOUT_SECONDS,
        )
        if result.exit_code != 0:
            raise RuntimeError("E2B guest processes could not be fenced for egress cutover.")

    async def update_egress_network(self, network: Any) -> None:
        """Replace the running sandbox network through E2B's control plane."""

        self._ensure_exec_open()
        await self._sandbox.update_network(network)

    def reopen_exec(self) -> None:
        """Accept an operator's positive proof that no deferred command remains."""

        if self._late_start_cleanup_tasks:
            raise RuntimeError(
                "E2BRunner command settlement is still active and cannot be reopened."
            )
        super().reopen_exec()
        self._command_settlement_uncertain = False

    def filesystem(self) -> Any:
        """Return the native E2B filesystem API for workspace adapters."""

        if self._closed:
            raise RunnerClosedError("E2BRunner is closed.")
        if self._hardened_guest_user is not None:
            raise RuntimeError(
                "Raw E2B filesystem access is unavailable after guest handoff; use E2BWorkspace."
            )
        return self._sandbox.files

    def _native_filesystem(self) -> Any:
        if self._closed:
            raise RunnerClosedError("E2BRunner is closed.")
        return self._sandbox.files

    def _workspace_filesystem_user(self, user: str | None) -> str | None:
        if self._hardened_guest_user is None:
            return user
        if user is not None and user != self._hardened_guest_user:
            raise ValueError("Hardened E2B workspace operations are pinned to the guest user.")
        return self._hardened_guest_user

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        operation = self._exec(
            command,
            output_redactor=SecretRedactor(),
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        del command, cwd, env, env_remove, timeout_s, stdin, output_limit_bytes
        return await operation

    async def exec_redacted(
        self,
        command: ExecCommand,
        *,
        redactor: SecretRedactor,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        if not isinstance(redactor, SecretRedactor):
            raise TypeError("E2BRunner redactor must be a SecretRedactor.")
        operation = self._exec(
            command,
            output_redactor=redactor,
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        del command, redactor, cwd, env, env_remove, timeout_s, stdin, output_limit_bytes
        return await operation

    @_clean_runner_preflight
    def preflight_exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> None:
        """Validate the complete E2B request without provider activity."""

        prepared = self._prepare_exec_request(
            command,
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
        )
        del prepared

    def _prepare_exec_request(
        self,
        command: ExecCommand,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        env_remove: tuple[str, ...],
        timeout_s: int | None,
        stdin: str | None,
        output_limit_bytes: int | None,
    ) -> tuple[str, dict[str, str], int | None, str | None, int | None, str]:
        """Own one complete E2B request before dispatch admission."""

        if type(command) is not ExecCommand:
            raise TypeError("E2BRunner command must be an ExecCommand.")
        self._ensure_exec_open()
        owned_command = copy_exec_command(command)
        working_dir = self.resolve_cwd(cwd)
        environment = copy_runner_env(env, inherit_env=False)
        env_overlay = copy_runner_env(self.env_overlay, inherit_env=False)
        environment = remove_runner_env(environment, env_remove)
        if env_overlay:
            environment.update(env_overlay)
        timeout = validate_timeout(timeout_s)
        standard_input = validate_stdin(stdin)
        output_limit = validate_output_limit(output_limit_bytes)
        script = _command_to_e2b_script(owned_command)
        script = _export_path_inside_e2b_command(script, environment)
        return working_dir, environment, timeout, standard_input, output_limit, script

    async def _exec(
        self,
        command: ExecCommand,
        *,
        output_redactor: SecretRedactor,
        cwd: str | None,
        env: dict[str, str] | None,
        env_remove: tuple[str, ...],
        timeout_s: int | None,
        stdin: str | None,
        output_limit_bytes: int | None,
    ) -> ExecResult:
        try:
            (
                working_dir,
                environment,
                timeout,
                standard_input,
                output_limit,
                script,
            ) = self._prepare_exec_request(
                command,
                cwd=cwd,
                env=env,
                env_remove=env_remove,
                timeout_s=timeout_s,
                stdin=stdin,
                output_limit_bytes=output_limit_bytes,
            )
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            working_dir = ""
            environment = {}
            standard_input = None
            script = ""
            cwd = None
            env = None
            env_remove = ()
            stdin = None
            del output_redactor
            raise
        finally:
            del command
        env = None
        stdin = None
        stdout = RedactedOutputCapture(redactor=output_redactor, limit=output_limit)
        stderr = RedactedOutputCapture(redactor=output_redactor, limit=output_limit)
        handle = None
        start_task: asyncio.Task[Any] | None = None

        async def on_stdout(chunk: str) -> None:
            stdout.append(chunk)

        async def on_stderr(chunk: str) -> None:
            stderr.append(chunk)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        execution_failure: RunnerExecutionError | None = None
        command_ended = False
        try:
            run_options: dict[str, Any] = {
                "background": True,
                "envs": environment,
                "cwd": working_dir,
                "on_stdout": on_stdout,
                "on_stderr": on_stderr,
                "stdin": standard_input is not None,
                "timeout": float(timeout) if timeout is not None else 0,
            }
            execution_user = self._hardened_guest_user or self.exec_user
            if execution_user is not None:
                run_options["user"] = execution_user
            start_task = asyncio.create_task(self._sandbox.commands.run(script, **run_options))
            start_task.add_done_callback(_consume_task_outcome)
            handle = await self._await_started_handle(start_task, deadline=deadline)
            ended = None
            if standard_input is not None:
                ended = await self._send_stdin(handle, standard_input, deadline=deadline)
            if ended is not None:
                result = ended
            elif deadline is None:
                result = await handle.wait()
            else:
                remaining = max(deadline - loop.time(), 0.0)
                result = await asyncio.wait_for(handle.wait(), timeout=remaining)
        except asyncio.CancelledError as exc:
            stdout.abort()
            stderr.abort()
            cleanup = await self._cleanup_interrupted_command(
                start_task,
                current_handle=handle,
                cleanup_policy=self.cancellation_cleanup,
                wait_for_handle_before_cancelling=True,
                cancellation=exc,
            )
            attach_cancellation_artifacts(exc, [cleanup.artifact])
            raise
        except _StdinLostError as lost:
            stdout.abort()
            stderr.abort()
            command_ended = True
            execution_failure = runner_execution_error(
                lost.failure,
                adapter="e2b",
                stdout_bytes=stdout.total_bytes,
                stderr_bytes=stderr.total_bytes,
            )
        except Exception as exc:
            if _is_timeout_error(exc):
                stdout.abort()
                stderr.abort()
                cleanup = await self._cleanup_interrupted_command(
                    start_task,
                    current_handle=handle,
                    cleanup_policy=self.timeout_cleanup,
                    wait_for_handle_before_cancelling=False,
                )
                return ExecResult(
                    stdout=stdout.text(),
                    stderr=stderr.text(),
                    exit_code=-9,
                    timed_out=True,
                    stdout_truncated=stdout.truncated,
                    stderr_truncated=stderr.truncated,
                    stdout_bytes=stdout.total_bytes,
                    stderr_bytes=stderr.total_bytes,
                    artifacts=[cleanup.artifact],
                )
            if _is_command_exit(exc):
                return _exec_result_from_e2b_result(exc, stdout, stderr)
            stdout.abort()
            stderr.abort()
            execution_failure = runner_execution_error(
                exc,
                adapter="e2b",
                stdout_bytes=stdout.total_bytes,
                stderr_bytes=stderr.total_bytes,
            )

        if execution_failure is not None:
            # A command seen to end leaves nothing to stop. Killing it would fail, as it
            # is gone, and that would close the runner for later commands.
            if not command_ended:
                if self.cancellation_cleanup == "none":
                    self._poison_exec("E2B transport failed without command settlement")
                await self._cleanup_failed_execution(
                    execution_failure,
                    lambda: self._cleanup_interrupted_command(
                        start_task,
                        current_handle=handle,
                        cleanup_policy=self.cancellation_cleanup,
                        wait_for_handle_before_cancelling=False,
                    ),
                )
            raise execution_failure
        return _exec_result_from_e2b_result(result, stdout, stderr)

    async def _send_stdin(
        self,
        handle: Any,
        standard_input: str,
        *,
        deadline: float | None,
    ) -> Any | None:
        """Send a command all its stdin, or return its result when it ended first.

        Sending and closing are separate calls, and a command may exit before either
        arrives; the SDK then raises for a process that is gone. Its error types don't
        prove that, so the handle decides whether the command ended within the cancel
        timeout. If it did not, the stdin call's own failure stands.

        After a complete send, an ended command has a real result. After a failed send it
        has none: input may be lost, and no exit code shows that this didn't matter. A
        search that never got the matching line exits 1, as if there were none. That
        raises ``_StdinLostError``, which says the send failed and the command is gone.

        A call still waiting at the command's deadline is cancelled, and the command has
        timed out like any other that outlives it.
        """

        sent = False
        limit = asyncio.timeout_at(deadline)
        try:
            async with limit:
                await handle.send_stdin(standard_input)
                sent = True
                await handle.close_stdin()
        except Exception as failure:
            if limit.expired():
                raise TimeoutError from None
            grace = self.cancel_timeout_s
            if deadline is not None:
                grace = min(grace, max(deadline - asyncio.get_running_loop().time(), 0.0))
            try:
                outcome: Any = await asyncio.wait_for(handle.wait(), timeout=grace)
            except Exception as raised:
                outcome = raised
            if _is_command_exit(outcome):
                if sent:
                    return outcome
                raise _StdinLostError(failure) from None
            raise
        return None

    async def _await_started_handle(
        self,
        start_task: asyncio.Task[Any],
        *,
        deadline: float | None,
    ) -> Any:
        remaining = (
            None if deadline is None else max(deadline - asyncio.get_running_loop().time(), 0.0)
        )
        # Observe without cancelling the provider task or installing shield's
        # late-exception logger. Cleanup owns and consumes this task's outcome;
        # Python 3.14 shield logging would expose it before that reconciliation.
        done, _ = await asyncio.wait({start_task}, timeout=remaining)
        if not done:
            raise TimeoutError
        return await start_task

    async def _cleanup_interrupted_command(
        self,
        start_task: asyncio.Task[Any] | None,
        *,
        current_handle: Any | None,
        cleanup_policy: RunnerCleanupPolicy,
        wait_for_handle_before_cancelling: bool,
        cancellation: asyncio.CancelledError | None = None,
    ) -> RunnerCleanupResult:
        return await self._settle_command_cleanup(
            lambda: self._cleanup_interrupted_command_owned(
                start_task,
                current_handle=current_handle,
                cleanup_policy=cleanup_policy,
                wait_for_handle_before_cancelling=wait_for_handle_before_cancelling,
            ),
            adapter="e2b",
            timeout_s=3 * self.cancel_timeout_s,
            policy=cleanup_policy,
            cancellation=cancellation,
        )

    async def _cleanup_interrupted_command_owned(
        self,
        start_task: asyncio.Task[Any] | None,
        *,
        current_handle: Any | None,
        cleanup_policy: RunnerCleanupPolicy,
        wait_for_handle_before_cancelling: bool,
    ) -> RunnerCleanupResult:
        handle, cleanup_deferred = await self._resolve_started_handle_after_interruption(
            start_task,
            current_handle=current_handle,
            cleanup_policy=cleanup_policy,
            wait_for_handle_before_cancelling=wait_for_handle_before_cancelling,
        )
        if cleanup_deferred:
            return RunnerCleanupResult(
                artifact=_late_start_cleanup_deferred_artifact(
                    timeout_s=self.cancel_timeout_s,
                    late_start_cleanup_timeout_s=self._late_start_cleanup_timeout_s,
                ),
                close_runner=False,
            )
        if handle is None and start_task is not None and cleanup_policy == "none":
            # Cancelling an SDK waiter does not abort an accepted remote start.
            self._poison_exec("E2B command start is unacknowledged; command state is unknown")
        cleanup = await cleanup_runner_command_with_diagnostic(
            self._sandbox,
            handle=handle,
            adapter="e2b",
            timeout_s=self.cancel_timeout_s,
            policy=cleanup_policy,
        )
        self._apply_cleanup_result(cleanup)
        return cleanup

    def _apply_cleanup_result(self, cleanup: Any) -> None:
        super()._apply_cleanup_result(cleanup)
        if cleanup.close_runner:
            self._close_exec("runner cleanup closed the exec path")
        if cleanup.artifact.get("action") == "kill_command" and cleanup.artifact.get(
            "status"
        ) not in {"completed", "deferred"}:
            self._command_settlement_uncertain = True
            self._close_exec("E2B command cleanup did not prove remote command mutation quiescence")
        if (
            cleanup.artifact.get("action") == "kill_sandbox"
            and cleanup.artifact.get("status") == "completed"
        ):
            self._closed = True

    async def _resolve_started_handle_after_interruption(
        self,
        start_task: asyncio.Task[Any] | None,
        *,
        current_handle: Any | None,
        cleanup_policy: RunnerCleanupPolicy,
        wait_for_handle_before_cancelling: bool,
    ) -> tuple[Any | None, bool]:
        if current_handle is not None:
            return current_handle, False
        if start_task is None:
            return None, False
        if start_task.done():
            try:
                handle = await start_task
                return handle, False
            except asyncio.CancelledError:
                return None, False
            except Exception:
                return None, False
        if not wait_for_handle_before_cancelling:
            return await self._cancel_or_track_start_task(
                start_task,
                cleanup_policy=cleanup_policy,
            )
        try:
            handle = await self._await_started_handle(
                start_task,
                deadline=asyncio.get_running_loop().time() + self.cancel_timeout_s,
            )
            return handle, False
        except TimeoutError:
            return await self._cancel_or_track_start_task(
                start_task,
                cleanup_policy=cleanup_policy,
            )
        except asyncio.CancelledError:
            return await self._cancel_or_track_start_task(
                start_task,
                cleanup_policy=cleanup_policy,
            )
        except Exception:
            return None, False

    async def _cancel_or_track_start_task(
        self,
        start_task: asyncio.Task[Any],
        *,
        cleanup_policy: RunnerCleanupPolicy,
    ) -> tuple[Any | None, bool]:
        start_task.cancel()
        try:
            handle = await self._await_started_handle(
                start_task,
                deadline=asyncio.get_running_loop().time() + self.cancel_timeout_s,
            )
            return handle, False
        except TimeoutError:
            if cleanup_policy == "sandbox":
                return None, False
            if cleanup_policy == "none":
                self._poison_exec("E2B command start did not stop; command state is unknown")
                return None, False
            self._track_late_start_cleanup(start_task, cleanup_policy=cleanup_policy)
            return None, True
        except asyncio.CancelledError:
            return None, False
        except Exception:
            return None, False

    def _track_late_start_cleanup(
        self,
        start_task: asyncio.Task[Any],
        *,
        cleanup_policy: RunnerCleanupPolicy,
    ) -> None:
        self._close_exec("E2B command start cleanup is pending")
        cleanup_task = asyncio.create_task(
            self._cleanup_late_started_command(start_task, cleanup_policy=cleanup_policy)
        )
        self._late_start_cleanup_tasks.add(cleanup_task)
        cleanup_task.add_done_callback(self._record_late_start_cleanup)

    def _record_late_start_cleanup(self, task: asyncio.Task[bool]) -> None:
        self._late_start_cleanup_tasks.discard(task)
        try:
            settled = task.result()
        except BaseException:
            settled = False
        if not settled:
            self._command_settlement_uncertain = True
            self._poison_exec(self._exec_closed_reason)
        if self._command_settlement_uncertain:
            if not self._exec_closed:
                self._close_exec(
                    "E2B command cleanup did not prove remote command mutation quiescence"
                )
            return
        self._command_cleanup_settled()

    def _command_cleanup_settled(self) -> None:
        if (
            not self._late_start_cleanup_tasks
            and not self._command_cleanups_pending
            and not self._closed
            and not self._closing
            and not self._exec_poisoned
            and not self._command_settlement_uncertain
            and self._exec_closed_reason == "E2B command start cleanup is pending"
        ):
            # Clear only our deferred fence, never a later external fence or
            # a sibling operation's still-pending cleanup ownership.
            self._open_exec()

    async def _cleanup_late_started_command(
        self,
        start_task: asyncio.Task[Any],
        *,
        cleanup_policy: RunnerCleanupPolicy,
    ) -> bool:
        try:
            handle = await self._await_started_handle(
                start_task,
                deadline=asyncio.get_running_loop().time() + self._late_start_cleanup_timeout_s,
            )
        except asyncio.CancelledError:
            self._close_exec("E2B command start ended without positive remote abort evidence")
            return False
        except TimeoutError:
            self._close_exec(
                "E2B command start did not resolve after interruption or timeout; "
                "command state is unknown"
            )
            return False
        except Exception:
            self._close_exec("E2B command start failed without positive remote abort evidence")
            return False
        cleanup = await self._settle_command_cleanup(
            lambda: cleanup_runner_command_with_diagnostic(
                self._sandbox,
                handle=handle,
                adapter="e2b",
                timeout_s=self.cancel_timeout_s,
                policy=cleanup_policy,
            ),
            adapter="e2b",
            timeout_s=self.cancel_timeout_s,
            policy=cleanup_policy,
        )
        self._apply_cleanup_result(cleanup)
        if (
            cleanup.artifact.get("action") == "kill_command"
            and cleanup.artifact.get("status") == "completed"
        ):
            return True
        self._close_exec("late-started E2B command cleanup did not complete")
        return False

    async def _wait_for_late_start_cleanup_tasks(self) -> None:
        if not self._late_start_cleanup_tasks:
            return
        tasks = tuple(self._late_start_cleanup_tasks)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(
                asyncio.shield(asyncio.gather(*tasks, return_exceptions=True)),
                timeout=self.cancel_timeout_s,
            )


def _e2b_module(module: ModuleType | Any | None = None) -> ModuleType | Any:
    if module is not None:
        return module
    try:
        return importlib.import_module("e2b")
    except ModuleNotFoundError as exc:
        if exc.name != "e2b":
            raise
        raise RuntimeError(
            "E2BRunner requires the optional e2b package. Install it with `pip install cayu[e2b]`."
        ) from exc


def _validate_sandbox_id(sandbox_id: str) -> str:
    value = require_clean_nonblank(sandbox_id, "sandbox_id")
    if len(value.encode("utf-8")) > E2B_SANDBOX_ID_MAX_BYTES:
        raise ValueError(f"`sandbox_id` must be at most {E2B_SANDBOX_ID_MAX_BYTES} UTF-8 bytes.")
    return value


def _validate_exec_user(user: str | None) -> str | None:
    if user is None:
        return None
    return require_clean_nonblank(user, "exec_user")


def _validate_guest_root(path: str) -> str:
    root = require_durable_clean_nonblank(path, "default_cwd")
    if not posixpath.isabs(root):
        raise ValueError("E2BRunner default_cwd must be an absolute guest path.")
    return posixpath.normpath(root)


def _validate_close_action(action: E2BCloseAction) -> E2BCloseAction:
    if action not in {"kill", "detach", "none"}:
        raise ValueError("E2B close_action must be kill, detach, or none.")
    return action


def _validate_sandbox_timeout(timeout_s: int | None) -> int | None:
    if timeout_s is None:
        return None
    if type(timeout_s) is not int:
        raise TypeError("E2B sandbox_timeout_s must be an integer.")
    if timeout_s <= 0:
        raise ValueError("E2B sandbox_timeout_s must be greater than zero.")
    return timeout_s


def _copy_string_dict(value: dict[str, str] | None, field_name: str) -> dict[str, str] | None:
    if value is None:
        return None
    if type(value) is not dict:
        raise TypeError(f"E2BRunner {field_name} must be a dictionary.")
    copied: dict[str, str] = {}
    for key, item in value.items():
        if type(key) is not str or not key.strip():
            raise ValueError(f"E2BRunner {field_name} keys must be non-empty strings.")
        if type(item) is not str:
            raise ValueError(f"E2BRunner {field_name} values must be strings.")
        copied[key] = item
    return copied


def _set_option(options: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        options[key] = value


def _command_to_e2b_script(command: ExecCommand) -> str:
    if command.kind == "process":
        if command.argv is None:
            raise ValueError("Process commands require argv.")
        return shlex.join(command.argv)
    if command.shell is None:
        raise ValueError("Shell commands require a script.")
    return command.shell


def _export_path_inside_e2b_command(script: str, environment: Mapping[str, str]) -> str:
    """Preserve PATH despite E2B normalizing it before starting Bash."""

    path = environment.get("PATH")
    if path is None:
        return script
    return f"export PATH={shlex.quote(path)}; {script}"


def _exec_result_from_e2b_result(
    result: Any,
    stdout: RedactedOutputCapture,
    stderr: RedactedOutputCapture,
) -> ExecResult:
    stdout.seed_if_empty(getattr(result, "stdout", None))
    stderr.seed_if_empty(getattr(result, "stderr", None))
    stdout.finish_complete()
    stderr.finish_complete()
    exit_code = getattr(result, "exit_code", None)
    if type(exit_code) is not int:
        raise TypeError("E2B command result missing integer exit_code.")
    return ExecResult(
        stdout=stdout.text(),
        stderr=stderr.text(),
        exit_code=exit_code,
        stdout_truncated=stdout.truncated,
        stderr_truncated=stderr.truncated,
        stdout_bytes=stdout.total_bytes,
        stderr_bytes=stderr.total_bytes,
    )


def _is_command_exit(outcome: object) -> bool:
    return type(getattr(outcome, "exit_code", None)) is int


def _is_timeout_error(exc: Exception) -> bool:
    return isinstance(exc, TimeoutError) or exc.__class__.__name__ == "TimeoutException"


def _late_start_cleanup_deferred_artifact(
    *,
    timeout_s: float,
    late_start_cleanup_timeout_s: float,
) -> dict[str, Any]:
    return {
        "type": RUNNER_CLEANUP_ARTIFACT_TYPE,
        "adapter": "e2b",
        "action": "kill_command",
        "status": "deferred",
        "timeout_s": timeout_s,
        "late_start_cleanup_timeout_s": late_start_cleanup_timeout_s,
        "reason": "command handle is not available yet; cleanup will continue in background",
    }


def _validate_hardened_guest_user(user: str) -> str:
    value = require_clean_nonblank(user, "guest_user")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError("E2B hardened guest_user cannot contain control characters.")
    if "/" in value or ":" in value:
        raise ValueError("E2B hardened guest_user must be a guest account name.")
    if value == "root" or (value.isdecimal() and int(value) == 0):
        raise ValueError("E2B hardened guest_user must not be root.")
    return value


def _validate_handoff_timeout(value: float, field_name: str) -> float:
    return require_positive_finite_seconds(value, f"E2B {field_name}")


def _validate_max_protected_file_bytes(value: int) -> int:
    if type(value) is not int:
        raise TypeError("E2B max_protected_file_bytes must be an integer.")
    if value <= 0:
        raise ValueError("E2B max_protected_file_bytes must be greater than zero.")
    return value


def _validate_handoff_callback(value: Any, field_name: str) -> None:
    if value is not None and not callable(value):
        raise TypeError(f"E2B {field_name} must be an async callable or None.")


def _handoff_command_env(**values: str) -> dict[str, str]:
    environment = dict(_E2B_HANDOFF_COMMAND_ENV)
    environment.update(values)
    return environment


def _validate_protected_path(
    path: str,
    *,
    default_cwd: str,
    guest_user: str,
) -> str:
    value = require_clean_nonblank(path, "protected path")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise ValueError("E2B protected path cannot contain control characters.")
    if not posixpath.isabs(value):
        raise ValueError("E2B protected path must be absolute.")
    normalized = posixpath.normpath(value)
    if normalized != value or normalized == "/":
        raise ValueError("E2B protected path must be normalized and cannot be root.")
    unsafe_roots = (
        default_cwd,
        f"/home/{guest_user}",
        "/tmp",
        "/var/tmp",
        "/dev",
        "/proc",
        "/sys",
        "/run",
    )
    if any(
        normalized == root or normalized.startswith(f"{root.rstrip('/')}/") for root in unsafe_roots
    ):
        raise ValueError("E2B protected path is inside a guest-writable or special path.")
    return normalized


def _validate_protected_mode(mode: int, *, directory: bool) -> int:
    if type(mode) is not int:
        raise TypeError("E2B protected mode must be an integer.")
    if mode < 0 or mode > 0o777:
        raise ValueError("E2B protected mode must contain only ordinary permission bits.")
    if mode & 0o022:
        raise ValueError("E2B protected mode cannot be group- or other-writable.")
    if directory and not mode & 0o100:
        raise ValueError("E2B protected directory mode must be owner-traversable.")
    return mode


def _require_handoff_command_success(
    result: Any,
    *,
    phase: E2BGuestHandoffPhase,
    reason: str,
) -> None:
    exit_code = getattr(result, "exit_code", None)
    if type(exit_code) is not int:
        raise E2BGuestHandoffError(
            phase=phase,
            reason=f"{reason} returned no integer status",
        )
    if exit_code != 0:
        raise E2BGuestHandoffError(
            phase=phase,
            reason=reason,
            exit_code=exit_code,
        )


async def _run_handoff_command(
    command: Awaitable[Any],
    *,
    phase: E2BGuestHandoffPhase,
    reason: str,
) -> Any:
    """Run one Cayu-owned foreground command without exposing provider diagnostics."""

    try:
        result = await command
    except Exception as exc:
        exit_code = getattr(exc, "exit_code", None)
        raise E2BGuestHandoffError(
            phase=phase,
            reason=reason,
            exit_code=exit_code if type(exit_code) is int else None,
        ) from None
    _require_handoff_command_success(result, phase=phase, reason=reason)
    return result


async def _verify_guest_handoff(
    runner: E2BRunner,
    *,
    protected_assets: tuple[_E2BProtectedAsset, ...],
    timeout_s: float,
) -> None:
    guest_user = runner._hardened_guest_user
    if guest_user is None:
        raise RuntimeError("E2B guest verification requires a pinned handoff user.")
    runner._ensure_exec_open()
    await _run_handoff_command(
        runner._sandbox.commands.run(
            _VERIFY_GUEST_HANDOFF_SCRIPT,
            user=guest_user,
            envs=_handoff_command_env(CAYU_GUEST_USER=guest_user),
            timeout=timeout_s,
        ),
        phase="verification",
        reason="guest privilege and metadata verification",
    )
    for asset in protected_assets:
        runner._ensure_exec_open()
        await _run_handoff_command(
            runner._sandbox.commands.run(
                _VERIFY_PROTECTED_ASSET_MUTATION_SCRIPT,
                user=guest_user,
                envs=_handoff_command_env(
                    CAYU_PROTECTED_PATH=asset.path,
                    CAYU_PROTECTED_KIND=asset.kind,
                ),
                timeout=timeout_s,
            ),
            phase="verification",
            reason=f"protected {asset.kind} mutation verification",
        )
        # Ownership/mode inspection is privileged so nested assets remain
        # verifiable beneath an intentionally root-only (for example 0700)
        # protected directory. The guest mutation probe still establishes the
        # externally relevant denial before this postcondition check.
        runner._ensure_exec_open()
        await _run_handoff_command(
            runner._sandbox.commands.run(
                _VERIFY_PROTECTED_ASSET_METADATA_SCRIPT,
                user="root",
                envs=_handoff_command_env(
                    CAYU_PROTECTED_PATH=asset.path,
                    CAYU_PROTECTED_MODE=f"{asset.mode:o}",
                ),
                timeout=timeout_s,
            ),
            phase="verification",
            reason=f"protected {asset.kind} ownership verification",
        )


async def _cleanup_handoff_failure(
    *,
    module: ModuleType | Any,
    runner: E2BRunner | None,
    handoff_id: str,
    connection_options: Mapping[str, Any],
    original_error: BaseException,
    timeout_s: float,
) -> None:
    if runner is not None:
        await _cleanup_owned_handoff_runner(
            runner, original_error=original_error, timeout_s=timeout_s
        )
        return
    cleanup_task = asyncio.create_task(
        capture_awaitable_outcome(
            lambda: _kill_handoff_sandboxes_by_metadata(
                module=module,
                handoff_id=handoff_id,
                connection_options=connection_options,
                timeout_s=timeout_s,
            )
        )
    )
    primary_cancellation = (
        original_error if isinstance(original_error, asyncio.CancelledError) else None
    )
    outcome = await await_shielded_task_outcome(
        cleanup_task, cancellation=primary_cancellation, timeout_s=timeout_s
    )
    cleanup_cancellation = (
        outcome.cancellation if primary_cancellation is None else outcome.subsequent_cancellation
    )
    cleanup_error = outcome.error if outcome.result is None else outcome.result.error
    if outcome.timed_out:
        # The supervisor can expire before discovery reports its own deadline.
        # Either way, the allocation is still unreconciled.
        cleanup_error = TimeoutError(_E2B_HANDOFF_RECONCILIATION_TIMEOUT)
        # Stop discovery, not deletion: every observed allocation already has
        # an independent retained deletion owner.
        cleanup_task.cancel()
        cleanup_task.add_done_callback(_consume_task_outcome)
    elif isinstance(cleanup_error, asyncio.CancelledError):
        cleanup_error = _E2BHandoffRollbackCancelledError(
            "E2B guest handoff rollback cancelled without caller cancellation."
        )
    restore_task_cancellation_requests(
        outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
    )
    if _contains_runner_fatal_signal(original_error) or (
        cleanup_error is not None and _contains_runner_fatal_signal(cleanup_error)
    ):
        failures = [original_error]
        if cleanup_error is not None and cleanup_error is not original_error:
            failures.append(cleanup_error)
        if cleanup_cancellation is not None:
            failures.append(cleanup_cancellation)
        if len(failures) == 1:
            raise original_error
        raise BaseExceptionGroup("E2B guest handoff and rollback failed.", failures) from None
    if primary_cancellation is not None:
        if cleanup_error is not None:
            add_exception_note_safely(
                primary_cancellation,
                _handoff_rollback_diagnostic(cleanup_error),
            )
        raise primary_cancellation from cleanup_error
    if cleanup_cancellation is not None:
        add_exception_note_safely(
            cleanup_cancellation,
            f"E2B guest handoff also failed: {type(original_error).__name__}.",
        )
        cause: BaseException = original_error
        if cleanup_error is not None:
            add_exception_note_safely(
                cleanup_cancellation,
                _handoff_rollback_diagnostic(cleanup_error),
            )
            cause = BaseExceptionGroup(
                "E2B guest handoff and rollback failed.",
                [original_error, cleanup_error],
            )
        raise cleanup_cancellation from cause
    if cleanup_error is not None:
        raise BaseExceptionGroup(
            "E2B guest handoff and rollback failed.",
            [original_error, cleanup_error],
        )


async def _kill_late_handoff_runner(
    runner: E2BRunner,
    *,
    timeout_s: float,
) -> None:
    """Bound cleanup for an allocation acknowledged after supervision ended."""

    await _cleanup_owned_handoff_runner(
        runner,
        original_error=RuntimeError("E2B allocation arrived after handoff revocation."),
        timeout_s=timeout_s,
    )


async def _cleanup_owned_handoff_runner(
    runner: E2BRunner, *, original_error: BaseException, timeout_s: float
) -> None:
    # The guest-facing runner is already revoked. Cleanup owns the exact SDK
    # sandbox directly, so retry never depends on reopening runner.close().
    sandbox = runner._sandbox
    await _settle_handoff_deletion(
        lambda: sandbox.kill(),
        sandbox_id=runner.sandbox_id,
        original_error=original_error,
        timeout_s=timeout_s,
    )


def _handoff_deletion_operation(
    operation: Callable[[], Awaitable[bool]],
) -> Callable[[CreationCleanupProgress], Awaitable[None]]:
    async def delete(progress: CreationCleanupProgress) -> None:
        try:
            if type(await operation()) is not bool:
                raise RuntimeError("E2B sandbox termination was not confirmed.")
        except asyncio.CancelledError:
            raise _E2BHandoffRollbackCancelledError(
                "E2B guest handoff rollback cancelled without caller cancellation."
            ) from None

    return delete


async def _settle_handoff_deletion(
    operation: Callable[[], Awaitable[bool]],
    *,
    sandbox_id: str,
    original_error: BaseException,
    timeout_s: float,
) -> None:
    await settle_creation_cleanup(
        _handoff_deletion_operation(operation),
        adapter="e2b",
        identity=sandbox_id,
        join_existing=True,
        original=original_error,
        message="E2B guest handoff and rollback failed.",
        timeout_s=timeout_s,
    )


async def _kill_handoff_sandboxes_by_metadata(
    module: ModuleType | Any,
    *,
    handoff_id: str,
    connection_options: Mapping[str, Any],
    timeout_s: float,
) -> bool:
    """Reconcile a create call whose remote allocation result is ambiguous."""

    # Discovery's shrinking deadline must not become the permanent SDK timeout
    # of a retained deletion. Each retry gets the configured request allowance
    # (or SDK default); bounded observers still join, never cancel, deletion.
    deletion_options = dict(connection_options)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    stable_empty_since: float | None = None
    killed_any = False
    settle_seconds = min(1.0, timeout_s / 3)
    completion_margin = min(0.05, timeout_s / 10)
    while True:
        remaining = deadline - loop.time()
        operation_remaining = remaining - completion_margin
        if operation_remaining <= 0:
            # A create that never became observable is inherently ambiguous.
            # Poll for essentially the complete cleanup window rather than
            # treating an empty listing as proof that no allocation can appear
            # later. Exhausting the window must remain externally visible as
            # cleanup uncertainty rather than silently claiming success.
            raise TimeoutError(_E2B_HANDOFF_RECONCILIATION_TIMEOUT)
        request_options = dict(connection_options)
        request_timeout = request_options.get("request_timeout")
        if (
            request_timeout is None
            or type(request_timeout) not in {int, float}
            or request_timeout <= 0
            or request_timeout > operation_remaining
        ):
            request_options["request_timeout"] = operation_remaining
        query = module.SandboxQuery(
            metadata={_E2B_GUEST_HANDOFF_METADATA_KEY: handoff_id},
        )
        paginator = module.AsyncSandbox.list(
            query=query,
            limit=100,
            **request_options,
        )
        matching_ids: dict[str, None] = {}
        while paginator.has_next:
            for sandbox in await paginator.next_items():
                sandbox_id = getattr(sandbox, "sandbox_id", None)
                if type(sandbox_id) is not str:
                    raise RuntimeError("E2B sandbox list returned an invalid sandbox id.")
                sandbox_id = _validate_sandbox_id(sandbox_id)
                # Retain every observed allocation before another page, item,
                # or deletion can fail. A drain can reclaim even unstarted work.
                retain_creation_cleanup(
                    _handoff_deletion_operation(
                        functools.partial(module.AsyncSandbox.kill, sandbox_id, **deletion_options)
                    ),
                    adapter="e2b",
                    identity=sandbox_id,
                    join_existing=True,
                )
                matching_ids[sandbox_id] = None
        if matching_ids:
            stable_empty_since = None
            for sandbox_id in matching_ids:
                await _settle_handoff_deletion(
                    functools.partial(module.AsyncSandbox.kill, sandbox_id, **deletion_options),
                    sandbox_id=sandbox_id,
                    original_error=RuntimeError("E2B handoff allocation requires rollback."),
                    timeout_s=operation_remaining,
                )
                killed_any = True
            continue
        elif stable_empty_since is None:
            stable_empty_since = loop.time()
        elif killed_any and loop.time() - stable_empty_since >= settle_seconds:
            return killed_any
        stable_remaining = (
            settle_seconds
            if stable_empty_since is None or not killed_any
            else max(settle_seconds - (loop.time() - stable_empty_since), 0)
        )
        if stable_remaining <= 0:
            continue
        sleep_seconds = min(
            0.25,
            stable_remaining,
            max(deadline - loop.time() - completion_margin, 0),
        )
        if sleep_seconds <= 0:
            raise TimeoutError(_E2B_HANDOFF_RECONCILIATION_TIMEOUT)
        await asyncio.sleep(sleep_seconds)


async def _handoff_sandbox_ids_by_metadata(
    module: ModuleType | Any,
    *,
    handoff_id: str,
    connection_options: Mapping[str, Any],
) -> list[str]:
    """Read the complete provider-owned match set for one durable handoff."""

    query = module.SandboxQuery(
        metadata={_E2B_GUEST_HANDOFF_METADATA_KEY: handoff_id},
    )
    paginator = module.AsyncSandbox.list(
        query=query,
        limit=100,
        **dict(connection_options),
    )
    matching_ids: list[str] = []
    while paginator.has_next:
        for sandbox in await paginator.next_items():
            sandbox_id = getattr(sandbox, "sandbox_id", None)
            if type(sandbox_id) is not str:
                raise RuntimeError("E2B sandbox list returned an invalid sandbox id.")
            matching_ids.append(_validate_sandbox_id(sandbox_id))
    return sorted(matching_ids)


def _contains_cancellation(error: BaseException) -> bool:
    return exception_tree_contains(error, asyncio.CancelledError)


def _handoff_rollback_diagnostic(error: BaseException) -> str:
    return f"E2B guest handoff rollback incomplete: {type(error).__name__}."


def _consume_task_outcome(task: asyncio.Task[Any]) -> None:
    with contextlib.suppress(BaseException):
        task.result()


async def _kill_sandbox_confirmed(sandbox: Any) -> None:
    # E2B returns True for deletion and False for provider-confirmed absence.
    # Both settle this exact sandbox ID; an unknown result is not authority.
    if type(await sandbox.kill()) is not bool:
        raise RuntimeError("E2B sandbox termination was not confirmed.")


async def _cleanup_created_sandbox_after_failure(
    sandbox: Any,
    original_error: BaseException,
    message: str,
    *,
    timeout_s: float,
) -> None:
    await settle_creation_cleanup(
        lambda progress: _kill_sandbox_confirmed(sandbox),
        adapter="e2b",
        identity=_validate_sandbox_id(sandbox.sandbox_id),
        join_existing=True,
        original=original_error,
        message=message,
        timeout_s=timeout_s,
    )
