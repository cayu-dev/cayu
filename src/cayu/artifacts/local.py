from __future__ import annotations

import asyncio
import ctypes
import errno
import hashlib
import importlib
import json
import mimetypes
import os
import re
import shutil
import stat
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Generator, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import copy_context
from functools import partial
from itertools import islice
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import uuid4

from cayu._exception_groups import exception_cause, exception_context, set_exception_context
from cayu._filesystem_lock import cooperative_path_lock
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._resource_store_surface import model_store_surface
from cayu._task_wait import (
    await_shielded_task_outcome,
    restore_task_cancellation_requests,
    run_thread_to_completion,
)
from cayu._validation import (
    copy_durable_metadata,
    require_clean_nonblank,
    require_nonblank,
    require_unicode_scalar_text,
)
from cayu.artifacts._closure import ArtifactClosureClaim, copy_artifact_closure_claim
from cayu.artifacts._listing import BoundedArtifactListing
from cayu.artifacts._local_closure import (
    claim_session,
    closure_lock,
    delete_claimed_artifact,
    load_claim,
    require_publication_open,
)
from cayu.artifacts._pin_owner import pin_owner_digest
from cayu.artifacts._scan import ArtifactBatchConsumer, ArtifactScan, ArtifactScanFilter
from cayu.artifacts._settlement import (
    _absent_artifact_write,
    _ArtifactWritePhaseReporter,
    _ArtifactWriteRegistry,
    _await_owned_sync_call,
    _committed_artifact_write,
    _settle_artifact_write,
    _unsettled_artifact_write,
)
from cayu.artifacts.access import runtime_artifact_operation
from cayu.artifacts.base import (
    ArtifactIdentityConflictError,
    ArtifactListResult,
    ArtifactMetadata,
    ArtifactReadResult,
    ArtifactScope,
    ArtifactStore,
    ArtifactStoreUnavailableError,
    InvalidArtifactIdError,
    _require_matching_artifact,
    artifact_count_session_ids,
)
from cayu.artifacts.locking import ArtifactLock
from cayu.artifacts.settlement import (
    ArtifactWriteSettlementFailureCode,
    ArtifactWriteSettlementPhase,
)

_CONTENT_FILE = "content"
_METADATA_FILE = "metadata.json"
_ARTIFACT_ID_PREFIX = "art_"
_ARTIFACT_ID_PATTERN = re.compile(r"\Aart_[0-9a-f]{32}\Z")
_OPEN_READ_FLAGS = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
_OPEN_NOFOLLOW_FLAG = getattr(os, "O_NOFOLLOW", 0)
_OPEN_DIRECTORY_FLAG = getattr(os, "O_DIRECTORY", 0)
_WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_RENAME_EXCL = 4
# renameat2 errors that mean the filesystem (or kernel) refuses RENAME_NOREPLACE.
_NOREPLACE_UNSUPPORTED_ERRNOS = frozenset(
    {errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}
)
_ARTIFACT_LOCK_DIRECTORY_NAME = "cayu-artifact-locks"
_ARTIFACT_LOCK_SHARD_COUNT = 256
_ARTIFACT_ROOT_LOCK_DIRECTORY_NAME = "cayu-artifact-root-locks"
_ARTIFACT_ROOT_PENDING_PREFIX = ".cayu-artifact-root-pending-"
_SUPPORTS_DURABLE_DIRECTORY_SYNC = os.name != "nt" and hasattr(os, "O_DIRECTORY")
try:
    _FCNTL_MODULE = importlib.import_module("fcntl")
except ImportError:  # pragma: no cover - Windows
    _FCNTL_MODULE = None
_DARWIN_FULL_SYNC_COMMAND = (
    getattr(_FCNTL_MODULE, "F_FULLFSYNC", None) if sys.platform == "darwin" else None
)
_SUPPORTS_DIRECTORY_FD = (
    os.open in os.supports_dir_fd
    and os.mkdir in os.supports_dir_fd
    and os.rename in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
)


class _PublishedLocalArtifactError(Exception):
    """Carry a failure that happened after the final artifact became visible."""

    def __init__(self, error: BaseException) -> None:
        super().__init__("Local artifact publication failed after becoming visible.")
        self.error = error


class _AbsentLocalArtifactError(Exception):
    """Carry positive evidence that this invocation left no artifact state."""

    def __init__(self, error: BaseException) -> None:
        super().__init__("Local artifact publication failed before publication.")
        self.error = error


def _detach_redundant_cleanup_context(
    cleanup_error: BaseException,
    primary_error: BaseException,
) -> None:
    if exception_cause(cleanup_error) is None and exception_context(cleanup_error) is primary_error:
        set_exception_context(cleanup_error, None)


@model_store_surface("artifacts")
class LocalArtifactStore(ArtifactStore):
    """Local filesystem implementation of ArtifactStore.

    Publication, pins, deletion and session-closure claims are ordered across
    processes with file locks in the temporary directory, keyed by the root's
    device and inode. They exclude only processes that share one kernel and one
    temporary directory, such as the processes of one machine or container. Two
    machines, pods or containers that mount the same root on a shared volume each
    have their own temporary directory and don't see each other's locks, so the
    closure-claim contract requires an explicit store ID and a shared lock
    or a store whose exclusion spans machines, such as ``S3ArtifactStore``.
    """

    # Public diagnostic metadata; subclasses changing backend must override it.
    storage_kind: ClassVar[Literal["local_disk", "s3", "unknown"]] = "local_disk"

    def __init__(
        self,
        root: str | Path,
        *,
        store_id: str | None = None,
        shared_lock: ArtifactLock | None = None,
    ) -> None:
        if shared_lock is not None and store_id is None:
            raise ValueError("A shared artifact lock requires an explicit store_id.")
        self.shared_lock = shared_lock
        if not isinstance(root, str | PathLike):
            raise TypeError("LocalArtifactStore root must be a string or Path.")
        root_path = Path(root).expanduser().resolve()
        initialized_identity: tuple[int, int] | None = None
        durable_publication_supported = _supports_durable_publication()
        durable_initialization_required = durable_publication_supported and not root_path.exists()
        if durable_publication_supported and not durable_initialization_required:
            try:
                durable_initialization_required = _root_pending_marker(root_path).exists()
            except OSError as exc:
                raise ArtifactStoreUnavailableError(
                    "Local artifact store root could not be made durable."
                ) from exc
        if durable_initialization_required:
            try:
                initialized_identity = _initialize_durable_store_root(root_path)
            except OSError as exc:
                raise ArtifactStoreUnavailableError(
                    "Local artifact store root could not be made durable."
                ) from exc
        elif not root_path.exists():
            root_path.mkdir(parents=True, exist_ok=True)
        root_stat = os.stat(root_path, follow_symlinks=False)
        if _is_windows_reparse_point(root_stat) or not stat.S_ISDIR(root_stat.st_mode):
            raise NotADirectoryError(f"Artifact store root is not a directory: {root_path}")
        if initialized_identity is not None and _stat_identity(root_stat) != initialized_identity:
            raise ArtifactStoreUnavailableError(
                "Local artifact store root changed during durable initialization."
            )

        if store_id is None:
            self.id = "local-sha256:" + hashlib.sha256(os.fsencode(root_path)).hexdigest()
        else:
            clean_store_id = require_clean_nonblank(store_id, "store_id")
            self.id = require_unicode_scalar_text(clean_store_id, "store_id")
        self._declared_store_id = store_id is not None
        self.root = root_path
        self._root_identity = _stat_identity(root_stat)
        self._write_registry = _ArtifactWriteRegistry()

    artifact_access_version = 1

    def ownership_fingerprint(self) -> str:
        """Digest unfiltered metadata, pin names and closure fences for the shared lock."""
        from cayu.artifacts._local_closure import metadata_digest

        digest = hashlib.sha256()
        with _open_store_root(self.root, self._root_identity) as root_fd:
            if root_fd is None:
                raise ArtifactStoreUnavailableError("Shared artifacts require directory handles.")
            for name in sorted(os.listdir(root_fd)):
                path = self.root / name
                if _ARTIFACT_ID_PATTERN.fullmatch(name):
                    with _open_artifact_directory(path, parent_fd=root_fd) as (fd, identity):
                        assert fd is not None
                        metadata = _load_metadata_from_directory(path, fd, identity)
                        pins = sorted(one for one in os.listdir(fd) if one.startswith("pin_"))
                        digest.update(json.dumps([name, metadata_digest(metadata), pins]).encode())
                elif name.startswith(".cayu-closure-delete-"):
                    digest.update(json.dumps(["closure-delete", name]).encode())
                elif name.startswith(".cayu-closure-") and name.endswith(".json"):
                    digest.update(name.encode())
                    fd = _open_artifact_file(
                        root_fd,
                        self.root,
                        self._root_identity,
                        name,
                        missing_message="Missing closure fence",
                    )
                    with os.fdopen(fd, "rb") as stream:
                        digest.update(hashlib.file_digest(stream, "sha256").digest())
        return digest.hexdigest()

    def _coordinated(
        self, operation: Callable[..., Any], *, publication: bool = False
    ) -> Callable[..., Any]:
        if self.shared_lock is None:
            return operation
        return partial(self._under_shared_lock, operation, publication)

    def _under_shared_lock(
        self, operation: Callable[..., Any], publication: bool, *args: Any, **kwargs: Any
    ) -> Any:
        assert self.shared_lock is not None
        entered = False
        try:
            with self.shared_lock.hold(self.id, self.ownership_fingerprint):
                entered = True
                return operation(*args, **kwargs)
        except BaseException as exc:
            if publication and not entered:
                raise _AbsentLocalArtifactError(exc) from exc
            raise

    @runtime_artifact_operation("create")
    async def put_bytes(
        self,
        content: bytes,
        *,
        artifact_id: str | None = None,
        filename: str,
        content_type: str | None = None,
        scope: ArtifactScope = ArtifactScope.SESSION,
        session_id: str | None = None,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactMetadata:
        if type(content) is not bytes:
            raise TypeError("Artifact content must be bytes.")
        filename = require_nonblank(filename, "filename")
        if content_type is None:
            content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        content_type = require_clean_nonblank(content_type, "content_type")
        scope = _validate_scope(scope)
        session_id = _validate_optional_id(session_id, "session_id")
        agent_name = _validate_optional_id(agent_name, "agent_name")
        environment_name = _validate_optional_id(environment_name, "environment_name")
        _validate_scope_owner(scope, session_id=session_id, environment_name=environment_name)
        copied_metadata = copy_durable_metadata({} if metadata is None else metadata, "metadata")

        resolved_artifact_id = (
            _new_artifact_id() if artifact_id is None else _validate_artifact_id(artifact_id)
        )
        from cayu.artifacts.access import creation_labels

        artifact = ArtifactMetadata(
            labels=creation_labels(),
            id=resolved_artifact_id,
            filename=filename,
            content_type=content_type,
            size_bytes=len(content),
            scope=scope,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=environment_name,
            metadata=copied_metadata,
        )
        _require_durable_publication_support()
        callback = _write_generated_artifact if artifact_id is None else _put_deterministic_artifact
        return await _settle_artifact_write(
            registry=self._write_registry,
            store_id=self.id,
            artifact_id=artifact.id,
            operation_name="Local artifact publication",
            operation=lambda reporter: _run_local_artifact_write(
                reporter,
                callback=self._coordinated(callback, publication=True),
                root=self.root,
                root_identity=self._root_identity,
                artifact=artifact,
                content=content,
            ),
        )

    @runtime_artifact_operation("read")
    async def read_bytes(
        self,
        artifact_id: str,
        *,
        max_bytes: int | None = None,
    ) -> ArtifactReadResult:
        limit = _validate_limit(max_bytes, "max_bytes")
        try:
            # The file read runs to completion even if this read is cancelled.
            return await run_thread_to_completion(
                _read_artifact,
                self.root,
                self._root_identity,
                artifact_id,
                limit,
            )
        except (
            ArtifactStoreUnavailableError,
            ResourceAccessDenied,
            FileNotFoundError,
            InvalidArtifactIdError,
            TypeError,
            ValueError,
        ):
            raise
        except OSError as exc:
            raise ArtifactStoreUnavailableError(
                "Local artifact store could not read artifact content."
            ) from exc

    @runtime_artifact_operation("read")
    async def read_range(
        self, artifact_id: str, *, offset: int, max_bytes: int
    ) -> ArtifactReadResult:
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a non-negative integer.")
        limit = _validate_limit(max_bytes, "max_bytes")
        if limit is None:
            raise ValueError("max_bytes is required for range reads.")
        try:
            return await run_thread_to_completion(
                _read_artifact, self.root, self._root_identity, artifact_id, limit, offset
            )
        except OSError as exc:
            if isinstance(exc, FileNotFoundError | ResourceAccessDenied):
                raise
            raise ArtifactStoreUnavailableError("Local artifact range read failed.") from exc

    @runtime_artifact_operation("list")
    async def list(
        self,
        *,
        scope: ArtifactScope | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        environment_name: str | None = None,
        limit: int | None = None,
    ) -> ArtifactListResult:
        validated_scope = _validate_scope(scope) if scope is not None else None
        session_id = _validate_optional_id(session_id, "session_id")
        agent_name = _validate_optional_id(agent_name, "agent_name")
        environment_name = _validate_optional_id(environment_name, "environment_name")
        validated_limit = _validate_limit(limit, "limit")
        try:
            return await asyncio.to_thread(
                _list_artifacts,
                self.root,
                self._root_identity,
                validated_scope,
                session_id,
                agent_name,
                environment_name,
                validated_limit,
            )
        except ArtifactStoreUnavailableError:
            raise
        except OSError as exc:
            raise ArtifactStoreUnavailableError(
                "Local artifact store could not list artifacts."
            ) from exc

    @runtime_artifact_operation("list")
    async def count_session_artifacts(self, session_ids: Sequence[str]) -> dict[str, int]:
        page = tuple(
            require_unicode_scalar_text(session_id, "session_id")
            for session_id in artifact_count_session_ids(session_ids)
        )
        if not page:
            return {}
        try:
            return await asyncio.to_thread(
                _count_session_artifacts, self.root, self._root_identity, page
            )
        except ArtifactStoreUnavailableError:
            raise
        except OSError as exc:
            raise ArtifactStoreUnavailableError(
                "Local artifact store could not list artifacts."
            ) from exc

    supports_metadata_scan: ClassVar[bool] = True

    async def scan_metadata(
        self,
        consume: ArtifactBatchConsumer,
        *,
        scope: ArtifactScope | None = None,
        session_id: str | None = None,
        agent_name: str | None = None,
        environment_name: str | None = None,
        batch_size: int = 100,
        max_records: int = 100_000,
    ) -> int:
        scan = ArtifactScan(
            consume,
            ArtifactScanFilter(scope, session_id, agent_name, environment_name),
            batch_size=batch_size,
            max_records=max_records,
        )
        records = _iter_artifacts(self.root, self._root_identity)
        try:
            while True:
                try:
                    batch = await run_thread_to_completion(
                        lambda: tuple(
                            islice(records, min(batch_size, max_records - scan.scanned + 1))
                        )
                    )
                except OSError as exc:
                    raise ArtifactStoreUnavailableError(
                        "Local artifact inventory is unavailable."
                    ) from exc
                if not batch:
                    break
                for artifact in batch:
                    await scan.add(artifact)
            await scan.flush()
            return scan.delivered
        finally:
            await run_thread_to_completion(records.close)

    @property
    def supports_session_closure_claims(self) -> bool:
        return _supports_durable_publication()

    async def load_session_closure_claim(self, session_id: str) -> ArtifactClosureClaim | None:
        return await asyncio.to_thread(
            self._coordinated(load_claim), self.root, self._root_identity, self.id, session_id
        )

    async def claim_session_closure(
        self, session_id: str, plan_id: str, *, max_records: int, max_bytes: int
    ) -> ArtifactClosureClaim:
        return await asyncio.to_thread(
            self._coordinated(claim_session),
            self.root,
            self._root_identity,
            self.id,
            session_id,
            plan_id,
            max_records,
            max_bytes,
        )

    async def delete_session_closure_artifact(
        self, claim: ArtifactClosureClaim, artifact_id: str
    ) -> None:
        claim = copy_artifact_closure_claim(claim)
        if claim.store_id != self.id:
            raise ValueError("Artifact closure store conflicts.")
        await asyncio.to_thread(
            self._coordinated(_delete_artifact),
            self.root,
            self._root_identity,
            artifact_id,
            closure_claim=claim,
            store_id=self.id,
        )

    @property
    def supports_pins(self) -> bool:
        return _supports_durable_publication()

    async def pin(self, artifact_id: str, *, owner: str) -> None:
        await asyncio.to_thread(
            self._coordinated(_change_artifact_pin),
            self.root,
            self._root_identity,
            artifact_id,
            owner,
            True,
        )

    async def release_pin(self, artifact_id: str, *, owner: str) -> None:
        await asyncio.to_thread(
            self._coordinated(_change_artifact_pin),
            self.root,
            self._root_identity,
            artifact_id,
            owner,
            False,
        )

    async def has_retention_pins(self, artifact_id: str) -> bool | None:
        artifact_id = _validate_artifact_id(artifact_id)
        return await asyncio.to_thread(
            self._coordinated(_artifact_has_pins), self.root, self._root_identity, artifact_id
        )

    def _resource_metadata(self, artifact_id: str) -> ArtifactMetadata:
        target = _artifact_dir(self.root, artifact_id)
        with (
            _artifact_ownership_lock(self.root, target.name),
            _open_store_root(self.root, self._root_identity) as root_fd,
        ):
            return _load_metadata(target, parent_fd=root_fd)

    async def _pin_resource(
        self,
        artifact_id: str,
        *,
        owner: str,
        dispatch: Callable[[Callable[[], asyncio.Future[None]]], Awaitable[None]],
    ) -> None:
        # The resource receiver validates under its revocation guard and invokes
        # start before releasing it. Thread settlement does not hold that guard.
        def start() -> asyncio.Future[None]:
            return asyncio.get_running_loop().run_in_executor(
                None,
                copy_context().run,
                self._coordinated(_change_resource_pin),
                self.root,
                self._root_identity,
                artifact_id,
                owner,
                True,
            )

        await dispatch(start)

    async def _release_resource_pin(self, artifact_id: str, *, owner: str) -> None:
        pending = asyncio.get_running_loop().run_in_executor(
            None,
            copy_context().run,
            self._coordinated(_change_resource_pin),
            self.root,
            self._root_identity,
            artifact_id,
            owner,
            False,
        )
        # Shutdown cancels retained owner tasks too. Do not relinquish their
        # fence while an unpin thread can still mutate the physical store.
        outcome = await await_shielded_task_outcome(pending)
        if outcome.cancellation is not None:
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
            )
            raise outcome.cancellation from outcome.error
        if outcome.error is not None:
            raise outcome.error

    @runtime_artifact_operation("delete")
    async def delete(self, artifact_id: str) -> None:
        try:
            await asyncio.to_thread(
                self._coordinated(_delete_artifact),
                self.root,
                self._root_identity,
                artifact_id,
            )
        except (
            ArtifactStoreUnavailableError,
            ResourceAccessDenied,
            InvalidArtifactIdError,
            TypeError,
            ValueError,
        ):
            raise
        except OSError as exc:
            raise ArtifactStoreUnavailableError(
                "Local artifact store could not delete artifact content."
            ) from exc


async def _run_local_artifact_write(
    reporter: _ArtifactWritePhaseReporter,
    *,
    callback: Callable[..., object],
    root: Path,
    root_identity: tuple[int, int],
    artifact: ArtifactMetadata,
    content: bytes,
):
    reporter.set(ArtifactWriteSettlementPhase.CONTENT)
    try:
        result = await _await_owned_sync_call(
            reporter,
            callback,
            root,
            root_identity,
            artifact,
            content,
            reporter.set,
        )
    except _AbsentLocalArtifactError as failure:
        return _absent_artifact_write(
            _local_publication_error(failure.error),
            phase=ArtifactWriteSettlementPhase.CLEANUP,
            failure_codes=(ArtifactWriteSettlementFailureCode.MUTATION_FAILED,),
            cancellation_error=failure.error,
        )
    except _PublishedLocalArtifactError as failure:
        return _unsettled_artifact_write(
            _local_publication_error(failure.error),
            phase=ArtifactWriteSettlementPhase.COMMIT,
            failure_codes=(ArtifactWriteSettlementFailureCode.COMMIT_FAILED,),
            cancellation_error=failure.error,
        )
    except BaseException as error:
        return _unsettled_artifact_write(
            _local_publication_error(error),
            phase=reporter.phase,
            failure_codes=(
                ArtifactWriteSettlementFailureCode.MUTATION_FAILED,
                ArtifactWriteSettlementFailureCode.CLEANUP_FAILED,
            ),
            cancellation_error=error,
        )
    committed = result if type(result) is ArtifactMetadata else artifact
    return _committed_artifact_write(committed)


def _local_publication_error(error: BaseException) -> BaseException:
    if issubclass(type(error), (ArtifactStoreUnavailableError, TypeError, ValueError)):
        return error
    if issubclass(type(error), OSError):
        unavailable = ArtifactStoreUnavailableError(
            "Local artifact store could not write artifact content."
        )
        unavailable.__cause__ = error
        return unavailable
    return error


def _new_artifact_id() -> str:
    return f"{_ARTIFACT_ID_PREFIX}{uuid4().hex}"


def _artifact_lock_key(artifact_id: str) -> str:
    digest = hashlib.sha256(artifact_id.encode("ascii")).digest()
    shard = int.from_bytes(digest[:8], "big") % _ARTIFACT_LOCK_SHARD_COUNT
    return f"artifact-shard-{shard:03d}"


@contextmanager
def _artifact_ownership_lock(root: Path, artifact_id: str) -> Iterator[None]:
    """Serialize one artifact through a bounded cross-process lock namespace."""

    with (
        cooperative_path_lock(
            root,
            _artifact_lock_key(artifact_id),
            lock_directory_name=_ARTIFACT_LOCK_DIRECTORY_NAME,
        ),
        closure_lock(root),
    ):
        yield


def _validate_artifact_id(value: str) -> str:
    try:
        value = require_clean_nonblank(value, "artifact_id")
        value = require_unicode_scalar_text(value, "artifact_id")
    except (TypeError, ValueError) as exc:
        raise InvalidArtifactIdError("Invalid local artifact id.") from exc
    if _ARTIFACT_ID_PATTERN.fullmatch(value) is None:
        raise InvalidArtifactIdError("Invalid local artifact id.")
    return value


def _validate_scope(value: ArtifactScope | str) -> ArtifactScope:
    if isinstance(value, ArtifactScope):
        return value
    if type(value) is str:
        try:
            return ArtifactScope(value)
        except ValueError as exc:
            raise ValueError(f"Unsupported artifact scope: {value!r}") from exc
    raise TypeError("Artifact scope must be an ArtifactScope.")


def _validate_optional_id(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    value = require_clean_nonblank(value, field_name)
    return require_unicode_scalar_text(value, field_name)


def _validate_scope_owner(
    scope: ArtifactScope,
    *,
    session_id: str | None,
    environment_name: str | None,
) -> None:
    if scope == ArtifactScope.SESSION and session_id is None:
        raise ValueError("Session-scoped artifacts require session_id.")
    if scope == ArtifactScope.ENVIRONMENT and environment_name is None:
        raise ValueError("Environment-scoped artifacts require environment_name.")


def _validate_limit(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError(f"Artifact {field_name} must be an integer.")
    if value <= 0:
        raise ValueError(f"Artifact {field_name} must be greater than zero.")
    return value


def _require_durable_publication_support() -> None:
    if not _supports_durable_publication():
        raise ArtifactStoreUnavailableError(
            "Local artifact publication requires durable directory synchronization, "
            "which is unavailable on this platform."
        )


def _supports_durable_publication() -> bool:
    if not _SUPPORTS_DURABLE_DIRECTORY_SYNC:
        return False
    return sys.platform != "darwin" or _DARWIN_FULL_SYNC_COMMAND is not None


def _create_durable_directory_ancestry(root: Path) -> None:
    """Create and durably publish each missing root ancestor in order."""

    missing_ancestors: list[Path] = []
    candidate = root
    while not candidate.exists():
        missing_ancestors.append(candidate)
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent

    _sync_directory_path(candidate)
    if candidate.parent != candidate:
        _sync_directory_path(candidate.parent)

    for directory in reversed(missing_ancestors):
        directory.mkdir(exist_ok=True)
        current = os.stat(directory, follow_symlinks=False)
        if _is_windows_reparse_point(current) or not stat.S_ISDIR(current.st_mode):
            raise NotADirectoryError(f"Artifact store root is not a directory: {directory}")
        _sync_directory_path(directory, expected_identity=_stat_identity(current))
        _sync_directory_path(directory.parent)


def _root_pending_marker_identity(root: Path) -> bytes:
    parent = os.stat(root.parent, follow_symlinks=False)
    normalized_name = unicodedata.normalize("NFC", root.name).casefold()
    parent_identity = f"{parent.st_dev}:{parent.st_ino}\0".encode("ascii")
    return parent_identity + os.fsencode(normalized_name)


def _root_pending_marker(root: Path) -> Path:
    digest = hashlib.sha256(_root_pending_marker_identity(root)).hexdigest()
    return root.parent / f"{_ARTIFACT_ROOT_PENDING_PREFIX}{digest}"


def _root_pending_marker_payload(root: Path) -> bytes:
    return b"cayu.local-artifact-root.pending.v1\n" + _root_pending_marker_identity(root)


def _initialize_durable_store_root(root: Path) -> tuple[int, int]:
    """Finish a recoverable root creation without burdening pre-existing roots.

    The lock excludes only processes on this machine. A container that shares the volume
    can create the same marker and root at any point here, so each step accepts the
    other's result and then synchronizes it itself.
    """

    _create_durable_directory_ancestry(root.parent)
    lock_anchor = Path(root.anchor)
    with cooperative_path_lock(
        lock_anchor,
        str(root),
        lock_directory_name=_ARTIFACT_ROOT_LOCK_DIRECTORY_NAME,
    ):
        marker = _root_pending_marker(root)
        marker_exists = marker.exists()
        with _open_artifact_directory(root.parent) as (parent_fd, parent_identity):
            marker_name = marker.name
            if not marker_exists:
                try:
                    _create_pending_root_marker(
                        parent_fd,
                        root.parent,
                        parent_identity,
                        marker_name,
                        root,
                    )
                except FileExistsError:
                    marker_exists = True
            if marker_exists:
                # Gone means the other container finished; the root is checked below.
                with suppress(FileNotFoundError):
                    _validate_pending_root_marker(
                        parent_fd,
                        root.parent,
                        parent_identity,
                        marker_name,
                        root,
                    )
            _sync_open_directory(parent_fd, root.parent, parent_identity)

            try:
                root_stat = _stat_directory_entry(root, parent_fd=parent_fd)
            except FileNotFoundError:
                with suppress(FileExistsError):
                    if parent_fd is None:
                        root.mkdir()
                    else:
                        os.mkdir(root.name, dir_fd=parent_fd)
                root_stat = _stat_directory_entry(root, parent_fd=parent_fd)
            if _is_windows_reparse_point(root_stat) or not stat.S_ISDIR(root_stat.st_mode):
                raise NotADirectoryError(f"Artifact store root is not a directory: {root}")
            root_identity = _stat_identity(root_stat)
            with _open_artifact_directory(root, parent_fd=parent_fd) as (
                root_fd,
                opened_root_identity,
            ):
                if opened_root_identity != root_identity:
                    raise ArtifactStoreUnavailableError(
                        "Local artifact store root changed during initialization."
                    )
                _sync_open_directory(root_fd, root, opened_root_identity)
            _sync_open_directory(parent_fd, root.parent, parent_identity)
            with suppress(FileNotFoundError):
                if parent_fd is None:
                    marker.unlink()
                else:
                    os.unlink(marker_name, dir_fd=parent_fd)
            _sync_open_directory(parent_fd, root.parent, parent_identity)
            return root_identity


def _create_pending_root_marker(
    parent_fd: int | None,
    parent: Path,
    parent_identity: tuple[int, int],
    marker_name: str,
    root: Path,
) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
        | _OPEN_NOFOLLOW_FLAG
    )
    marker_fd = (
        os.open(parent / marker_name, flags, 0o600)
        if parent_fd is None
        else os.open(marker_name, flags, 0o600, dir_fd=parent_fd)
    )
    try:
        _require_directory_identity(parent_fd, parent, parent_identity)
        payload = _root_pending_marker_payload(root)
        written = 0
        while written < len(payload):
            chunk_size = os.write(marker_fd, payload[written:])
            if chunk_size <= 0:
                raise OSError("Local artifact root pending marker write made no progress.")
            written += chunk_size
        _sync_descriptor(marker_fd)
    finally:
        os.close(marker_fd)


def _validate_pending_root_marker(
    parent_fd: int | None,
    parent: Path,
    parent_identity: tuple[int, int],
    marker_name: str,
    root: Path,
) -> None:
    marker_fd = _open_artifact_file(
        parent_fd,
        parent,
        parent_identity,
        marker_name,
        missing_message="Local artifact root pending marker disappeared.",
    )
    try:
        with os.fdopen(marker_fd, "rb", closefd=False) as file:
            payload = file.read()
        expected = _root_pending_marker_payload(root)
        if not expected.startswith(payload):
            raise ArtifactStoreUnavailableError("Local artifact root pending marker is invalid.")
        _sync_descriptor(marker_fd)
    finally:
        os.close(marker_fd)


def _sync_descriptor(descriptor: int) -> None:
    if sys.platform != "darwin":
        os.fsync(descriptor)
        return
    if _FCNTL_MODULE is None or _DARWIN_FULL_SYNC_COMMAND is None:
        raise ArtifactStoreUnavailableError(
            "Local artifact publication requires F_FULLFSYNC on macOS."
        )
    _FCNTL_MODULE.fcntl(descriptor, _DARWIN_FULL_SYNC_COMMAND)


def _sync_directory_path(path: Path, *, expected_identity: tuple[int, int] | None = None) -> None:
    """Open and synchronize one directory without following a replacement link."""

    flags = _OPEN_READ_FLAGS | _OPEN_DIRECTORY_FLAG | _OPEN_NOFOLLOW_FLAG
    descriptor = os.open(path, flags)
    try:
        current = os.fstat(descriptor)
        if _is_windows_reparse_point(current) or not stat.S_ISDIR(current.st_mode):
            raise ArtifactStoreUnavailableError(
                f"Local artifact directory could not be synchronized safely: {path}"
            )
        if expected_identity is not None and _stat_identity(current) != expected_identity:
            raise ArtifactStoreUnavailableError(
                f"Local artifact directory changed before synchronization: {path}"
            )
        _sync_descriptor(descriptor)
    finally:
        os.close(descriptor)


def _sync_open_directory(
    directory_fd: int | None,
    path: Path,
    expected_identity: tuple[int, int],
) -> None:
    if directory_fd is None:
        _sync_directory_path(path, expected_identity=expected_identity)
        return
    _require_directory_identity(directory_fd, path, expected_identity)
    _sync_descriptor(directory_fd)


@contextmanager
def _open_store_root(
    path: Path,
    expected_identity: tuple[int, int],
) -> Iterator[int | None]:
    before = _require_store_root_identity(path, expected_identity)
    if not _SUPPORTS_DIRECTORY_FD:
        try:
            yield None
        finally:
            _require_store_root_identity(path, expected_identity)
        return

    flags = _OPEN_READ_FLAGS | _OPEN_DIRECTORY_FLAG | _OPEN_NOFOLLOW_FLAG
    try:
        root_fd = os.open(path, flags)
    except OSError as exc:
        raise ArtifactStoreUnavailableError(
            "Local artifact store root could not be opened safely."
        ) from exc
    try:
        after = os.fstat(root_fd)
        if (
            _is_windows_reparse_point(after)
            or not stat.S_ISDIR(after.st_mode)
            or _stat_identity(before) != _stat_identity(after)
            or _stat_identity(after) != expected_identity
        ):
            raise ArtifactStoreUnavailableError(
                "Local artifact store root changed while it was being opened."
            )
        try:
            yield root_fd
        finally:
            _require_store_root_identity(path, expected_identity)
    finally:
        os.close(root_fd)


def _require_store_root_identity(
    path: Path,
    expected_identity: tuple[int, int],
) -> os.stat_result:
    try:
        current = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        raise ArtifactStoreUnavailableError("Local artifact store root is unavailable.") from exc
    if (
        _is_windows_reparse_point(current)
        or not stat.S_ISDIR(current.st_mode)
        or _stat_identity(current) != expected_identity
    ):
        raise ArtifactStoreUnavailableError(
            "Local artifact store root changed after initialization."
        )
    return current


def _write_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact: ArtifactMetadata,
    content: bytes,
    report_phase: Callable[[ArtifactWriteSettlementPhase], None] | None = None,
) -> tuple[int, int]:
    target = _artifact_dir(root, artifact.id)
    staging_name = f"{artifact.id}.staging-{uuid4().hex}"
    staging = root / staging_name
    published = False
    staging_created = False
    created_identity: tuple[int, int] | None = None
    try:
        with _open_store_root(root, root_identity) as root_fd:
            try:
                if root_fd is None:
                    staging.mkdir(mode=0o700, parents=False)
                else:
                    os.mkdir(staging_name, mode=0o700, dir_fd=root_fd)
                staging_created = True
            except FileExistsError as exc:  # pragma: no cover - UUID collision
                raise ArtifactStoreUnavailableError(
                    "Local artifact staging directory already exists."
                ) from exc

            created_identity = _stat_identity(_stat_directory_entry(staging, parent_fd=root_fd))
            try:
                with _open_artifact_directory(staging, parent_fd=root_fd) as (
                    directory_fd,
                    directory_identity,
                ):
                    _write_artifact_file(
                        directory_fd,
                        staging,
                        directory_identity,
                        _CONTENT_FILE,
                        content,
                    )
                    metadata_bytes = json.dumps(
                        artifact.model_dump(mode="json"),
                        sort_keys=True,
                        indent=2,
                    ).encode("utf-8")
                    _write_artifact_file(
                        directory_fd,
                        staging,
                        directory_identity,
                        _METADATA_FILE,
                        metadata_bytes,
                    )
                    _sync_open_directory(directory_fd, staging, directory_identity)
                if report_phase is not None:
                    report_phase(ArtifactWriteSettlementPhase.COMMIT)
                try:
                    _rename_directory_no_replace(
                        staging,
                        target,
                        parent_fd=root_fd,
                    )
                    published = True
                    _sync_open_directory(root_fd, root, root_identity)
                except OSError as exc:
                    if exc.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                        raise FileExistsError(f"Artifact already exists: {artifact.id}") from exc
                    raise
            except BaseException as primary_error:
                if report_phase is not None:
                    report_phase(ArtifactWriteSettlementPhase.CLEANUP)
                try:
                    if not published:
                        _remove_artifact_directory_if_unchanged(
                            staging,
                            created_identity,
                            parent_fd=root_fd,
                            ignore_errors=False,
                        )
                        try:
                            _stat_directory_entry(staging, parent_fd=root_fd)
                        except FileNotFoundError:
                            _sync_open_directory(root_fd, root, root_identity)
                        else:
                            raise ArtifactStoreUnavailableError(
                                "Local artifact staging cleanup could not prove absence."
                            )
                except BaseException as cleanup_error:
                    _detach_redundant_cleanup_context(cleanup_error, primary_error)
                    raise ArtifactStoreUnavailableError(
                        "Local artifact publication failed and staging cleanup also failed."
                    ) from BaseExceptionGroup(
                        "Local artifact publication and staging cleanup failures.",
                        [primary_error, cleanup_error],
                    )
                raise _AbsentLocalArtifactError(primary_error) from primary_error
            return created_identity
    except BaseException as error:
        if published:
            published_error = error.error if isinstance(error, _AbsentLocalArtifactError) else error
            raise _PublishedLocalArtifactError(published_error) from published_error
        if isinstance(error, _AbsentLocalArtifactError):
            raise
        if not staging_created:
            raise _AbsentLocalArtifactError(error) from error
        raise


def _write_generated_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact: ArtifactMetadata,
    content: bytes,
    report_phase: Callable[[ArtifactWriteSettlementPhase], None],
) -> tuple[int, int]:
    published_identity: tuple[int, int] | None = None
    write_error: BaseException | None = None
    try:
        with _artifact_ownership_lock(root, artifact.id):
            try:
                require_publication_open(root, root_identity, artifact)
                published_identity = _write_artifact(
                    root,
                    root_identity,
                    artifact,
                    content,
                    report_phase,
                )
            except BaseException as error:
                # Keep the body outcome until the lock has physically released so
                # teardown cannot replace publication state or failure evidence.
                write_error = error
    except BaseException as lock_error:
        if isinstance(write_error, _PublishedLocalArtifactError):
            combined_error = ArtifactStoreUnavailableError(
                "Local artifact publication and ownership-lock cleanup both failed."
            )
            combined_error.__cause__ = BaseExceptionGroup(
                "Local artifact publication and ownership-lock cleanup failures.",
                [write_error.error, lock_error],
            )
            raise _PublishedLocalArtifactError(combined_error) from combined_error
        if write_error is not None:
            combined_error = ArtifactStoreUnavailableError(
                "Local artifact publication and ownership-lock cleanup both failed."
            )
            combined_error.__cause__ = BaseExceptionGroup(
                "Local artifact publication and ownership-lock cleanup failures.",
                [write_error, lock_error],
            )
            if isinstance(write_error, _AbsentLocalArtifactError):
                raise _AbsentLocalArtifactError(combined_error) from combined_error
            raise combined_error from combined_error.__cause__
        if published_identity is not None:
            raise _PublishedLocalArtifactError(lock_error) from lock_error
        raise _AbsentLocalArtifactError(lock_error) from lock_error
    if write_error is not None:
        raise write_error
    if published_identity is None:  # pragma: no cover - write returned without an outcome
        raise AssertionError("Generated artifact publication produced no result.")
    return published_identity


def _put_deterministic_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact: ArtifactMetadata,
    content: bytes,
    report_phase: Callable[[ArtifactWriteSettlementPhase], None],
) -> ArtifactMetadata:
    with _artifact_ownership_lock(root, artifact.id):
        require_publication_open(root, root_identity, artifact)
        for attempt in range(3):
            try:
                _write_artifact(
                    root,
                    root_identity,
                    artifact,
                    content,
                    report_phase,
                )
            except _AbsentLocalArtifactError as write_failure:
                if not isinstance(write_failure.error, FileExistsError):
                    raise
                try:
                    existing = _read_artifact(root, root_identity, artifact.id, None)
                except (FileNotFoundError, ValueError) as read_error:
                    if attempt >= 2:
                        raise _AbsentLocalArtifactError(read_error) from read_error
                    _remove_matching_incomplete_artifact(
                        root,
                        root_identity,
                        artifact,
                        content,
                    )
                    continue
                try:
                    _require_matching_artifact(existing, expected=artifact, content=content)
                except ValueError as conflict:
                    raise _AbsentLocalArtifactError(conflict) from conflict
                try:
                    _sync_existing_artifact(root, root_identity, artifact.id)
                except BaseException as sync_error:
                    raise _PublishedLocalArtifactError(sync_error) from sync_error
                return existing.metadata
            else:
                return artifact
        raise AssertionError("Artifact write retry loop did not terminate.")


def _remove_matching_incomplete_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact: ArtifactMetadata,
    content: bytes,
) -> bool:
    """Remove only a legacy partial directory for the same deterministic write."""

    target = _artifact_dir(root, artifact.id)
    with _open_store_root(root, root_identity) as root_fd:
        try:
            with _open_artifact_directory(target, parent_fd=root_fd) as (
                directory_fd,
                directory_identity,
            ):
                names = set(
                    os.listdir(directory_fd) if directory_fd is not None else os.listdir(target)
                )
                if not names <= {_CONTENT_FILE, _METADATA_FILE}:
                    raise ArtifactIdentityConflictError(
                        "Incomplete artifact directory contains unexpected entries."
                    )
                if _CONTENT_FILE in names:
                    content_fd = _open_artifact_file(
                        directory_fd,
                        target,
                        directory_identity,
                        _CONTENT_FILE,
                        missing_message=f"Artifact content not found: {artifact.id}",
                    )
                    with os.fdopen(content_fd, "rb") as file:
                        existing_content = file.read()
                    if existing_content != content:
                        raise ArtifactIdentityConflictError(
                            "Incomplete artifact content conflicts with deterministic retry."
                        )
                if _METADATA_FILE in names:
                    try:
                        existing_metadata = _load_metadata_from_directory(
                            target,
                            directory_fd,
                            directory_identity,
                        )
                    except FileNotFoundError:
                        pass
                    except ValueError as exc:
                        # Unreadable metadata (invalid JSON, schema or id) cannot be
                        # proven to belong to this deterministic write.
                        raise ArtifactIdentityConflictError(
                            "Incomplete artifact metadata conflicts with deterministic retry."
                        ) from exc
                    else:
                        comparable_existing = existing_metadata.model_dump(
                            mode="json",
                            exclude={"created_at"},
                        )
                        comparable_expected = artifact.model_dump(
                            mode="json",
                            exclude={"created_at"},
                        )
                        if comparable_existing != comparable_expected:
                            raise ArtifactIdentityConflictError(
                                "Incomplete artifact metadata conflicts with deterministic retry."
                            )
                        if _CONTENT_FILE in names:
                            return False
                incomplete_identity = directory_identity
        except FileNotFoundError:
            return True
        except ArtifactIdentityConflictError:
            raise
        except ValueError as exc:
            # A safety check refused what sits at the id (a non-directory path,
            # a symlinked or non-regular file, or one that changed while being
            # opened). It cannot be proven to belong to this write. Real OS
            # failures stay ArtifactStoreUnavailableError.
            raise ArtifactIdentityConflictError(
                "Artifact at the deterministic id failed a safety check."
            ) from exc
        quarantine_name = f"{artifact.id}.partial-{uuid4().hex}"
        quarantine = root / quarantine_name
        try:
            if root_fd is None:
                target.rename(quarantine)
            else:
                os.rename(
                    artifact.id,
                    quarantine_name,
                    src_dir_fd=root_fd,
                    dst_dir_fd=root_fd,
                )
        except FileNotFoundError:
            return True
        claimed_identity = _stat_identity(_stat_directory_entry(quarantine, parent_fd=root_fd))
        if claimed_identity != incomplete_identity:
            try:
                if root_fd is None:
                    quarantine.rename(target)
                else:
                    os.rename(
                        quarantine_name,
                        artifact.id,
                        src_dir_fd=root_fd,
                        dst_dir_fd=root_fd,
                    )
            except OSError as exc:
                raise ArtifactStoreUnavailableError(
                    "A completed artifact raced legacy partial-write recovery."
                ) from exc
            return False
        _remove_artifact_directory_if_unchanged(
            quarantine,
            incomplete_identity,
            parent_fd=root_fd,
            ignore_errors=False,
        )
        try:
            _stat_directory_entry(quarantine, parent_fd=root_fd)
        except FileNotFoundError:
            return True
        return False


def _rename_directory_no_replace(
    source: Path,
    target: Path,
    *,
    parent_fd: int | None,
) -> None:
    """Atomically publish a staged directory without replacing any target."""

    if os.name == "nt":
        os.rename(source, target)
        return
    if sys.platform == "darwin":
        if parent_fd is None:
            _call_native_rename(
                "renamex_np",
                (os.fsencode(source), os.fsencode(target), _RENAME_EXCL),
            )
        else:
            _call_native_rename(
                "renameatx_np",
                (
                    parent_fd,
                    os.fsencode(source.name),
                    parent_fd,
                    os.fsencode(target.name),
                    _RENAME_EXCL,
                ),
            )
        return
    if sys.platform.startswith("linux"):
        source_fd = _AT_FDCWD if parent_fd is None else parent_fd
        target_fd = _AT_FDCWD if parent_fd is None else parent_fd
        source_path = source if parent_fd is None else Path(source.name)
        target_path = target if parent_fd is None else Path(target.name)
        try:
            _call_native_rename(
                "renameat2",
                (
                    source_fd,
                    os.fsencode(source_path),
                    target_fd,
                    os.fsencode(target_path),
                    _RENAME_NOREPLACE,
                ),
            )
        except OSError as exc:
            if exc.errno not in _NOREPLACE_UNSUPPORTED_ERRNOS:
                raise
            _publish_without_native_noreplace(source, target, parent_fd=parent_fd)
        return
    raise ArtifactStoreUnavailableError(
        "Local artifact publication requires atomic no-replace rename support."
    )


def _publish_without_native_noreplace(
    source: Path,
    target: Path,
    *,
    parent_fd: int | None,
) -> None:
    """Publish without replacing a target where the filesystem refuses RENAME_NOREPLACE.

    Some network and FUSE filesystems reject the flag with EINVAL or ENOTSUP. A
    regular file is then published with ``link`` and ``unlink``: ``link`` fails
    when the target name exists. A directory is published with a plain ``rename``
    after checking that the target is absent. ``rename`` fails for an existing
    non-directory or non-empty directory, so a published artifact, which always
    holds files, is never replaced.
    """

    source_name: str | Path = source if parent_fd is None else source.name
    target_name: str | Path = target if parent_fd is None else target.name
    source_stat = _stat_directory_entry(source, parent_fd=parent_fd)
    if stat.S_ISREG(source_stat.st_mode):
        os.link(
            source_name,
            target_name,
            src_dir_fd=parent_fd,
            dst_dir_fd=parent_fd,
            follow_symlinks=False,
        )
        os.unlink(source_name, dir_fd=parent_fd)
        return
    if not stat.S_ISDIR(source_stat.st_mode):
        raise ArtifactStoreUnavailableError(
            "Local artifact publication without native no-replace rename supports only "
            "regular files and directories."
        )
    try:
        _stat_directory_entry(target, parent_fd=parent_fd)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target))
    os.rename(source_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)


def _call_native_rename(function_name: str, arguments: tuple[object, ...]) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        function = getattr(libc, function_name)
    except AttributeError as exc:
        raise ArtifactStoreUnavailableError(
            "Atomic no-replace rename is unavailable on this platform."
        ) from exc
    function.restype = ctypes.c_int
    if function(*arguments) == 0:
        return
    error_number = ctypes.get_errno()
    raise OSError(error_number, os.strerror(error_number))


def _read_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact_id: str,
    max_bytes: int | None,
    offset: int = 0,
) -> ArtifactReadResult:
    target = _artifact_dir(root, artifact_id)
    with (
        _open_store_root(root, root_identity) as root_fd,
        _open_artifact_directory(target, parent_fd=root_fd) as (
            directory_fd,
            directory_identity,
        ),
    ):
        metadata = _load_metadata_from_directory(
            target,
            directory_fd,
            directory_identity,
        )
        from cayu.artifacts.access import require_artifact

        require_artifact(metadata)
        content_fd = _open_artifact_file(
            directory_fd,
            target,
            directory_identity,
            _CONTENT_FILE,
            missing_message=f"Artifact content not found: {artifact_id}",
        )
        with os.fdopen(content_fd, "rb") as file:
            total_bytes = os.fstat(file.fileno()).st_size
            if offset > total_bytes:
                raise ValueError("offset exceeds artifact size.")
            file.seek(offset)
            content = file.read() if max_bytes is None else file.read(max_bytes)
            total_bytes = os.fstat(file.fileno()).st_size
    total_bytes = max(total_bytes, len(content))
    return ArtifactReadResult(
        metadata=metadata,
        content=content,
        total_bytes=total_bytes,
        truncated=total_bytes > offset + len(content),
        offset=offset,
    )


def _sync_existing_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact_id: str,
) -> None:
    """Re-establish durability before acknowledging an exact deterministic retry."""

    target = _artifact_dir(root, artifact_id)
    with (
        _open_store_root(root, root_identity) as root_fd,
        _open_artifact_directory(target, parent_fd=root_fd) as (
            directory_fd,
            directory_identity,
        ),
    ):
        for filename, missing_message in (
            (_CONTENT_FILE, f"Artifact content not found: {artifact_id}"),
            (_METADATA_FILE, f"Artifact metadata not found: {artifact_id}"),
        ):
            file_fd = _open_artifact_file(
                directory_fd,
                target,
                directory_identity,
                filename,
                missing_message=missing_message,
            )
            try:
                _sync_descriptor(file_fd)
            finally:
                os.close(file_fd)
        _sync_open_directory(directory_fd, target, directory_identity)
        _sync_open_directory(root_fd, root, root_identity)


def _list_artifacts(
    root: Path,
    root_identity: tuple[int, int],
    scope: ArtifactScope | None,
    session_id: str | None,
    agent_name: str | None,
    environment_name: str | None,
    limit: int | None,
) -> ArtifactListResult:
    inventory = BoundedArtifactListing(limit)
    filters = ArtifactScanFilter(scope, session_id, agent_name, environment_name)
    for artifact in _iter_artifacts(root, root_identity):
        if filters.matches(artifact):
            inventory.add(artifact)
    return inventory.result()


def _count_session_artifacts(
    root: Path, root_identity: tuple[int, int], session_ids: tuple[str, ...]
) -> dict[str, int]:
    # One inventory pass counts every session of the page.
    counts = dict.fromkeys(session_ids, 0)
    for artifact in _iter_artifacts(root, root_identity):
        if artifact.scope == ArtifactScope.SESSION and artifact.session_id in counts:
            counts[artifact.session_id] += 1
    return counts


def _iter_artifacts(
    root: Path, root_identity: tuple[int, int]
) -> Generator[ArtifactMetadata, None, None]:
    with (
        _open_store_root(root, root_identity) as root_fd,
        os.scandir(root_fd if root_fd is not None else root) as entries,
    ):
        for entry in entries:
            name = entry.name
            if _ARTIFACT_ID_PATTERN.fullmatch(name) is None:
                continue
            try:
                artifact = _load_metadata(root / name, parent_fd=root_fd)
            except FileNotFoundError:
                # Only a disappeared entry is absent. Missing files inside a
                # surviving artifact cannot prove a complete ownership inventory.
                try:
                    _stat_directory_entry(root / name, parent_fd=root_fd)
                except FileNotFoundError:
                    continue
                raise ValueError(
                    "Local artifact inventory contains an incomplete artifact."
                ) from None
            from cayu.artifacts.access import visible

            if not visible(artifact):
                continue
            yield artifact


def _delete_artifact(
    root: Path,
    root_identity: tuple[int, int],
    artifact_id: str,
    *,
    closure_claim: ArtifactClosureClaim | None = None,
    store_id: str | None = None,
) -> None:
    target = _artifact_dir(root, artifact_id)
    with (
        _artifact_ownership_lock(root, target.name),
        _open_store_root(root, root_identity) as root_fd,
    ):
        if closure_claim is not None:
            delete_claimed_artifact(
                root, root_identity, root_fd, store_id, closure_claim, artifact_id
            )
            return
        try:
            with _open_artifact_directory(target, parent_fd=root_fd) as (
                directory_fd,
                directory_identity,
            ):
                from cayu.artifacts.access import require_artifact

                require_artifact(
                    _load_metadata_from_directory(target, directory_fd, directory_identity)
                )
                if any(
                    name.startswith("pin_")
                    for name in os.listdir(directory_fd if directory_fd is not None else target)
                ):
                    raise ValueError("Artifact is retained by a durable pin.")
        except FileNotFoundError:
            from cayu.artifacts.access import _active

            if _active.get() is not None:
                raise
            return
        _remove_artifact_directory_if_unchanged(
            target,
            directory_identity,
            parent_fd=root_fd,
            ignore_errors=False,
        )


def _artifact_has_pins(root: Path, root_identity: tuple[int, int], artifact_id: str) -> bool:
    target = _artifact_dir(root, artifact_id)
    with (
        _artifact_ownership_lock(root, target.name),
        _open_store_root(root, root_identity) as root_fd,
    ):
        try:
            with _open_artifact_directory(target, parent_fd=root_fd) as (directory_fd, _):
                return any(
                    name.startswith("pin_")
                    for name in os.listdir(directory_fd if directory_fd is not None else target)
                )
        except FileNotFoundError:
            return False


def _artifact_dir(root: Path, artifact_id: str) -> Path:
    try:
        artifact_id = require_clean_nonblank(artifact_id, "artifact_id")
        artifact_id = require_unicode_scalar_text(artifact_id, "artifact_id")
    except ValueError as exc:
        raise InvalidArtifactIdError(str(exc)) from exc
    if _ARTIFACT_ID_PATTERN.fullmatch(artifact_id) is None:
        raise InvalidArtifactIdError(
            "Artifact id must match the local artifact id format `art_` plus 32 lowercase "
            "hexadecimal characters."
        )
    return root / artifact_id


def _load_metadata(
    artifact_dir: Path,
    *,
    parent_fd: int | None = None,
) -> ArtifactMetadata:
    with _open_artifact_directory(artifact_dir, parent_fd=parent_fd) as (
        directory_fd,
        directory_identity,
    ):
        artifact = _load_metadata_from_directory(
            artifact_dir,
            directory_fd,
            directory_identity,
        )
        content_fd = _open_artifact_file(
            directory_fd,
            artifact_dir,
            directory_identity,
            _CONTENT_FILE,
            missing_message=f"Artifact content not found: {artifact_dir.name}",
        )
        try:
            content_size = os.fstat(content_fd).st_size
        finally:
            os.close(content_fd)
        if content_size != artifact.size_bytes:
            raise ValueError(f"Artifact content size does not match metadata: {artifact_dir.name}")
        return artifact


def _load_metadata_from_directory(
    artifact_dir: Path,
    directory_fd: int | None,
    directory_identity: tuple[int, int],
) -> ArtifactMetadata:
    metadata_fd = _open_artifact_file(
        directory_fd,
        artifact_dir,
        directory_identity,
        _METADATA_FILE,
        missing_message=f"Artifact metadata not found: {artifact_dir.name}",
    )
    try:
        with os.fdopen(metadata_fd, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Artifact metadata is not valid JSON: {artifact_dir.name}") from exc
    artifact = ArtifactMetadata.model_validate(payload)
    if artifact.id != artifact_dir.name:
        raise ValueError("Artifact metadata id does not match directory name.")
    return artifact


@contextmanager
def _open_artifact_directory(
    path: Path,
    *,
    parent_fd: int | None = None,
) -> Iterator[tuple[int | None, tuple[int, int]]]:
    before = _stat_directory_entry(path, parent_fd=parent_fd)
    if _is_windows_reparse_point(before) or not stat.S_ISDIR(before.st_mode):
        raise ValueError(f"Artifact path is not a regular directory: {path.name}")
    directory_identity = _stat_identity(before)
    if not _SUPPORTS_DIRECTORY_FD:
        try:
            yield None, directory_identity
        except Exception:
            raise
        else:
            _require_unchanged_directory(
                path,
                directory_identity,
                parent_fd=parent_fd,
            )
        return
    flags = _OPEN_READ_FLAGS | _OPEN_DIRECTORY_FLAG | _OPEN_NOFOLLOW_FLAG
    try:
        if parent_fd is None:
            directory_fd = os.open(path, flags)
        else:
            directory_fd = os.open(path.name, flags, dir_fd=parent_fd)
    except OSError as exc:
        if _is_unsafe_open_error(exc):
            raise ValueError(f"Artifact directory could not be opened safely: {path.name}") from exc
        raise ArtifactStoreUnavailableError(
            f"Artifact directory could not be opened: {path.name}"
        ) from exc
    try:
        after = os.fstat(directory_fd)
        if (
            _is_windows_reparse_point(after)
            or not stat.S_ISDIR(after.st_mode)
            or _stat_identity(before) != _stat_identity(after)
        ):
            raise ValueError(f"Artifact directory changed while it was being opened: {path.name}")
        opened_identity = _stat_identity(after)
        try:
            yield directory_fd, opened_identity
        except Exception:
            raise
        else:
            _require_unchanged_directory(
                path,
                opened_identity,
                parent_fd=parent_fd,
            )
    finally:
        os.close(directory_fd)


def _open_artifact_file(
    directory_fd: int | None,
    directory_path: Path,
    directory_identity: tuple[int, int],
    filename: str,
    *,
    missing_message: str,
) -> int:
    before = _stat_artifact_file(
        directory_fd,
        directory_path,
        directory_identity,
        filename,
        missing_message=missing_message,
    )
    if _is_windows_reparse_point(before) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"Artifact file is not a regular file: {filename}")
    flags = _OPEN_READ_FLAGS | _OPEN_NOFOLLOW_FLAG
    try:
        if directory_fd is not None:
            file_fd = os.open(filename, flags, dir_fd=directory_fd)
        else:
            file_fd = os.open(directory_path / filename, flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(missing_message) from exc
    except OSError as exc:
        if _is_unsafe_open_error(exc):
            raise ValueError(f"Artifact file could not be opened safely: {filename}") from exc
        raise ArtifactStoreUnavailableError(
            f"Artifact file could not be opened: {filename}"
        ) from exc
    try:
        after = os.fstat(file_fd)
        if (
            _is_windows_reparse_point(after)
            or not stat.S_ISREG(after.st_mode)
            or _stat_identity(before) != _stat_identity(after)
        ):
            raise ValueError(f"Artifact file changed while it was being opened: {filename}")
        _require_directory_identity(
            directory_fd,
            directory_path,
            directory_identity,
        )
    except Exception:
        os.close(file_fd)
        raise
    return file_fd


def _stat_artifact_file(
    directory_fd: int | None,
    directory_path: Path,
    directory_identity: tuple[int, int],
    filename: str,
    *,
    missing_message: str,
) -> os.stat_result:
    try:
        if directory_fd is not None:
            result = os.stat(filename, dir_fd=directory_fd, follow_symlinks=False)
        else:
            result = os.stat(directory_path / filename, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise FileNotFoundError(missing_message) from exc
    _require_directory_identity(
        directory_fd,
        directory_path,
        directory_identity,
    )
    return result


def _write_artifact_file(
    directory_fd: int | None,
    directory_path: Path,
    directory_identity: tuple[int, int],
    filename: str,
    content: bytes,
    *,
    on_created: Callable[[tuple[int, int]], None] | None = None,
) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
        | _OPEN_NOFOLLOW_FLAG
    )
    if directory_fd is not None:
        file_fd = os.open(filename, flags, 0o600, dir_fd=directory_fd)
    else:
        file_fd = os.open(directory_path / filename, flags, 0o600)
    try:
        if on_created is not None:
            on_created(_stat_identity(os.fstat(file_fd)))
        _require_directory_identity(
            directory_fd,
            directory_path,
            directory_identity,
        )
        with os.fdopen(file_fd, "wb", closefd=False) as file:
            file.write(content)
            file.flush()
            _sync_descriptor(file_fd)
    finally:
        os.close(file_fd)


def _stat_directory_entry(
    path: Path,
    *,
    parent_fd: int | None,
) -> os.stat_result:
    if parent_fd is None:
        return os.stat(path, follow_symlinks=False)
    return os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)


def _require_directory_identity(
    directory_fd: int | None,
    path: Path,
    expected_identity: tuple[int, int],
) -> None:
    if directory_fd is None:
        _require_unchanged_directory(path, expected_identity)
        return
    current = os.fstat(directory_fd)
    if (
        _is_windows_reparse_point(current)
        or not stat.S_ISDIR(current.st_mode)
        or _stat_identity(current) != expected_identity
    ):
        raise ValueError(f"Artifact directory changed while in use: {path.name}")


def _require_unchanged_directory(
    path: Path,
    expected_identity: tuple[int, int],
    *,
    parent_fd: int | None = None,
) -> None:
    try:
        current = _stat_directory_entry(path, parent_fd=parent_fd)
    except FileNotFoundError as exc:
        raise ValueError(f"Artifact directory disappeared while in use: {path.name}") from exc
    if (
        _is_windows_reparse_point(current)
        or not stat.S_ISDIR(current.st_mode)
        or _stat_identity(current) != expected_identity
    ):
        raise ValueError(f"Artifact directory changed while in use: {path.name}")


def _remove_artifact_directory_if_unchanged(
    path: Path,
    expected_identity: tuple[int, int] | None,
    *,
    parent_fd: int | None = None,
    ignore_errors: bool = True,
) -> None:
    if expected_identity is None:
        return
    try:
        current = _stat_directory_entry(path, parent_fd=parent_fd)
    except FileNotFoundError:
        return
    if (
        not _is_windows_reparse_point(current)
        and stat.S_ISDIR(current.st_mode)
        and _stat_identity(current) == expected_identity
    ):
        if parent_fd is None:
            shutil.rmtree(path, ignore_errors=ignore_errors)
        else:
            shutil.rmtree(path.name, ignore_errors=ignore_errors, dir_fd=parent_fd)


def _stat_identity(value: os.stat_result) -> tuple[int, int]:
    return value.st_dev, value.st_ino


def _is_windows_reparse_point(value: os.stat_result) -> bool:
    file_attributes = getattr(value, "st_file_attributes", 0)
    reparse_tag = getattr(value, "st_reparse_tag", 0)
    return bool(file_attributes & _WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT) or bool(reparse_tag)


def _is_unsafe_open_error(exc: OSError) -> bool:
    return exc.errno in {errno.ELOOP, errno.ENOTDIR}


def _change_artifact_pin(
    root: Path,
    root_identity: tuple[int, int],
    artifact_id: str,
    owner: str,
    acquire: bool,
) -> None:
    _change_pin(root, root_identity, artifact_id, owner, acquire, namespace="pin_")


def _change_resource_pin(
    root: Path, root_identity: tuple[int, int], artifact_id: str, owner: str, acquire: bool
) -> None:
    # Generic public pin/release cannot address this retention namespace, even
    # when the exact operation identity is known. Both use the deletion fence.
    _change_pin(root, root_identity, artifact_id, owner, acquire, namespace="pin_resource_")


def _change_pin(
    root: Path,
    root_identity: tuple[int, int],
    artifact_id: str,
    owner: str,
    acquire: bool,
    *,
    namespace: str,
) -> None:
    owner_digest = pin_owner_digest(owner)
    if not _supports_durable_publication():
        raise ArtifactStoreUnavailableError("Artifact pins require durable publication support.")
    name = namespace + owner_digest
    target = _artifact_dir(root, artifact_id)
    with (
        _artifact_ownership_lock(root, target.name),
        _open_store_root(root, root_identity) as root_fd,
        _open_artifact_directory(target, parent_fd=root_fd) as (directory_fd, identity),
    ):
        if directory_fd is None:
            raise ArtifactStoreUnavailableError("Artifact pins require directory handles.")
        _load_metadata_from_directory(target, directory_fd, identity)
        if acquire:
            descriptor = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_NONBLOCK | _OPEN_NOFOLLOW_FLAG,
                0o600,
                dir_fd=directory_fd,
            )
            try:
                info = os.fstat(descriptor)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 0:
                    raise ArtifactStoreUnavailableError("Invalid artifact pin marker.")
                _sync_descriptor(descriptor)
            finally:
                os.close(descriptor)
        else:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=directory_fd)
        _sync_descriptor(directory_fd)
