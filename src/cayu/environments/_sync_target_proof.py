"""Durable proof that a ``SyncBinding`` finalizes the exact target it bound."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    require_durable_clean_nonblank,
)

if TYPE_CHECKING:
    from cayu.workspaces import Workspace

_LOGGER = logging.getLogger(__name__)
_PROOF_VERSION = 1


@dataclass(frozen=True, slots=True)
class SyncTargetProof:
    """Target identity captured at bind time and verified before copy-back.

    ``resource_key_digest`` hashes the canonical ``resource_key`` of the bound
    target (``None`` only when a custom workspace embeds non-JSON objects in its
    key). ``local_host``, ``local_boot_id``, ``local_dev``, and ``local_ino``
    record a local target directory's filesystem identity within one boot.
    ``seal`` is the unique token stored inside the target itself when the target
    workspace supports internal bind seals.
    """

    resource_key_digest: str | None = None
    local_host: str | None = None
    local_boot_id: str | None = None
    local_dev: int | None = None
    local_ino: int | None = None
    seal: str | None = None

    def to_json(self) -> dict[str, Any]:
        local: dict[str, Any] | None = None
        if self.local_dev is not None and self.local_ino is not None:
            local = {
                "host": self.local_host,
                "boot_id": self.local_boot_id,
                "dev": self.local_dev,
                "ino": self.local_ino,
            }
        return {
            "version": _PROOF_VERSION,
            "resource_key_digest": self.resource_key_digest,
            "local": local,
            "seal": self.seal,
        }

    @classmethod
    def from_json(cls, raw: object) -> SyncTargetProof:
        if type(raw) is not dict:
            raise ValueError("SyncBinding recovery target_proof must be an object or null.")
        data = copy_durable_json_object(raw, "SyncBinding recovery target_proof")
        if data.get("version") != _PROOF_VERSION:
            raise ValueError("SyncBinding recovery target_proof has an unsupported version.")
        if not set(data).issubset({"version", "resource_key_digest", "local", "seal"}):
            raise ValueError("SyncBinding recovery target_proof has unsupported fields.")
        raw_digest = data.get("resource_key_digest")
        if raw_digest is not None:
            if type(raw_digest) is not str:
                raise ValueError("SyncBinding recovery target resource digest must be a string.")
            raw_digest = require_durable_clean_nonblank(
                raw_digest, "SyncBinding recovery target resource digest"
            )
        raw_seal = data.get("seal")
        if raw_seal is not None:
            if type(raw_seal) is not str:
                raise ValueError("SyncBinding recovery target seal must be a string.")
            raw_seal = require_durable_clean_nonblank(raw_seal, "SyncBinding recovery target seal")
        local_host: str | None = None
        local_boot_id: str | None = None
        local_dev: int | None = None
        local_ino: int | None = None
        raw_local = data.get("local")
        if raw_local is not None:
            if type(raw_local) is not dict or set(raw_local) != {"host", "boot_id", "dev", "ino"}:
                raise ValueError("SyncBinding recovery target local identity is invalid.")
            host = raw_local.get("host")
            boot_id = raw_local.get("boot_id")
            dev = raw_local.get("dev")
            ino = raw_local.get("ino")
            if host is not None:
                if type(host) is not str:
                    raise ValueError("SyncBinding recovery target host must be a string.")
                local_host = require_durable_clean_nonblank(
                    host, "SyncBinding recovery target host"
                )
            if boot_id is not None:
                if type(boot_id) is not str:
                    raise ValueError("SyncBinding recovery target boot_id must be a string.")
                local_boot_id = require_durable_clean_nonblank(
                    boot_id, "SyncBinding recovery target boot_id"
                )
            if type(dev) is not int or type(ino) is not int or ino <= 0:
                raise ValueError("SyncBinding recovery target device and inode must be integers.")
            local_dev, local_ino = dev, ino
        return cls(
            resource_key_digest=raw_digest,
            local_host=local_host,
            local_boot_id=local_boot_id,
            local_dev=local_dev,
            local_ino=local_ino,
            seal=raw_seal,
        )


def _normalize_resource_key_value(value: object) -> tuple[bool, Any]:
    if value is None or type(value) in {bool, int, str}:
        return True, value
    if type(value) is float:
        return (math.isfinite(value), value)
    if type(value) is tuple:
        normalized: list[Any] = ["__tuple__"]
        for item in value:
            ok, encoded = _normalize_resource_key_value(item)
            if not ok:
                return False, None
            normalized.append(encoded)
        return True, normalized
    if isinstance(value, PurePath):
        return True, ["__path__", str(value)]
    return False, None


def resource_key_digest(resource_key: tuple[object, ...]) -> str | None:
    """Return a stable SHA-256 digest for a JSON-serializable ``resource_key``."""

    ok, normalized = _normalize_resource_key_value(resource_key)
    if not ok:
        return None
    return hashlib.sha256(
        canonical_durable_json_bytes(normalized, "sync target resource key")
    ).hexdigest()


def _local_target_path(resource_key: tuple[object, ...]) -> Path | None:
    if (
        type(resource_key) is tuple
        and len(resource_key) == 2
        and resource_key[0] == "local"
        and type(resource_key[1]) is str
        and resource_key[1]
    ):
        return Path(resource_key[1])
    return None


def _host_and_boot_identity() -> tuple[str | None, str | None]:
    from cayu.runtime.local_execution_attempts import (
        _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY,
        local_execution_boot_id,
        local_execution_host_identity,
    )

    host = local_execution_host_identity()
    boot_id = local_execution_boot_id()
    return (
        None if host == _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY else host,
        None if boot_id == "unavailable" else boot_id,
    )


def _stat_local_directory(path: Path) -> tuple[str | None, str | None, int, int] | None:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISDIR(info.st_mode) or not info.st_ino:
        return None
    host, boot_id = _host_and_boot_identity()
    return host, boot_id, info.st_dev, info.st_ino


async def capture_sync_target_proof(
    target: Workspace,
    target_resource_key: tuple[object, ...],
    *,
    seal: str | None,
) -> SyncTargetProof:
    """Capture the target workspace's resource, filesystem, and seal proof."""

    del target
    digest = resource_key_digest(target_resource_key)
    local_path = _local_target_path(target_resource_key)
    local_identity = (
        None if local_path is None else await asyncio.to_thread(_stat_local_directory, local_path)
    )
    if local_identity is None:
        return SyncTargetProof(resource_key_digest=digest, seal=seal)
    host, boot_id, dev, ino = local_identity
    return SyncTargetProof(
        resource_key_digest=digest,
        local_host=host,
        local_boot_id=boot_id,
        local_dev=dev,
        local_ino=ino,
        seal=seal,
    )


def _target_proof_error(target_id: str, detail: str) -> RuntimeError:
    return RuntimeError(
        f"The target workspace {target_id!r} no longer carries the bind proof of this run "
        f"({detail}). Either it was emptied, replaced, restored from an older copy, or another "
        "bind took it over. SyncBinding changed nothing in the source workspace. If the "
        "original target can be restored, recover the session again then. Otherwise inspect "
        "the target, copy any needed work out by hand, and discard the sandbox."
    )


def require_matching_target_resource(
    target: Workspace,
    target_resource_key: tuple[object, ...],
    proof: SyncTargetProof,
) -> None:
    """Refuse recovery before claiming when ``target`` points at a different underlying resource."""

    if proof.resource_key_digest is None:
        return
    current_digest = resource_key_digest(target_resource_key)
    if current_digest != proof.resource_key_digest:
        raise RuntimeError(
            f"SyncBinding recovery resolved a different target workspace for {target.id!r}: "
            "its underlying location does not match the target that was bound. "
            "Nothing was changed in the source workspace. Point recovery at the original target "
            "workspace and recover the session again, or discard the sandbox if it is gone."
        )


def _verify_local_directory_identity(path: Path, proof: SyncTargetProof) -> str | None:
    try:
        info = os.stat(path, follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        return "the target directory is missing"
    if not stat.S_ISDIR(info.st_mode):
        return "the target directory was replaced"
    if (
        proof.local_dev is not None
        and proof.local_ino is not None
        and proof.local_host is not None
        and proof.local_boot_id is not None
    ):
        host, boot_id = _host_and_boot_identity()
        if (
            host == proof.local_host
            and boot_id == proof.local_boot_id
            and (info.st_dev, info.st_ino) != (proof.local_dev, proof.local_ino)
        ):
            return "the target directory was replaced"
    return None


async def verify_sync_target_proof(
    target: Workspace,
    target_resource_key: tuple[object, ...],
    proof: SyncTargetProof,
    *,
    recovered: bool = True,
) -> bool:
    """Verify resource/filesystem identity and the in-target bind seal before copy-back.

    Returns ``True`` when the bind seal was present and matched ``proof.seal``,
    or ``False`` when no seal was verified (either the workspace did not support
    seals at bind time, or a live non-recovered run removed the seal file while
    keeping the same target identity and should fall back to copied-file checks).
    """

    if proof.resource_key_digest is not None:
        current_digest = resource_key_digest(target_resource_key)
        if current_digest != proof.resource_key_digest:
            raise _target_proof_error(
                target.id, "its underlying location does not match the target that was bound"
            )
    local_path = _local_target_path(target_resource_key)
    if local_path is not None and proof.local_dev is not None and proof.local_ino is not None:
        problem = await asyncio.to_thread(_verify_local_directory_identity, local_path, proof)
        if problem is not None:
            raise _target_proof_error(target.id, problem)
    if proof.seal is None:
        return False
    if not target._supports_sync_bind_seal():
        raise _target_proof_error(target.id, "this target workspace cannot verify the bind seal")
    current_seal = await target._read_sync_bind_seal()
    if current_seal is None:
        if recovered:
            raise _target_proof_error(target.id, "the bind seal is missing")
        return False
    if current_seal != proof.seal:
        raise _target_proof_error(target.id, "the bind seal belongs to another bind")
    return True


async def clear_sync_target_seal_best_effort(target: Workspace, expected_seal: str) -> None:
    """Best-effort conditional removal of the bind seal after settlement completes."""

    if not target._supports_sync_bind_seal():
        return
    try:
        await target._clear_sync_bind_seal(expected_seal)
    except Exception:
        _LOGGER.debug(
            "SyncBinding could not remove the bind seal from target workspace %r.",
            target.id,
            exc_info=True,
        )
