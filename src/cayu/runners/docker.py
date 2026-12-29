"""Run commands in Docker containers.

See ``cayu guide untrusted-code`` for setup and examples.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import hashlib
import json
import os
import posixpath
import re
import secrets
import shlex
import shutil
import subprocess
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, cast
from uuid import uuid4

from cayu._validation import (
    canonical_durable_json_bytes,
    require_clean_nonblank,
    require_durable_clean_nonblank,
)
from cayu._work_areas import HostFolder, WorkArea, container_area
from cayu.capabilities import CapabilityDetail
from cayu.credentials import CredentialMode, CredentialModeInput, normalize_credential_mode
from cayu.immutable_inputs import DockerImmutableInputMount
from cayu.runners import _docker_command_receipt as command_receipt
from cayu.runners._admission_probes import EXECUTABLE_AVAILABILITY_SCRIPT
from cayu.runners._cleanup import (
    DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
    DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
    DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
    RUNNER_COMMAND_KILL_ATTEMPTS,
    RunnerCleanupPolicy,
    RunnerCleanupResult,
    cleanup_runner_command_with_diagnostic,
    preserve_sandbox_on_command_cleanup,
    runner_cleanup_observation_timeout,
    validate_cancel_timeout,
    validate_runner_cleanup_policy,
)
from cayu.runners._creation_cleanup import (
    CreationLease,
    acquire_creation_lease,
    drain_acquisition_restorations,
    drain_creation_cleanups,
    register_acquisition_restoration_retry,
    require_creation_cleanup_settled,
    retry_acquisition_settlement,
    settle_creation_cleanup,
)
from cayu.runners._diagnostics import runner_failure_fields
from cayu.runners._docker_cli import docker_cli_env, normalize_docker_cli_env_allowlist
from cayu.runners._durable_commands import DurableCommandRunner, redact_command_receipt_result
from cayu.runners._secrets import (
    merge_secret_env_values,
    normalize_runner_secret_env,
    redact_exec_result,
    resolved_secret_redactor,
    runner_env_file,
    validate_runner_env_file_environment,
    validate_secret_env_collisions,
)
from cayu.runners._subprocess import (
    SubprocessCommand,
    SubprocessLaunchRefused,
    copy_runner_env,
    remove_runner_env,
    run_subprocess,
    validate_binary_input_stream,
    validate_binary_output_stream,
    validate_output_limit,
    validate_runner_env_remove,
    validate_stdin,
    validate_timeout,
)
from cayu.runners.base import (
    DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ExecCommand,
    ExecResult,
    RemoteWorkspaceBranchCapability,
    Runner,
    RunnerBinaryStreamCapability,
    RunnerExecutionAdmissionObserver,
    RunnerWorkspaceCapabilityT,
    _clean_runner_preflight,
    _clear_preflight_traceback_frames,
    attach_cancellation_artifacts,
    copy_exec_command,
)
from cayu.runners.docker_workload import DockerImageIdentity, DockerWorkloadRestrictions
from cayu.runners.workloads import (
    BROWSER_FETCH_WORKLOAD_NAME,
    BROWSER_SESSION_WORKLOAD_NAME,
    PINNED_BROWSER_FETCH_WORKLOAD,
    PINNED_BROWSER_SESSION_WORKLOAD,
)
from cayu.tools.base import ToolExecutableRequirement, copy_tool_executable_probes

if TYPE_CHECKING:
    from cayu.environments.admission import (
        ExecutionEnvironmentAuthority,
        ExecutionToolRequirementEvidence,
    )
from cayu.vaults.base import SecretEnv, SecretRef, SecretResolver, resolve_secret_env
from cayu.vaults.redaction import SecretRedactor

DEFAULT_DOCKER_IMAGE = "debian:stable-slim"
DEFAULT_DOCKER_CWD = "/workspace"
DOCKER_COMMAND_STATE_DIR = "/tmp/cayu-docker-commands"
# Docker mounts /dev/shm separately, so it can have room when /tmp is full.
_DOCKER_RECEIPT_FALLBACK_PREFIX = "/dev/shm/cayu-docker-"
# Evidence-bearing runners must end every interrupted command's guest work:
# by removing the container, or by a confirmed command-tree kill that falls
# back to removing the container.
_STRICT_CLEANUP_POLICIES = frozenset({"sandbox", "command_or_sandbox"})
_DOCKER_LIFECYCLE_DIAGNOSTIC_MAX_BYTES = 300
DOCKER_PROCESS_LOCAL_OWNER_LABEL = "io.cayu.process-local-owner"
# Bounds the one blocking `docker rm -f` an interpreter-exit hook may run.
_DOCKER_EXIT_REMOVE_TIMEOUT_S = 15.0
# What closing waits for, by close action. Both end with the daemon unmounting the
# container's filesystem. On overlay storage that first writes out everything unwritten
# on the daemon's disk, whoever wrote it, so a busy disk makes either one slow.
_DOCKER_CLOSE_STEPS = {
    "remove": "`docker rm -f` (slow while the Docker daemon's disk is busy)",
    "stop": "`docker stop` (slow while the Docker daemon's disk is busy)",
}
_DOCKER_CONTAINER_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_DOCKER_IMAGE_ID_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
_DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT = r"""
import os
import signal
import time

main_candidates = []
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            # The parenthesized name can contain whitespace and parentheses.
            stat_fields = handle.read().rsplit(b")", 1)[1].split()
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            command = handle.read()
    except (FileNotFoundError, ProcessLookupError):
        continue
    if int(stat_fields[1]) == 1 and command in {
        b"sleep\x00infinity\x00",
        b"/bin/sleep\x00infinity\x00",
        b"/usr/bin/sleep\x00infinity\x00",
    }:
        main_candidates.append(pid)
if not main_candidates:
    raise SystemExit(71)
protected = {1, min(main_candidates), os.getpid(), os.getppid()}
stable_empty_observations = 0
for _ in range(100):
    candidates = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid in protected:
            continue
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                state = handle.read().rsplit(b")", 1)[1].split()[0]
            # A zombie leader can still have running worker threads.
            if state == b"Z" and len(os.listdir(f"/proc/{pid}/task")) <= 1:
                continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        candidates.append(pid)
    if not candidates:
        stable_empty_observations += 1
        if stable_empty_observations >= 3:
            raise SystemExit(0)
    else:
        stable_empty_observations = 0
        for pid in candidates:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(0.02)
raise SystemExit(70)
""".strip()

DockerCloseAction = Literal["remove", "stop", "none"]


@dataclass(frozen=True, slots=True)
class _DockerRuntimeEvidence:
    container_id: str
    image_id: str
    image_reference: str
    network_mode: str
    default_cwd: str
    runtime: str | None
    seccomp_profile_sha256: str | None
    restrictions: DockerWorkloadRestrictions
    image_identity: DockerImageIdentity
    toolchain_profile_fingerprint: str | None
    required_executables: tuple[str, ...]
    executable_availability: tuple[tuple[str, bool], ...]
    immutable_input_mounts: tuple[tuple[str, str], ...]
    observed_at: datetime
    valid_until: datetime
    executable_probes: tuple[ToolExecutableRequirement, ...] = ()

    @property
    def environment_fingerprint(self) -> str:
        material = {
            "container_id": self.container_id,
            "image_id": self.image_id,
            "image_reference": self.image_reference,
            "network_mode": self.network_mode,
            "default_cwd": self.default_cwd,
            "runtime": self.runtime,
            "seccomp_profile_sha256": self.seccomp_profile_sha256,
            "restrictions": self.restrictions.model_dump(mode="json"),
            "toolchain_profile_fingerprint": self.toolchain_profile_fingerprint,
            "required_executables": list(self.required_executables),
            "executable_probes": [probe.fingerprint for probe in self.executable_probes],
            "immutable_input_mounts": [list(value) for value in self.immutable_input_mounts],
        }
        return (
            "sha256:"
            + sha256(canonical_durable_json_bytes(material, "docker_runtime_evidence")).hexdigest()
        )

    @property
    def image_fingerprint(self) -> str:
        return self.image_identity.fingerprint


def docker_privilege_claims(
    restrictions: DockerWorkloadRestrictions,
    *,
    observed_at: datetime | None = None,
    valid_until: datetime | None = None,
):
    """Return the privilege claims one verified set of restrictions supports.

    The claims describe the guest user, capabilities, no-new-privileges and
    read-only root, which do not depend on the container's network. With an
    observation window they are live-verified strict evidence; without one they
    are ``available`` from the inspection made when the container was created.
    Weakened restrictions support neither claim.
    """

    from cayu.environments.admission import ExecutionCapabilityClaim

    if not restrictions.supports_strict_privilege_evidence:
        return tuple(
            ExecutionCapabilityClaim.unsupported(
                capability,
                reason_code="docker_privilege_restrictions_weakened",
                remediation_code="use_verified_docker_restrictions",
            )
            for capability in ("guest_privilege_containment", "unprivileged_guest")
        )
    details = (
        CapabilityDetail(name="nonroot", value=True),
        CapabilityDetail(name="uid", value=restrictions.uid),
        CapabilityDetail(name="gid", value=restrictions.gid),
        CapabilityDetail(name="read_only_root", value=restrictions.read_only_root),
        CapabilityDetail(name="no_new_privileges", value=restrictions.no_new_privileges),
        CapabilityDetail(name="cap_drop_all", value=True),
        CapabilityDetail(name="capability_add_empty", value=not restrictions.capability_add),
        CapabilityDetail(name="pids_limit", value=restrictions.pids_limit),
        CapabilityDetail(name="memory_bytes", value=restrictions.memory_bytes),
        CapabilityDetail(name="memory_swap_bytes", value=restrictions.memory_swap_bytes),
        CapabilityDetail(name="cpu_period_us", value=restrictions.cpu_period_us),
        CapabilityDetail(name="cpu_quota_us", value=restrictions.cpu_quota_us),
        CapabilityDetail(name="shm_size_bytes", value=restrictions.shm_size_bytes),
    )
    if observed_at is None:
        return tuple(
            ExecutionCapabilityClaim(
                capability=capability,
                state="available",
                proof_source="integration_validation",
                observation="available",
                adapter_details=details,
            )
            for capability in ("guest_privilege_containment", "unprivileged_guest")
        )
    return tuple(
        ExecutionCapabilityClaim(
            capability=capability,
            state="live_verified",
            proof_source="runtime_preflight",
            observation="supported",
            observed_at=observed_at,
            valid_until=valid_until,
            adapter_details=details,
        )
        for capability in ("guest_privilege_containment", "unprivileged_guest")
    )


class DockerContainerOwnershipError(RuntimeError):
    """Docker allocation did not yield an exact owned container identity."""


class DockerRuntimeConfigurationError(RuntimeError):
    """The exact created container does not match its declared restrictions."""

    def __init__(self, code: str) -> None:
        self.code = require_durable_clean_nonblank(code, "code")
        super().__init__(f"Docker runtime configuration verification failed: {self.code}.")


def _admission_probe_failure(result: ExecResult) -> DockerRuntimeConfigurationError:
    """Describe transport evidence without copying guest output or credentials."""
    code = (
        "admission_probe_timed_out" if result.timed_out else "admission_probe_completion_unverified"
    )
    error = DockerRuntimeConfigurationError(code)
    error.add_note(
        "Docker admission probe did not provide an exact completion receipt: "
        f"exit_code={result.exit_code}, timed_out={result.timed_out}, "
        f"cancelled={result.cancelled}, stderr_truncated={result.stderr_truncated}. "
        "Admission remains refused. Wait for allocation cleanup to finish before "
        "retrying; inspect Docker daemon health and load if it recurs."
    )
    return error


def _require_docker(docker_path: str | None) -> str:
    candidate = docker_path or shutil.which("docker")
    if not candidate:
        raise RuntimeError(
            "docker CLI not found. Install Docker "
            "(https://docs.docker.com/get-docker/) or pass docker_path=."
        )
    return candidate


def _validate_close_action(action: str) -> DockerCloseAction:
    if action not in {"remove", "stop", "none"}:
        raise ValueError("close_action must be 'remove', 'stop', or 'none'.")
    return cast("DockerCloseAction", action)


def _docker_lifecycle_redactor(
    env_overlay: Mapping[str, str] | None,
    docker_cli_env_allowlist: Sequence[str],
) -> SecretRedactor:
    values = [
        value
        for value in (
            *(env_overlay or {}).values(),
            *(os.environ.get(name) for name in docker_cli_env_allowlist),
        )
        if type(value) is str and value
    ]
    return SecretRedactor(values)


def _docker_lifecycle_detail(value: str, redactor: SecretRedactor) -> str:
    detail = redactor.redact_text_bounded(
        value.strip(),
        max_bytes=_DOCKER_LIFECYCLE_DIAGNOSTIC_MAX_BYTES,
    )
    return detail or "no stderr"


def _receipt_directories(operation_id: str) -> tuple[str, str]:
    """Where the guest may publish one operation's receipt, in the order it tries them."""

    name = f"receipt-{operation_id[7:]}"
    return f"{DOCKER_COMMAND_STATE_DIR}/{name}", f"{_DOCKER_RECEIPT_FALLBACK_PREFIX}{name}"


def _validate_guest_cwd(cwd: str) -> str:
    value = require_durable_clean_nonblank(cwd, "default_cwd")
    if not posixpath.isabs(value):
        raise ValueError("DockerRunner default_cwd must be an absolute guest path.")
    return posixpath.normpath(value)


def _validate_runtime(runtime: str | None) -> str | None:
    if runtime is None:
        return None
    return require_clean_nonblank(runtime, "runtime")


def _validate_mount_path(mount_path: str) -> str:
    value = require_clean_nonblank(mount_path, "mount_path")
    if not os.path.isabs(value):
        raise ValueError("DockerRunner mount_path must be an absolute host path.")
    if "," in value:
        # docker's ``--mount`` uses commas to separate key=value pairs, so a
        # comma in the path would silently corrupt the bind specification.
        raise ValueError("DockerRunner mount_path must not contain commas.")
    value = os.path.normpath(value)
    if not os.path.isdir(value):
        raise ValueError(f"DockerRunner mount_path must be an existing directory: {value!r}")
    return value


def docker_host_mount(mount_path: str | None, *, read_only: bool = False) -> tuple[HostFolder, ...]:
    """The host folder a container was made with, as a work area."""

    return () if mount_path is None else (HostFolder(Path(mount_path), writable=not read_only),)


def _validate_ca_mount(ca_mount: tuple[str, str]) -> tuple[str, str]:
    host_path, guest_path = ca_mount
    host_path = require_clean_nonblank(host_path, "ca_mount host path")
    guest_path = require_clean_nonblank(guest_path, "ca_mount guest path")
    if not os.path.isabs(host_path) or not os.path.isfile(host_path):
        raise ValueError("ca_mount host path must be an existing absolute file.")
    if not posixpath.isabs(guest_path):
        raise ValueError("ca_mount guest path must be an absolute guest path.")
    if "," in host_path or "," in guest_path:
        raise ValueError("ca_mount paths must not contain commas.")
    return host_path, guest_path


def validate_docker_seccomp_profile(path: str | None) -> str | None:
    """Return an owned absolute Docker seccomp-profile path."""

    if path is None:
        return None
    value = require_clean_nonblank(path, "seccomp_profile")
    if not os.path.isabs(value):
        raise ValueError("DockerRunner seccomp_profile must be an absolute host path.")
    value = os.path.realpath(value)
    if not os.path.isfile(value):
        raise ValueError("DockerRunner seccomp_profile must be an existing regular file.")
    if os.path.getsize(value) > 1024 * 1024:
        raise ValueError("DockerRunner seccomp_profile must not exceed 1 MiB.")
    return value


def _normalize_required_executables(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str | bytes):
        raise TypeError("required_executables must be a sequence of strings.")
    if len(values) > 64:
        raise ValueError("required_executables must contain at most 64 entries.")
    executables = tuple(
        sorted(
            {require_durable_clean_nonblank(value, "required_executables item") for value in values}
        )
    )
    if any(len(value.encode("utf-8")) > 4096 for value in executables):
        raise ValueError("required_executables entries must not exceed 4096 bytes.")
    return executables


def _seccomp_profile_fingerprint(path: str | None) -> str | None:
    if path is None:
        return None
    digest = sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _command_tree_is_verifiable(evidence: _DockerRuntimeEvidence | None) -> bool:
    """Return whether a command's user cannot interfere with the tree observer.

    The observer needs the Python supervisor, runs as UID 0 and trusts the
    image's files. A read-only root, no-new-privileges and no added
    capabilities keep a command, which never runs as UID 0 here, from
    replacing those files, gaining that UID through a set-UID program, or
    ptracing the observer. Everything the observer loads before it can check
    anything (its shell, the dynamic loader and its configuration, shared
    libraries, the interpreter and its standard library) comes from the
    system trees, so no tmpfs mount may cover them or sit anywhere inside
    them. The launcher runs only an interpreter in those trees.
    """

    if (
        evidence is None
        or "python3" not in evidence.required_executables
        or not evidence.restrictions.supports_strict_privilege_evidence
    ):
        return False
    writable = _guest_writable_paths(evidence.restrictions)
    return not any(
        _path_is_within(path, tree) or _path_is_within(tree, path)
        for tree in _COMMAND_TREE_OBSERVER_SYSTEM_TREES
        for path in writable
    )


def _guest_writable_paths(restrictions: DockerWorkloadRestrictions) -> tuple[str, ...]:
    """Return every path a hardened guest can write: its tmpfs mounts and system mounts."""

    return (*(mount.target for mount in restrictions.tmpfs), *_GUEST_WRITABLE_SYSTEM_PATHS)


def _path_is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _cwd_in_tmpfs(cwd: str, restrictions: DockerWorkloadRestrictions) -> bool:
    return any(
        cwd == mount.target or cwd.startswith(mount.target.rstrip("/") + "/")
        for mount in restrictions.tmpfs
    )


def _strict_tmpfs_options(
    restrictions: DockerWorkloadRestrictions,
) -> dict[str, frozenset[str]]:
    options: dict[str, frozenset[str]] = {}
    args = restrictions.run_args()
    for index, value in enumerate(args):
        if value != "--tmpfs":
            continue
        target, separator, raw_options = args[index + 1].partition(":")
        if not separator:
            raise AssertionError("Docker tmpfs projection omitted its options.")
        options[target] = frozenset(raw_options.split(","))
    return options


def _require_mapping(value: object, code: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise DockerRuntimeConfigurationError(code)
    return cast("Mapping[str, object]", value)


def _require_sequence(value: object, code: str) -> Sequence[object]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise DockerRuntimeConfigurationError(code)
    return value


def _verify_strict_container_inspection(
    inspection: Mapping[str, object],
    *,
    container_id: str,
    image_identity: DockerImageIdentity,
    restrictions: DockerWorkloadRestrictions,
    network_mode: str,
    runtime: str | None,
    seccomp_profile: str | None,
    immutable_input_mounts: tuple[DockerImmutableInputMount, ...] = (),
) -> tuple[str, str]:
    if inspection.get("Id") != container_id:
        raise DockerRuntimeConfigurationError("container_identity_drift")
    image_id = inspection.get("Image")
    if type(image_id) is not str or _DOCKER_IMAGE_ID_PATTERN.fullmatch(image_id) is None:
        raise DockerRuntimeConfigurationError("image_identity_missing")
    if image_identity.content_digest is not None and image_id != image_identity.content_digest:
        raise DockerRuntimeConfigurationError("image_content_digest_mismatch")

    config = _require_mapping(inspection.get("Config"), "container_config_missing")
    image_reference = config.get("Image")
    if type(image_reference) is not str or image_reference != image_identity.reference:
        raise DockerRuntimeConfigurationError("image_reference_mismatch")
    host = _verify_container_restrictions(
        inspection,
        container_id=container_id,
        restrictions=restrictions,
        network_mode=network_mode,
        runtime=runtime,
        seccomp_profile=seccomp_profile,
    )

    if _require_sequence(host.get("Binds"), "bind_configuration_malformed"):
        raise DockerRuntimeConfigurationError("host_bind_mount_present")
    expected_tmpfs = _strict_tmpfs_options(restrictions)
    expected_by_target = {mount.target_path: mount for mount in immutable_input_mounts}
    observed_host_mounts: set[tuple[str, str]] = set()
    for mount in _require_sequence(host.get("Mounts"), "mount_configuration_malformed"):
        mounted = _require_mapping(mount, "mount_configuration_entry_malformed")
        expected = expected_by_target.get(str(mounted.get("Target")))
        if (
            expected is None
            or mounted.get("Type") != "bind"
            or mounted.get("Source") != expected.source_path
            or mounted.get("ReadOnly") is not True
        ):
            raise DockerRuntimeConfigurationError("immutable_input_host_mount_drift")
        observed_host_mounts.add((expected.source_path, expected.target_path))
    expected_mounts = {(mount.source_path, mount.target_path) for mount in immutable_input_mounts}
    if observed_host_mounts != expected_mounts:
        raise DockerRuntimeConfigurationError("immutable_input_host_mount_missing")

    observed_immutable_mounts: set[tuple[str, str]] = set()
    for mount in _require_sequence(inspection.get("Mounts"), "mounts_malformed"):
        mounted = _require_mapping(mount, "mount_entry_malformed")
        destination = mounted.get("Destination")
        if mounted.get("Type") in {None, "tmpfs"}:
            if destination not in expected_tmpfs:
                raise DockerRuntimeConfigurationError("unexpected_mount_present")
            continue
        expected = expected_by_target.get(str(destination))
        if (
            expected is None
            or mounted.get("Type") != "bind"
            or mounted.get("Source") != expected.source_path
            or mounted.get("RW") is not False
        ):
            raise DockerRuntimeConfigurationError("immutable_input_mount_drift")
        observed_immutable_mounts.add((expected.source_path, expected.target_path))
    if observed_immutable_mounts != expected_mounts:
        raise DockerRuntimeConfigurationError("immutable_input_mount_missing")
    return image_id, image_reference


def _verify_container_restrictions(
    inspection: Mapping[str, object],
    *,
    container_id: str,
    restrictions: DockerWorkloadRestrictions,
    network_mode: str | None,
    runtime: str | None,
    seccomp_profile: str | None,
) -> Mapping[str, object]:
    """Check the live container against its declared privilege and resource controls.

    These controls do not depend on the network, image or host mounts, so the
    same check backs strict evidence and hardened containers on other networks.
    ``network_mode=None`` leaves the network to its owner (for example an egress
    adapter that verifies its own internal network).
    """

    if inspection.get("Id") != container_id:
        raise DockerRuntimeConfigurationError("container_identity_drift")
    config = _require_mapping(inspection.get("Config"), "container_config_missing")
    if config.get("User") != restrictions.user:
        raise DockerRuntimeConfigurationError("nonroot_user_drift")

    configured_env = _require_sequence(config.get("Env"), "home_environment_missing")
    for name, value in restrictions.home_environment.items():
        if [
            item for item in configured_env if isinstance(item, str) and item.startswith(name + "=")
        ] != [f"{name}={value}"]:
            raise DockerRuntimeConfigurationError("home_environment_drift")

    host = _require_mapping(inspection.get("HostConfig"), "host_config_missing")
    if network_mode is not None and host.get("NetworkMode") != network_mode:
        raise DockerRuntimeConfigurationError("network_mode_drift")
    if host.get("Privileged") is not False:
        raise DockerRuntimeConfigurationError("privileged_mode_enabled")
    if host.get("ReadonlyRootfs") is not restrictions.read_only_root:
        raise DockerRuntimeConfigurationError("read_only_root_drift")
    if runtime is not None and host.get("Runtime") != runtime:
        raise DockerRuntimeConfigurationError("runtime_drift")
    if host.get("PidsLimit") != restrictions.pids_limit:
        raise DockerRuntimeConfigurationError("pids_limit_drift")
    if host.get("Memory") != restrictions.memory_bytes:
        raise DockerRuntimeConfigurationError("memory_limit_drift")
    if host.get("MemorySwap") != restrictions.memory_swap_bytes:
        raise DockerRuntimeConfigurationError("memory_swap_limit_drift")
    if host.get("CpuPeriod") != restrictions.cpu_period_us:
        raise DockerRuntimeConfigurationError("cpu_period_drift")
    if host.get("CpuQuota") != restrictions.cpu_quota_us:
        raise DockerRuntimeConfigurationError("cpu_quota_drift")
    if host.get("ShmSize") != restrictions.shm_size_bytes:
        raise DockerRuntimeConfigurationError("shm_size_drift")

    security_options = {
        value
        for value in _require_sequence(host.get("SecurityOpt"), "security_options_malformed")
        if type(value) is str
    }
    if restrictions.no_new_privileges and not security_options.intersection(
        {"no-new-privileges", "no-new-privileges=true"}
    ):
        raise DockerRuntimeConfigurationError("no_new_privileges_drift")
    if seccomp_profile is not None:
        observed_profiles = [
            value.removeprefix("seccomp=")
            for value in security_options
            if value.startswith("seccomp=")
        ]
        try:
            with open(seccomp_profile, encoding="utf-8") as handle:
                expected_profile = json.load(handle)
            matches = (
                len(observed_profiles) == 1 and json.loads(observed_profiles[0]) == expected_profile
            )
        except (OSError, ValueError):
            matches = False
        if not matches:
            raise DockerRuntimeConfigurationError("seccomp_profile_drift")

    cap_drop = {
        str(value).upper()
        for value in _require_sequence(host.get("CapDrop"), "capability_drop_malformed")
    }
    if cap_drop != {"ALL"}:
        raise DockerRuntimeConfigurationError("capability_drop_drift")
    cap_add = tuple(
        sorted(
            str(value).upper()
            for value in _require_sequence(host.get("CapAdd"), "capability_add_malformed")
        )
    )
    if cap_add != restrictions.capability_add:
        raise DockerRuntimeConfigurationError("capability_add_drift")

    expected_tmpfs = _strict_tmpfs_options(restrictions)
    raw_tmpfs = _require_mapping(host.get("Tmpfs"), "tmpfs_configuration_missing")
    if set(raw_tmpfs) != set(expected_tmpfs):
        raise DockerRuntimeConfigurationError("tmpfs_target_drift")
    for target, expected_options in expected_tmpfs.items():
        raw_options = raw_tmpfs.get(target)
        if type(raw_options) is not str:
            raise DockerRuntimeConfigurationError("tmpfs_options_malformed")
        observed_options = frozenset(raw_options.split(","))
        # Containers created before Cayu passed "exec" got Docker's default
        # noexec tmpfs. That is stricter than declared, so they still verify.
        if observed_options not in {expected_options, expected_options - {"exec"}}:
            raise DockerRuntimeConfigurationError("tmpfs_options_drift")

    if _require_sequence(host.get("Devices"), "device_configuration_malformed"):
        raise DockerRuntimeConfigurationError("host_device_present")
    if _require_sequence(host.get("DeviceRequests"), "device_request_malformed"):
        raise DockerRuntimeConfigurationError("host_device_request_present")
    return host


def _normalize_immutable_input_mounts(
    mounts: Sequence[DockerImmutableInputMount],
    *,
    restrictions: DockerWorkloadRestrictions | None,
) -> tuple[DockerImmutableInputMount, ...]:
    if isinstance(mounts, str | bytes):
        raise TypeError("immutable_input_mounts must be a sequence of manager-issued mounts.")
    values = tuple(mounts)
    if len(values) > 32:
        raise ValueError("Docker supports at most 32 immutable input mounts.")
    if any(type(value) is not DockerImmutableInputMount for value in values):
        raise TypeError("Docker immutable input mounts must be manager-issued authorities.")
    targets = [value.target_path for value in values]
    if len(targets) != len(set(targets)):
        raise ValueError("Docker immutable input mount targets must be unique.")
    if tuple(sorted(targets)) != tuple(targets):
        raise ValueError("Docker immutable input mounts must be sorted by target path.")
    if any(
        right.startswith(left.rstrip("/") + "/")
        for index, left in enumerate(targets)
        for right in targets[index + 1 :]
    ):
        raise ValueError("Docker immutable input mount targets must not overlap.")
    tmpfs_targets = (
        () if restrictions is None else tuple(mount.target for mount in restrictions.tmpfs)
    )
    for value in values:
        source = _validate_mount_path(value.source_path)
        if source != value.source_path:
            raise ValueError("Docker immutable input source must be a normalized managed path.")
        if any(
            value.target_path == target
            or target.startswith(value.target_path.rstrip("/") + "/")
            or value.target_path.startswith(target.rstrip("/") + "/")
            for target in tmpfs_targets
        ):
            raise ValueError("Immutable input target cannot overlap a configured tmpfs mount.")
    return values


async def _inspect_strict_container(
    docker_path: str,
    container_id: str,
    *,
    docker_cli_env_allowlist: Sequence[str],
) -> Mapping[str, object]:
    result = await _run_docker(
        docker_path,
        ["inspect", "--format", "{{json .}}", container_id],
        docker_cli_env_allowlist=docker_cli_env_allowlist,
        timeout_s=30,
    )
    if result.exit_code != 0 or result.timed_out:
        raise DockerRuntimeConfigurationError("container_inspection_unavailable")
    try:
        decoded = json.loads(result.stdout)
    except (TypeError, ValueError):
        raise DockerRuntimeConfigurationError("container_inspection_malformed") from None
    return _require_mapping(decoded, "container_inspection_malformed")


async def _lookup_docker_container_ids(
    docker_path: str,
    *,
    filter_value: str,
) -> tuple[str, ...]:
    result = await _run_docker(
        docker_path,
        [
            "container",
            "ls",
            "--all",
            "--no-trunc",
            "--filter",
            filter_value,
            "--format",
            "{{.ID}}",
        ],
        timeout_s=30,
    )
    if result.exit_code != 0 or result.timed_out:
        raise DockerRuntimeConfigurationError("container_lookup_unavailable")
    identifiers = tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
    if len(identifiers) > 1 or any(
        _DOCKER_CONTAINER_ID_PATTERN.fullmatch(value) is None for value in identifiers
    ):
        raise DockerRuntimeConfigurationError("container_lookup_ambiguous")
    return identifiers


async def _probe_strict_container(
    docker_path: str,
    container_id: str,
    *,
    restrictions: DockerWorkloadRestrictions,
    required_executables: tuple[str, ...],
    docker_cli_env_allowlist: Sequence[str],
    supervise_guest: bool = True,
    executable_probes: tuple[ToolExecutableRequirement, ...] = (),
) -> tuple[tuple[str, bool], ...]:
    identity = await _run_docker_admission_probe(
        docker_path,
        container_id,
        script='printf \'%s:%s\' "$(id -u)" "$(id -g)"',
        docker_cli_env_allowlist=docker_cli_env_allowlist,
        supervise_guest=supervise_guest,
    )
    if identity.exit_code != 0 or identity.timed_out or identity.stdout != restrictions.user:
        raise DockerRuntimeConfigurationError("nonroot_runtime_identity_drift")
    home_probe = await _run_docker_admission_probe(
        docker_path,
        container_id,
        script=(
            'for path do test -d "$path" && test ! -L "$path" && test -w "$path" && '
            '(cd -P "$path" && test "$PWD" = "$path") || exit 1; done'
        ),
        argv=("cayu-home-probe", *restrictions.home_environment.values()),
        docker_cli_env_allowlist=docker_cli_env_allowlist,
        supervise_guest=supervise_guest,
    )
    if home_probe.exit_code != 0 or home_probe.timed_out:
        raise DockerRuntimeConfigurationError("writable_home_unavailable")
    return await _probe_container_executables(
        docker_path,
        container_id,
        required_executables=required_executables,
        executable_probes=executable_probes,
        docker_cli_env_allowlist=docker_cli_env_allowlist,
        supervise_guest=supervise_guest,
    )


async def _probe_container_executables(
    docker_path: str,
    container_id: str,
    *,
    required_executables: tuple[str, ...],
    executable_probes: tuple[ToolExecutableRequirement, ...],
    docker_cli_env_allowlist: Sequence[str],
    supervise_guest: bool = True,
    cwd: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> tuple[tuple[str, bool], ...]:
    """Observe a typed executable plan through the shared guest probe owner."""

    availability: list[tuple[str, bool]] = []
    probes = {probe.executable: probe for probe in executable_probes}
    for executable in required_executables:
        probe = probes.get(executable)
        result = await _run_docker_admission_probe(
            docker_path,
            container_id,
            script=(
                EXECUTABLE_AVAILABILITY_SCRIPT
                if probe is None or probe.probe_arguments is None
                else "exec " + shlex.join((probe.executable, *probe.probe_arguments))
            ),
            argv=("cayu-admission", executable)
            if probe is None or probe.probe_arguments is None
            else (),
            docker_cli_env_allowlist=docker_cli_env_allowlist,
            supervise_guest=supervise_guest,
            cwd=cwd,
            environment=environment,
        )
        availability.append(
            (
                executable,
                result.exit_code in ((0,) if probe is None else probe.accepted_exit_codes)
                and not result.timed_out
                and not result.cancelled,
            )
        )
    return tuple(availability)


async def _probe_immutable_input_mounts(
    docker_path: str,
    container_id: str,
    mounts: tuple[DockerImmutableInputMount, ...],
    *,
    docker_cli_env_allowlist: Sequence[str],
    supervise_guest: bool = True,
) -> None:
    """Prove the daemon rejects a root write instead of trusting mount syntax."""

    for mount in mounts:
        probe_name = f".cayu-read-only-probe-{uuid4().hex}"
        result = await _run_docker_admission_probe(
            docker_path,
            container_id,
            user="root",
            script=(
                'probe="$1/$2"; if (: >"$probe") 2>/dev/null; then rm -f -- "$probe"; exit 73; fi'
            ),
            argv=("cayu-immutable-input-probe", mount.target_path, probe_name),
            docker_cli_env_allowlist=docker_cli_env_allowlist,
            supervise_guest=supervise_guest,
        )
        if result.timed_out or result.exit_code != 0:
            raise DockerRuntimeConfigurationError(
                "immutable_input_write_not_refused"
                if result.exit_code == 73
                else "immutable_input_read_only_probe_failed"
            )


def _build_docker_exec_argv(
    docker_path: str,
    name: str,
    command: ExecCommand,
    *,
    cwd: str,
    env_file: str | None,
    has_stdin: bool,
    pid_file: str,
    python_supervisor: bool = False,
    python_executable: str = "python3",
) -> list[str]:
    argv: list[str] = [docker_path, "exec"]
    if has_stdin:
        argv.append("-i")
    argv += ["-w", cwd]
    if env_file is not None:
        # --env-file passes container env values from a private file, keeping them out of
        # host-visible argv AND out of the docker CLI's own process environment (which a
        # model-controlled env could otherwise use to hijack the CLI, e.g. DOCKER_HOST).
        argv += ["--env-file", env_file]
    argv.append(name)
    if python_supervisor:
        # The Python owner is a child subreaper: every orphaned descendant
        # becomes its child, so cleanup can confirm that none remain.
        if command.kind == "process":
            if command.argv is None:
                raise ValueError("Process commands require argv.")
            supervised = ["tree", *command.argv]
        else:
            if command.shell is None:
                raise ValueError("Shell commands require a script.")
            # A shell command still returns when its script returns; only work
            # running when cleanup starts belongs to the tree it must settle.
            supervised = ["direct", "sh", "-c", command.shell]
        # Isolated mode keeps command-supplied PYTHON* variables and site
        # packages out of the supervisor that confirms cleanup.
        argv += [
            python_executable,
            "-I",
            "-S",
            "-c",
            _PYTHON_PROCESS_SUPERVISOR,
            pid_file,
            *supervised,
        ]
        _validate_docker_exec_argv(argv)
        return argv
    if command.kind == "process":
        if command.argv is None:
            raise ValueError("Process commands require argv.")
        command_script = shlex.join(command.argv)
    else:
        if command.shell is None:
            raise ValueError("Shell commands require a script.")
        command_script = command.shell
    argv += ["sh", "-c", _supervised_command_script(command_script, pid_file)]
    _validate_docker_exec_argv(argv)
    return argv


# Ceilings for one argument and for the whole argv; the check below says why.
_DOCKER_EXEC_MAX_ARGUMENT_BYTES = 64 * 1024
_DOCKER_EXEC_MAX_ARGV_BYTES = 128 * 1024


def _validate_docker_exec_argv(argv: list[str]) -> None:
    # Conservative portable admission ceiling below Linux MAX_ARG_STRLEN.
    # Include terminators and pointer overhead in the aggregate budget. Host
    # environment/platform limits can still reject exec; the spawn boundary
    # separately identifies proven E2BIG refusals.
    sizes = [len(os.fsencode(arg)) + 1 for arg in argv]
    if (
        any(size > _DOCKER_EXEC_MAX_ARGUMENT_BYTES for size in sizes)
        or sum(sizes) + 8 * (len(argv) + 1) > _DOCKER_EXEC_MAX_ARGV_BYTES
    ):
        raise ValueError("Docker command transport exceeds the local admission limit.")


_PYTHON_PROCESS_SUPERVISOR = """\
import ctypes
import os
import signal
import sys
import time

state_path = sys.argv[1]
stopped_path = state_path + ".stopped"
wait_mode = sys.argv[2] if len(sys.argv) > 2 else ""
command = sys.argv[3:]
if wait_mode not in ("tree", "direct") or not command:
    raise SystemExit(125)
# Exec the command with the environment this process received, not os.environ:
# CPython's C-locale coercion adds LC_CTYPE there, even in isolated mode.
try:
    with open("/proc/self/environ", "rb") as handle:
        command_env = dict(
            item.split(b"=", 1) for item in handle.read().split(b"\\0") if b"=" in item
        )
except OSError:
    raise SystemExit(125)
PR_SET_CHILD_SUBREAPER = 36
if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
    raise SystemExit(125)
os.makedirs(os.path.dirname(state_path), mode=0o700, exist_ok=True)
child = os.fork()
if child == 0:
    try:
        os.setsid()
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        os.execvpe(command[0], command, command_env)
    except BaseException:
        os._exit(127)

def unlink_state():
    try:
        os.unlink(state_path)
    except FileNotFoundError:
        pass

def direct_children():
    task_path = f"/proc/{os.getpid()}/task/{os.getpid()}/children"
    try:
        with open(task_path, encoding="ascii") as handle:
            values = handle.read().split()
    except OSError:
        return None
    if any(not value.isdigit() for value in values):
        return None
    return tuple(int(value) for value in values)

def reap_available():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return

def terminate_descendants(signum, _frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        os.killpg(child, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 1.0
    complete = False
    while True:
        reap_available()
        children = direct_children()
        if children is None:
            break
        if not children:
            complete = True
            break
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
    if complete:
        # Only this acknowledgement confirms a stop. A normal exit removes the
        # state file too, but in direct mode it can leave descendants running.
        try:
            os.close(os.open(stopped_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        except OSError:
            complete = False
        else:
            unlink_state()
    os._exit(128 + signum if complete else 125)

signal.signal(signal.SIGTERM, terminate_descendants)
signal.signal(signal.SIGINT, terminate_descendants)
signal.signal(signal.SIGHUP, terminate_descendants)
try:
    # A short symlink's text needs no data block, so this works on a full disk.
    os.symlink(f"{os.getpid()} 2", state_path)
except BaseException:
    try:
        os.killpg(child, 9)
    except ProcessLookupError:
        pass
    os.waitpid(child, 0)
    raise
try:
    direct_status = None
    while True:
        try:
            pid, status = os.waitpid(-1, 0)
            if pid == child:
                direct_status = status
                if wait_mode == "direct":
                    break
        except ChildProcessError:
            break
        except InterruptedError:
            continue
finally:
    unlink_state()
if direct_status is None:
    raise SystemExit(125)
if os.WIFEXITED(direct_status):
    raise SystemExit(os.WEXITSTATUS(direct_status))
if os.WIFSIGNALED(direct_status):
    raise SystemExit(128 + os.WTERMSIG(direct_status))
raise SystemExit(125)
"""

# Runs as a user other than the command's, which therefore cannot ptrace it,
# and reads only /proc: no guest-writable file. ``docker exec`` starts the
# supervisor from outside the container's PID namespace, so its parent PID is
# 0 there, and no guest process can create another such process. When the
# supervisor exits, every descendant still alive reparents to PID 1 (Docker's
# init), and no guest process can start before the supervisor did.
#
# Arguments: the number of guest-writable paths, those paths, the mode and its
# arguments, and the deadline in seconds.
_COMMAND_TREE_OBSERVER = """\
import errno
import os
import sys
import time

PROC = "/proc"
count = int(sys.argv[1])
writable = sys.argv[2 : 2 + count]
args = sys.argv[2 + count :]

def within(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")

def guest_writable(path):
    path = os.path.realpath(path)
    return any(within(path, root) or within(root, path) for root in writable)

# The host and the launcher already confined the interpreter and its standard
# library to the system trees; this also refuses one that resolves into, or
# contains, writable storage.
if any(guest_writable(path) for path in (sys.executable, *sys.path)):
    raise SystemExit(1)

def last_pid():
    with open(PROC + "/sys/kernel/ns_last_pid", "rb") as handle:
        return int(handle.read())

def processes():
    own = os.getpid()
    for name in os.listdir(PROC):
        if not name.isdigit() or int(name) == own:
            continue
        try:
            with open(PROC + "/" + name + "/stat", "rb") as handle:
                stat = handle.read()
            with open(PROC + "/" + name + "/cmdline", "rb") as handle:
                cmdline = handle.read()
            # After the parenthesized name: state, ppid, ... starttime (field 22).
            fields = stat[stat.rindex(b")") + 2 :].split()
            # A main thread that exits alone stays a zombie while the
            # process's other threads keep running, so only a zombie with no
            # other thread is gone.
            if fields[0] in (b"Z", b"X") and len(os.listdir(PROC + "/" + name + "/task")) <= 1:
                continue
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.ESRCH):
                continue
            raise
        yield int(name), int(fields[1]), int(fields[19]), cmdline.split(b"\\0")

deadline = time.monotonic() + float(args[-1])
if args[0] == "find":
    state_path = os.fsencode(args[1])
    while True:
        found = [
            (pid, started)
            for pid, parent, started, argv in processes()
            if parent == 0 and pid != 1 and argv[1:4] == [b"-I", b"-S", b"-c"]
            and len(argv) > 5 and argv[5] == state_path
        ]
        if len(found) == 1:
            print(*found[0])
            raise SystemExit(0)
        # A cancellation can arrive before the supervisor has started.
        if found or time.monotonic() >= deadline:
            raise SystemExit(1)
        time.sleep(0.05)
if args[0] != "verify":
    raise SystemExit(125)
supervisor, supervisor_started = int(args[1]), int(args[2])
while True:
    # The scan is not atomic: a process can fork and exit while it runs. The
    # namespace's last allocated PID stays the same only if no process or
    # thread started during the scan, so only then is the scan complete.
    before = last_pid()
    observed = list(processes())
    settled = last_pid() == before
    # An exit during the scan does not move the last PID. A process whose
    # parent exited before the parent's entry was read still names that
    # parent, and is reparented to PID 1 only after it was read, so a scan
    # that is missing a parent proves nothing either.
    present = {pid for pid, _, _, _ in observed}
    settled = settled and all(parent == 0 or parent in present for _, parent, _, _ in observed)
    remaining = [
        pid
        for pid, parent, started, _ in observed
        if (pid, started) == (supervisor, supervisor_started)
        or (parent == 1 and started >= supervisor_started)
    ]
    # Seeing PID 1 shows that /proc lists the command user's processes.
    if settled and not remaining and any(pid == 1 for pid, _, _, _ in observed):
        raise SystemExit(0)
    if time.monotonic() >= deadline:
        raise SystemExit(1)
    time.sleep(0.05)
"""
# Starts the observer with the image's system interpreter, using only shell
# builtins. ``python3`` on the container's PATH must physically be in
# /usr/bin or /usr/local/bin and resolve to a regular file there (``-ef``
# follows every symlink), so the interpreter, the standard library it finds
# from its location, and the libraries it loads are all in the system trees
# the host checked. Anything else is refused. Arguments as for the observer,
# whose source is ``$0``.
_COMMAND_TREE_OBSERVER_LAUNCHER = """\
p=$(command -v python3) || exit 1
case $p in /*) ;; *) exit 1 ;; esac
cd -P "${p%/*}/" 2>/dev/null || exit 1
dir=$(pwd -P)
case $dir in /usr/bin|/usr/local/bin) ;; *) exit 1 ;; esac
python=
for candidate in "$dir"/python3*; do
  if [ ! -L "$candidate" ] && [ -f "$candidate" ] && [ "$candidate" -ef "$dir/${p##*/}" ]; then
    python=$candidate
    break
  fi
done
[ -n "$python" ] || exit 1
i=0
for root do
  if [ "$i" -ge 1 ] && [ "$i" -le "$1" ]; then
    case $dir/ in "$root"/*) exit 1 ;; esac
  fi
  i=$((i + 1))
done
unset LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT GCONV_PATH LOCPATH
exec "$python" -I -S -c "$0" "$@"
"""
# Stops the supervisor a signed receipt names, if it still waits to be verified.
# It has usually exited, and its PID may name another process by now, so the
# start time must match too. This is no evidence; the observer decides.
_STOP_SIGNED_SUPERVISOR_SCRIPT = """\
import os
import signal
import sys
import time

pid, started = int(sys.argv[1]), sys.argv[2].encode()

def running():
    try:
        with open("/proc/%d/stat" % pid, "rb") as handle:
            stat = handle.read()
    except OSError:
        return False
    fields = stat[stat.rindex(b")") + 2 :].split()
    return fields[0] not in (b"Z", b"X") and fields[19] == started

if running():
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 2
    while running() and time.monotonic() < deadline:
        time.sleep(0.05)
"""
# Writable in every hardened container besides its tmpfs mounts.
_GUEST_WRITABLE_SYSTEM_PATHS = ("/dev", "/proc", "/sys")
# Where the observer's shell, loader, loader configuration, libraries,
# interpreter and standard library come from. A guest-writable mount over or
# anywhere inside one of these makes the stop unverifiable.
_COMMAND_TREE_OBSERVER_SYSTEM_TREES = (
    "/bin",
    "/etc",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/opt",
    "/sbin",
    "/usr",
)
# Without capabilities the observer cannot signal the command's processes, but
# it can read their /proc entries. Hardened guests never run as UID 0.
_COMMAND_TREE_OBSERVER_USER = "0:0"
_COMMAND_TREE_START_SECONDS = 1.0
_COMMAND_TREE_SETTLE_SECONDS = 2.0
# How much longer than the guest's own deadline the host waits for a receipt
# command. The longer one covers a guest that must still stop its tree and exit;
# the shorter one a guest that publishes its receipt and then waits to be verified.
_RECEIPT_TIMEOUT_GRACE_SECONDS = 5
_RECEIPT_VERIFICATION_GRACE_SECONDS = 2
# Bounds the one container lookup made after a failed command, before cleanup.
_CONTAINER_LOSS_PROBE_TIMEOUT_SECONDS = 5
_DOCKER_CONTAINER_MISSING_MARKERS = ("no such container", "no such object")
# Older and newer Docker CLI wordings for an unreachable daemon.
_DOCKER_DAEMON_UNAVAILABLE_MARKERS = (
    "cannot connect to the docker daemon",
    "is the docker daemon running",
    "failed to connect to the docker api",
    "error during connect",
)


def _classify_container_probe(result: ExecResult) -> str | None:
    """Map one ``docker container inspect`` outcome to a fixed loss code."""

    if result.timed_out:
        return "docker_daemon_unavailable"
    if result.exit_code == 0:
        status = result.stdout.strip()
        return None if status == "running" else "container_not_running"
    stderr = result.stderr.lower()
    if any(marker in stderr for marker in _DOCKER_DAEMON_UNAVAILABLE_MARKERS):
        return "docker_daemon_unavailable"
    if any(marker in stderr for marker in _DOCKER_CONTAINER_MISSING_MARKERS):
        return "container_missing"
    return None


async def _run_docker(
    docker_path: str,
    args: list[str],
    *,
    docker_cli_env_allowlist: Sequence[str] = (),
    timeout_s: int | None = None,
    output_redactor: SecretRedactor | None = None,
    admission_completion_token: str | None = None,
    redact_output: bool = True,
) -> ExecResult:
    host_env = docker_cli_env(docker_cli_env_allowlist)
    if not redact_output:
        # Only for Runtime-generated control output that the caller validates
        # strictly and never shows.
        return await run_subprocess(
            SubprocessCommand(argv=[docker_path, *args]),
            env=host_env,
            timeout_s=timeout_s,
        )
    allowlisted_redactor = SecretRedactor(
        tuple(value for name in docker_cli_env_allowlist if (value := host_env.get(name)))
    )
    if output_redactor is not None:
        allowlisted_redactor = allowlisted_redactor.merged_with(output_redactor)
    if admission_completion_token is not None:
        # Admission owns this bounded control response. Authenticate its exact
        # completion frame before redaction: ordinary environment values such
        # as "1" must not erase bytes from the generated nonce or exit status.
        result = await run_subprocess(
            SubprocessCommand(argv=[docker_path, *args]),
            env=host_env,
            timeout_s=timeout_s,
            output_limit_bytes=64 * 1024,
        )
        completed = _docker_admission_probe_completion(
            result, completion_token=admission_completion_token
        )
        diagnostic = completed if completed is not None else result
        stderr = allowlisted_redactor.redact_text(diagnostic.stderr)
        if completed is not None:
            # Reattach only Runtime-generated control data. Guest diagnostics
            # remain redacted, and existing owners still validate the frame.
            stderr += f"\n{admission_completion_token}:{completed.exit_code}\n"
        return result.model_copy(
            update={
                "stdout": allowlisted_redactor.redact_text(diagnostic.stdout),
                "stderr": stderr,
            }
        )
    return await run_subprocess(
        SubprocessCommand(argv=[docker_path, *args]),
        env=host_env,
        timeout_s=timeout_s,
        output_redactor=allowlisted_redactor,
    )


def _read_supervisor_state_script(pid_file: str) -> str:
    """Read the state a supervisor recorded, or exit.

    The state, ``<pid> <kind>``, is the text of a symlink that points nowhere.
    A command can fill the filesystem it is on, and a short symlink, unlike a
    file with content, needs no free space there.
    """

    return (
        f"state=$(readlink {shlex.quote(pid_file)} 2>/dev/null) || exit 1; "
        "pid=${state%% *}; process_group=${state#* }; "
        "case \"$pid\" in ''|*[!0-9]*) exit 1 ;; esac; "
    )


def _supervised_command_script(command_script: str, pid_file: str) -> str:
    quoted_state_dir = shlex.quote(posixpath.dirname(pid_file))
    setsid_body = _supervised_command_body(pid_file=pid_file, process_group=True)
    # Some minimal images lack ``setsid -w``, while Docker still gives the exec
    # shell its own process group. Detect that authority from procfs instead of
    # recording PID-only cleanup and stranding the shell's descendants.
    fallback_body = _supervised_command_body(pid_file=pid_file, process_group=None)
    # Quote the payload once; fixed supervisor bodies forward it as data.
    return (
        f"set -- {shlex.quote(command_script)}; "
        f"mkdir -p {quoted_state_dir}; "
        "if setsid -w true >/dev/null 2>&1; then "
        f'exec setsid -w sh -c {shlex.quote(setsid_body)} cayu "$1"; '
        "else "
        f'exec sh -c {shlex.quote(fallback_body)} cayu "$1"; '
        "fi"
    )


def _supervised_command_body(
    *,
    pid_file: str,
    process_group: bool | None,
) -> str:
    quoted_pid_file = shlex.quote(pid_file)
    if process_group is None:
        process_group_probe = (
            "process_group=0; "
            "if read observed_pid observed_comm observed_state observed_parent "
            "observed_group ignored 2>/dev/null < /proc/$$/stat "
            '&& test "$observed_pid" = "$$" && test "$observed_group" = "$$"; '
            "then process_group=1; fi; "
        )
        process_group_value = '"$process_group"'
    else:
        process_group_probe = ""
        process_group_value = f'"{1 if process_group else 0}"'
    return (
        process_group_probe + f'ln -s "$$ "{process_group_value} {quoted_pid_file} || exit 1; '
        'sh -c "$1"; '
        "status=$?; "
        f"rm -f {quoted_pid_file}; "
        'exit "$status"'
    )


def _kill_supervised_command_script(pid_file: str) -> str:
    """Stop one supervised command for the ``"command"`` cleanup policy.

    The Python supervisor (state ``2``) writes a ``.stopped`` acknowledgement
    only after its signal handler sees no remaining child, and then removes
    the state file. A state file removed without that acknowledgement is a
    normal exit, which proves nothing about detached descendants. Shell
    supervisors (``0`` and ``1``) signal a process group or PID and cannot see
    descendants that left it. The state file and acknowledgement are writable
    by the command itself, so ``"command_or_sandbox"`` never relies on this
    script; see ``_DockerCommandHandle.kill``.
    """

    quoted_pid_file = shlex.quote(pid_file)
    quoted_stopped_file = shlex.quote(pid_file + ".stopped")
    return (
        "attempts=0; "
        f'while ! test -h {quoted_pid_file} && test "$attempts" -lt 20; do '
        "attempts=$((attempts + 1)); sleep 0.1; "
        "done; " + _read_supervisor_state_script(pid_file) + 'if test "$process_group" = 2; then '
        'kill -TERM "$pid" 2>/dev/null || true; '
        "attempts=0; "
        f'while test -h {quoted_pid_file} && test "$attempts" -lt 20; do '
        "attempts=$((attempts + 1)); sleep 0.1; "
        "done; "
        f"if test -h {quoted_pid_file}; then "
        'kill -KILL "$pid" 2>/dev/null || true; '
        "exit 1; "
        "fi; "
        # A normal exit may have removed the state file while the handler
        # still settles; let the supervisor finish before reading the result.
        "attempts=0; "
        'while kill -0 "$pid" 2>/dev/null && test "$attempts" -lt 20; do '
        "attempts=$((attempts + 1)); sleep 0.1; "
        "done; "
        f"if test -f {quoted_stopped_file}; then rm -f {quoted_stopped_file}; exit 0; fi; "
        "exit 1; "
        "fi; "
        'if test "$process_group" = 1; then '
        'kill -TERM "-$pid" 2>/dev/null || kill -TERM -- "-$pid" 2>/dev/null || '
        'kill -TERM "$pid" 2>/dev/null || true; '
        "sleep 0.2; "
        'kill -KILL "-$pid" 2>/dev/null || kill -KILL -- "-$pid" 2>/dev/null || '
        'kill -KILL "$pid" 2>/dev/null || true; '
        "else "
        'kill -TERM "$pid" 2>/dev/null || true; '
        "sleep 0.2; "
        'kill -KILL "$pid" 2>/dev/null || true; '
        "fi; "
        f"rm -f {quoted_pid_file}; "
        "exit 0"
    )


class _DockerCommandHandle:
    def __init__(
        self,
        *,
        docker_path: str,
        name: str,
        pid_file: str,
        docker_cli_env_allowlist: Sequence[str],
        user: str | None = None,
    ) -> None:
        self.docker_path = docker_path
        self.name = name
        self.pid_file = pid_file
        self.docker_cli_env_allowlist = tuple(docker_cli_env_allowlist)
        self.user = user
        # Set per cleanup: the command_or_sandbox policy may reuse the runner
        # only after Cayu verifies that the command's whole tree exited.
        self.require_confirmed_tree = False
        # Recorded on the host at launch, only for a Python supervisor in a
        # container whose controls keep the command from taking another user:
        # the guest-writable paths the observer must not run from. Without it
        # the stop can only be confirmed from guest-writable files.
        self.tree_observer_writable_paths: tuple[str, ...] | None = None
        # PID and start time from a signed receipt, when another worker launched
        # the supervisor and this one cannot find it by its launch arguments.
        self.signed_supervisor: tuple[int, int] | None = None

    def _exec_argv(self, script: str) -> list[str]:
        argv = ["exec"]
        if self.user is not None:
            argv.extend(("-u", self.user))
        argv.extend((self.name, "sh", "-c", script))
        return argv

    async def has_started(self) -> bool:
        # This unpredictable per-command record is written by the guest
        # supervisor before execution. It proves start, not quiescence; even
        # an exited supervisor is sufficient for the explicit `none` opt-out.
        result = await _run_docker(
            self.docker_path,
            self._exec_argv(
                _read_supervisor_state_script(self.pid_file)
                + 'case "$process_group" in 0|1|2) ;; *) exit 1 ;; esac; '
                'test "$pid" -gt 1'
            ),
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        return result.exit_code == 0 and not result.timed_out

    async def kill(self) -> bool:
        if self.require_confirmed_tree:
            return await self._kill_verified_tree()
        for _ in range(RUNNER_COMMAND_KILL_ATTEMPTS):
            result = await _run_docker(
                self.docker_path,
                self._exec_argv(_kill_supervised_command_script(self.pid_file)),
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
            )
            if result.exit_code == 0 and not result.timed_out:
                return True
        # Absence cannot distinguish a completed command from an accepted exec
        # whose supervisor has not started yet. Only acknowledged cleanup may
        # authorize reuse; otherwise the caller must poison the runner.
        return False

    def _observer_argv(self, *args: str) -> list[str]:
        writable = self.tree_observer_writable_paths
        assert writable is not None
        return [
            "exec",
            "-u",
            _COMMAND_TREE_OBSERVER_USER,
            "-w",
            "/",
            # Keep loader settings from the container environment, which may
            # name guest-writable directories, out of the observer's shell.
            *("-e", "LD_PRELOAD=", "-e", "LD_LIBRARY_PATH=", "-e", "LD_AUDIT="),
            self.name,
            "/bin/sh",
            "-c",
            _COMMAND_TREE_OBSERVER_LAUNCHER,
            _COMMAND_TREE_OBSERVER,
            str(len(writable)),
            *writable,
            *args,
        ]

    async def _kill_verified_tree(self) -> bool:
        """Stop the tree and confirm it from /proc as another user, or fail.

        The command can rewrite its state file and acknowledgement, so neither
        is evidence here. The observer finds the supervisor from host-recorded
        launch arguments (a recovering host takes it from the signed receipt
        instead), the command's user signals that exact process, and
        the observer then requires the supervisor gone and no process that
        started with or after it left under PID 1. Any failure returns
        ``False``, so ``command_or_sandbox`` removes the container.
        """

        if self.tree_observer_writable_paths is None:
            return False
        if self.signed_supervisor is not None:
            supervisor, started = (str(value) for value in self.signed_supervisor)
            stop_argv = [
                "exec",
                self.name,
                "python3",
                "-I",
                "-S",
                "-c",
                _STOP_SIGNED_SUPERVISOR_SCRIPT,
                supervisor,
                started,
            ]
        else:
            # Read the identity before redaction: an allowlisted value such as an
            # AWS profile named "4321" must not erase digits from it.
            found = await _run_docker(
                self.docker_path,
                self._observer_argv("find", self.pid_file, str(_COMMAND_TREE_START_SECONDS)),
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
                redact_output=False,
            )
            identity = found.stdout.split()
            if (
                found.exit_code != 0
                or found.timed_out
                or len(identity) != 2
                or not all(value.isdigit() for value in identity)
                or int(identity[0]) <= 1
            ):
                return False
            supervisor, started = identity
            stop_argv = self._exec_argv(
                f"kill -TERM {supervisor} 2>/dev/null || true; "
                "attempts=0; "
                f'while kill -0 {supervisor} 2>/dev/null && test "$attempts" -lt 20; do '
                "attempts=$((attempts + 1)); sleep 0.1; "
                "done; "
                f"rm -f {shlex.quote(self.pid_file)} {shlex.quote(self.pid_file + '.stopped')}"
            )
        stopped = await _run_docker(
            self.docker_path,
            stop_argv,
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        if stopped.exit_code != 0 or stopped.timed_out:
            return False
        verified = await _run_docker(
            self.docker_path,
            self._observer_argv("verify", supervisor, started, str(_COMMAND_TREE_SETTLE_SECONDS)),
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        return verified.exit_code == 0 and not verified.timed_out


def _docker_admission_probe_completion(
    result: ExecResult,
    *,
    completion_token: str,
) -> ExecResult | None:
    """Recover the guest exit status only from an exact completed wrapper."""

    if result.timed_out or result.cancelled or result.exit_code != 0 or result.stderr_truncated:
        return None
    marker = re.search(
        rf"\n{re.escape(completion_token)}:([0-9]{{1,3}})\n\Z",
        result.stderr,
    )
    if marker is None or result.stderr.count(completion_token) != 1:
        return None
    guest_exit_code = int(marker.group(1))
    if guest_exit_code > 255:
        return None
    marker_bytes = len(marker.group(0).encode("utf-8"))
    return result.model_copy(
        update={
            "stderr": result.stderr[: marker.start()],
            "stderr_bytes": (
                None if result.stderr_bytes is None else max(0, result.stderr_bytes - marker_bytes)
            ),
            "exit_code": guest_exit_code,
        }
    )


def _docker_probe_command_settled(
    task: asyncio.Task[ExecResult],
    *,
    completion_token: str,
) -> bool:
    """Return positive guest settlement, never host-transport absence."""

    if not task.done() or task.cancelled():
        return False
    try:
        result = task.result()
    except BaseException:
        return False
    return (
        _docker_admission_probe_completion(
            result,
            completion_token=completion_token,
        )
        is not None
    )


@dataclass(repr=False)
class _DockerProbeSettlementState:
    dispatched: bool = False
    guest_quiescent: bool = False
    env_file: str | None = None
    env_file_identity: tuple[int, int] | None = None

    def retain_env_file(self, path: str) -> None:
        info = os.stat(path, follow_symlinks=False)
        self.env_file = path
        self.env_file_identity = (info.st_dev, info.st_ino)

    def remove_env_file(self) -> None:
        if self.env_file is not None:
            with contextlib.suppress(FileNotFoundError):
                info = os.stat(self.env_file, follow_symlinks=False)
                if (info.st_dev, info.st_ino) != self.env_file_identity:
                    raise DockerContainerOwnershipError(
                        "Docker probe private file identity changed."
                    )
                os.unlink(self.env_file)
            self.env_file = None
            self.env_file_identity = None


def _defer_docker_probe_settlement(
    *,
    container_id: str,
    command_task: asyncio.Task[ExecResult],
    handle: _DockerCommandHandle,
    acquisition: CreationLease,
    completion_token: str,
    state: _DockerProbeSettlementState,
) -> asyncio.Task[None]:
    """Retain one exact container fence until a dispatched probe is quiescent."""

    from cayu.environments.factory import register_environment_factory_cleanup_retry

    async def settle_guest() -> None:
        if state.guest_quiescent:
            return
        if command_task.done() and not state.dispatched:
            state.guest_quiescent = True
            return
        if _docker_probe_command_settled(
            command_task,
            completion_token=completion_token,
        ):
            state.guest_quiescent = True
            return
        cleanup = await cleanup_runner_command_with_diagnostic(
            handle,
            handle=handle,
            adapter="docker",
            timeout_s=DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
            policy="command",
        )
        if cleanup.artifact.get("status") != "completed":
            # The command can finish normally while the kill acknowledgement
            # races its already-removed pid file. That positive command result
            # is also sufficient proof that no guest probe remains.
            if _docker_probe_command_settled(
                command_task,
                completion_token=completion_token,
            ):
                state.guest_quiescent = True
                return
            raise DockerContainerOwnershipError(
                "Docker admission probe cleanup did not confirm guest quiescence."
            )
        # Checkpoint positive guest settlement before touching the host CLI
        # waiter. If this settlement task is itself cancelled while consuming
        # that waiter, an exact retry must not discard the acknowledged fact
        # and attempt to rediscover it from an already-removed pid file.
        state.guest_quiescent = True
        # Guest termination is positively acknowledged. Stop retaining the
        # now-irrelevant host CLI waiter and consume its terminal outcome.
        if not command_task.done():
            command_task.cancel()
        with contextlib.suppress(BaseException):
            await command_task

    async def settle() -> None:
        await settle_guest()
        if not command_task.done():
            raise DockerContainerOwnershipError("Docker admission probe CLI is not yet terminal.")
        # Guest completion does not settle the private host credential file.
        state.remove_env_file()

    task = asyncio.create_task(
        settle(),
        name=f"cayu-docker-admission-probe-settlement-{container_id[:12]}",
    )
    register_acquisition_restoration_retry(task, settle)
    acquisition.retain_until(task)

    def retry() -> asyncio.Task[None]:
        current_task = acquisition.settlement_task or task
        if current_task is not task and not current_task.done():
            return current_task
        if current_task is not task and not current_task.cancelled():
            try:
                current_task.result()
            except BaseException:
                pass
            else:
                return current_task
        replacement = retry_acquisition_settlement(
            current_task,
            settle,
            name=f"cayu-docker-admission-probe-restoration-{container_id[:12]}",
        )
        register_acquisition_restoration_retry(replacement, settle)
        return replacement

    register_environment_factory_cleanup_retry(task, retry)
    return task


def _attach_docker_probe_settlement(
    error: BaseException,
    task: asyncio.Task[None],
) -> None:
    from cayu.environments.factory import attach_environment_factory_cleanup_settlement_task

    attach_environment_factory_cleanup_settlement_task(error, task)


async def _run_docker_admission_probe(
    docker_path: str,
    container_id: str,
    *,
    script: str,
    argv: tuple[str, ...] = (),
    user: str | None = None,
    docker_cli_env_allowlist: Sequence[str],
    supervise_guest: bool,
    cwd: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> ExecResult:
    """Run a probe with guest supervision and exact retained settlement."""

    docker_args = ["exec"]
    if cwd is not None:
        docker_args.extend(("-w", _validate_guest_cwd(cwd)))
    command_environment = copy_runner_env(dict(environment or {}), inherit_env=False)
    environment = None
    validate_runner_env_file_environment(command_environment)
    probe_redactor = _docker_lifecycle_redactor(command_environment, ())
    state = _DockerProbeSettlementState()

    async def dispatch(args: list[str]) -> ExecResult:
        nonlocal command_environment
        # The command task, not its cancellable caller, owns this file until
        # the host CLI is terminal. Deferred guest settlement retains that task.
        with runner_env_file(command_environment, retain_path=state.retain_env_file) as env_file:
            command_environment = {}
            if env_file is not None:
                args = [args[0], "--env-file", env_file, *args[1:]]
            state.dispatched = True
            result = await _run_docker(
                docker_path,
                args,
                docker_cli_env_allowlist=docker_cli_env_allowlist,
                timeout_s=30,
                output_redactor=probe_redactor,
                admission_completion_token=completion_token,
            )
            if (
                supervise_guest
                and _docker_admission_probe_completion(result, completion_token=completion_token)
                is not None
            ):
                state.guest_quiescent = True
            return result

    if user is not None:
        docker_args.extend(("-u", user))
    docker_args.extend((container_id, "sh", "-c"))
    completion_token = f"cayu-admission-probe-complete-{uuid4().hex}"
    probe_command = " ".join(shlex.quote(value) for value in ("sh", "-c", script, *argv))
    # The outer supervisor always exits successfully after recording the inner
    # status. A nonzero Docker CLI result therefore cannot be mistaken for a
    # guest exit status, and a missing exact receipt remains ambiguous.
    command_script = (
        f"{probe_command}; status=$?; "
        f"printf '\\n%s:%s\\n' {shlex.quote(completion_token)} \"$status\" >&2; "
        "exit 0"
    )
    if not supervise_guest:
        # Creation owns whole-container rollback rather than command cleanup.
        # That owner still needs positive guest completion: a nonzero CLI exit
        # is not an authenticated probe status and must trigger its rollback.
        result = await dispatch([*docker_args, command_script, *argv])
        completed_result = _docker_admission_probe_completion(
            result, completion_token=completion_token
        )
        if completed_result is None:
            raise _admission_probe_failure(result)
        return completed_result

    acquisition = acquire_creation_lease("docker", container_id)
    pid_file = f"/tmp/.cayu-admission-probe-{uuid4().hex}.pid"
    handle = _DockerCommandHandle(
        docker_path=docker_path,
        name=container_id,
        pid_file=pid_file,
        docker_cli_env_allowlist=docker_cli_env_allowlist,
        user=user,
    )
    try:
        command_task = asyncio.create_task(
            dispatch(
                [
                    *docker_args,
                    _supervised_command_script(command_script, pid_file),
                    *argv,
                ],
            ),
            name=f"cayu-docker-admission-probe-{container_id[:12]}",
        )
    except BaseException:
        acquisition.release()
        raise
    try:
        result = await asyncio.shield(command_task)
    except asyncio.CancelledError as cancellation:
        settlement = _defer_docker_probe_settlement(
            container_id=container_id,
            command_task=command_task,
            handle=handle,
            acquisition=acquisition,
            completion_token=completion_token,
            state=state,
        )
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            _attach_docker_probe_settlement(cancellation, settlement)
            raise
        error = RuntimeError("Docker admission probe was cancelled without caller cancellation.")
        _attach_docker_probe_settlement(error, settlement)
        raise error from cancellation
    except BaseException as error:
        if runner_failure_fields(error).get("execution_phase") == "launch":
            state.guest_quiescent = True
        if (
            not state.dispatched or runner_failure_fields(error).get("execution_phase") == "launch"
        ) and state.env_file is None:
            acquisition.release()
            raise
        settlement = _defer_docker_probe_settlement(
            container_id=container_id,
            command_task=command_task,
            handle=handle,
            acquisition=acquisition,
            completion_token=completion_token,
            state=state,
        )
        _attach_docker_probe_settlement(error, settlement)
        raise
    if result.timed_out:
        error = _admission_probe_failure(result)
        settlement = _defer_docker_probe_settlement(
            container_id=container_id,
            command_task=command_task,
            handle=handle,
            acquisition=acquisition,
            completion_token=completion_token,
            state=state,
        )
        _attach_docker_probe_settlement(error, settlement)
        raise error
    completed_result = _docker_admission_probe_completion(
        result,
        completion_token=completion_token,
    )
    if completed_result is None:
        error = _admission_probe_failure(result)
        settlement = _defer_docker_probe_settlement(
            container_id=container_id,
            command_task=command_task,
            handle=handle,
            acquisition=acquisition,
            completion_token=completion_token,
            state=state,
        )
        _attach_docker_probe_settlement(error, settlement)
        raise error
    acquisition.release()
    return completed_result


@dataclass(repr=False)
class _DockerToolAdmissionState:
    executable_evidence: ExecutionToolRequirementEvidence | None = None
    signature: object = None


@dataclass(frozen=True, repr=False)
class _DockerToolAdmissionObserver(RunnerExecutionAdmissionObserver):
    runner: DockerRunner
    state: _DockerToolAdmissionState = field(default_factory=_DockerToolAdmissionState)

    @staticmethod
    def _capability_identity(base):
        return (
            base.schema_version,
            base.subject,
            base.environment_fingerprint,
            base.image_fingerprint,
            base.toolchain_profile_fingerprint,
        )

    def _signature(self, base):
        secret_refs, resolver = normalize_runner_secret_env(
            self.runner.secret_env,
            self.runner.secret_resolver,
            credential_mode=self.runner.credential_mode,
            allow_raw_secret_env=self.runner._allow_raw_secret_env,
        )
        return (
            self._capability_identity(base),
            self.runner.container_id,
            self.runner.image,
            self.runner.default_cwd,
            self.runner.docker_path,
            tuple(self.runner.docker_cli_env_allowlist),
            tuple(sorted(docker_cli_env(self.runner.docker_cli_env_allowlist).items())),
            tuple(copy_runner_env(self.runner.env_overlay, inherit_env=False).items()),
            canonical_durable_json_bytes(
                {
                    name: ref.model_dump(mode="json", warnings=False)
                    for name, ref in secret_refs.items()
                },
                "docker_probe_secret_references",
            ),
            id(resolver),
            self.runner.credential_mode,
            self.runner._allow_raw_secret_env,
            self.runner._env_overlay_secret_values_present,
        )

    def _candidate(self, base, image_id=None, executables=()):
        from cayu.environments.admission import (
            ExecutionAdmissionCandidate,
            ExecutionCapabilityEvidence,
            ExecutionToolRequirementEvidence,
        )

        fingerprint = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(
                    {
                        "capability_identity": list(self._capability_identity(base)),
                        "container_id": self.runner.container_id,
                        "image_id": image_id,
                        "root": self.runner.default_cwd,
                    },
                    "docker_tool_observation",
                )
            ).hexdigest()
        )
        return ExecutionAdmissionCandidate(
            candidate="docker",
            evidence=ExecutionCapabilityEvidence.model_validate(
                {
                    **base.model_dump(mode="python", warnings=False),
                    "environment_fingerprint": fingerprint,
                    "image_fingerprint": image_id,
                    "tool_requirements": ExecutionToolRequirementEvidence(
                        environment_fingerprint=fingerprint,
                        image_fingerprint=image_id,
                        executables=executables,
                    ),
                }
            ),
        )

    def snapshot(self):
        self.runner._ensure_exec_open()
        if self.runner.container_id is not None:
            require_creation_cleanup_settled("docker", self.runner.container_id)
        base = self.runner.execution_capability_evidence()
        if self.state.executable_evidence is not None:
            if self._signature(base) != self.state.signature:
                return None
            # Only executable observations are cached. Current capability
            # evidence may withdraw support without changing runtime identity.
            return self._candidate(
                base,
                image_id=self.state.executable_evidence.image_fingerprint,
                executables=self.state.executable_evidence.executables,
            )
        from cayu.environments.admission import ExecutionExecutableEvidence

        probes = {probe.executable: probe for probe in self.requirements.executable_probes()}
        return self._candidate(
            base,
            executables=tuple(
                ExecutionExecutableEvidence(
                    executable=name,
                    state="declared",
                    requirement_fingerprint=probes[name].fingerprint if name in probes else None,
                )
                for name in self.requirements.executable_names()
            ),
        )

    async def collect(self):
        from cayu.environments.admission import ExecutionExecutableEvidence

        self.runner._ensure_exec_open()
        container_id = self.runner.container_id
        if container_id is None:
            raise DockerRuntimeConfigurationError("container_identity_missing")
        require_creation_cleanup_settled("docker", container_id)
        signature = self._signature(self.runner.execution_capability_evidence())
        observed_at = datetime.now(UTC)
        secret_refs, resolver = normalize_runner_secret_env(
            self.runner.secret_env,
            self.runner.secret_resolver,
            credential_mode=self.runner.credential_mode,
            allow_raw_secret_env=self.runner._allow_raw_secret_env,
        )
        environment = copy_runner_env(self.runner.env_overlay, inherit_env=False)
        validate_runner_env_file_environment(environment)
        validate_runner_env_file_environment(dict.fromkeys(secret_refs, ""))
        # This is the same read-only resolution and overlay precedence as exec.
        # Resolve before dispatching any guest work, and never publish values or
        # their digests as admission identity.
        resolved = (
            await resolve_secret_env(secret_refs, resolver) if secret_refs and resolver else {}
        )
        resolved_environment = merge_secret_env_values({}, resolved)
        resolved_environment.update(environment)
        environment = resolved_environment
        resolved = {}
        resolved_environment = {}

        async def inspect_identity():
            inspection = await _inspect_strict_container(
                self.runner.docker_path,
                container_id,
                docker_cli_env_allowlist=self.runner.docker_cli_env_allowlist,
            )
            image_id = inspection.get("Image")
            state = _require_mapping(inspection.get("State"), "container_state_unverified")
            if (
                inspection.get("Id") != container_id
                or type(image_id) is not str
                or re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None
                or state.get("Running") is not True
            ):
                raise DockerRuntimeConfigurationError("container_identity_unverified")
            return image_id

        image_id = await inspect_identity()
        probes = {probe.executable: probe for probe in self.requirements.executable_probes()}
        availability = await _probe_container_executables(
            self.runner.docker_path,
            container_id,
            required_executables=self.requirements.executable_names(),
            executable_probes=tuple(probes.values()),
            docker_cli_env_allowlist=self.runner.docker_cli_env_allowlist,
            cwd=self.runner.default_cwd,
            environment=environment,
        )
        final_image_id = await inspect_identity()
        # Use one final capability snapshot for both validation and composition;
        # a later reread could label the probes with a different native identity.
        base = self.runner.execution_capability_evidence()
        if final_image_id != image_id or self._signature(base) != signature:
            raise DockerRuntimeConfigurationError("container_identity_drift")
        candidate = self._candidate(
            base,
            image_id=image_id,
            executables=tuple(
                ExecutionExecutableEvidence(
                    executable=name,
                    state="live_verified" if available else "unavailable",
                    observed_at=observed_at if available else None,
                    valid_until=observed_at + timedelta(seconds=300) if available else None,
                    requirement_fingerprint=probes[name].fingerprint if name in probes else None,
                    reason_code=None if available else "executable_unavailable",
                    remediation_code=None if available else "install_executable",
                )
                for name, available in availability
            ),
        )
        self.state.signature = signature
        assert candidate.evidence is not None
        self.state.executable_evidence = candidate.evidence.tool_requirements
        return candidate

    async def refresh(self):
        await self.collect()


class _DockerRemoteWorkspaceBranchCapability(RemoteWorkspaceBranchCapability):
    """One exact container's retained filesystem for the guest branch protocol."""

    def __init__(self, container_id: str) -> None:
        self._container_id = container_id

    @property
    def resource_key(self) -> tuple[object, ...]:
        return ("docker", self._container_id)

    @property
    def allocation_fingerprint(self) -> str:
        encoded = f"docker\0{self._container_id}".encode()
        return "sha256:" + hashlib.sha256(encoded).hexdigest()


class DockerRunner(Runner, RunnerBinaryStreamCapability, DurableCommandRunner):
    """Executes commands inside a plain Docker container via the ``docker`` CLI.

    See ``cayu guide untrusted-code`` for setup and examples.

    Isolation is a parameter: pass ``runtime="runsc"`` (gVisor) or ``"kata"``
    (microVM) to ``create`` for a hardened boundary; the default (``runc``) is a
    convenience tier for trusted development, CI, conformance, and packaging,
    **not** a security boundary. Cayu never selects it implicitly for untrusted
    code. The host ``docker`` process receives only an explicit operational
    allowlist; the containerized command
    receives only the explicit per-call ``env`` plus declared ``secret_env``,
    carried through a private ``--env-file`` so values are never in
    host-visible argv or the Docker CLI's own process environment. ``secret_env``
    entries are resolved through ``secret_resolver`` at exec time and redacted
    from captured output. Private-registry credential helpers that need additional
    host variables must receive their names explicitly through
    ``docker_cli_env_allowlist``; those trusted grants reach only the host-side
    Docker CLI and its helpers, never the container command.
    """

    isolation = "docker"

    def _ensure_exec_open(self) -> None:
        super()._ensure_exec_open()
        require_creation_cleanup_settled("docker", self.container_reference)

    @property
    def resource_key(self) -> tuple[object, ...]:
        return ("docker", self.container_id or self.name)

    def _work_areas(self) -> tuple[WorkArea, ...]:
        container = container_area(self.container_id or self.name, self.name)
        inputs = self._strict_immutable_input_mounts
        if self._host_mount is not None:
            return (container, *self._host_mount)
        if self._runtime_evidence is not None:
            # Such a container was checked to have no other folder of the host.
            return (
                container,
                *(HostFolder(Path(item.source_path), writable=False) for item in inputs),
            )
        return (container, HostFolder(None))

    def workspace_capability(
        self,
        capability_type: type[RunnerWorkspaceCapabilityT],
    ) -> RunnerWorkspaceCapabilityT | None:
        if (
            type(self) is DockerRunner
            and capability_type is RemoteWorkspaceBranchCapability
            and self.container_id is not None
        ):
            # Only an exact container ID proves one retained container
            # filesystem; a reusable legacy name does not.
            capability = _DockerRemoteWorkspaceBranchCapability(self.container_id)
            return cast("RunnerWorkspaceCapabilityT", capability)
        return super().workspace_capability(capability_type)

    @property
    def container_reference(self) -> str:
        """Return the exact ID when Cayu owns one, otherwise the legacy name."""

        return self.container_id or self.name

    @property
    def workload_restrictions(self) -> DockerWorkloadRestrictions | None:
        """Restrictions verified on this container at creation, or ``None``."""

        return self._workload_restrictions

    @property
    def container_removed(self) -> bool:
        """Whether this owner has positively completed removal of its container.

        Closed execution alone is insufficient: stopping or detaching a runner
        does not prove that its workspace has been destroyed.
        """
        return self._container_removed

    def _execution_profile_material(self) -> dict[str, object] | None:
        """Return portable configuration when no deployment-local grants are present."""

        # Secret declarations, guest overlays, and host CLI environment grants
        # can carry or resolve deployment-local values. They must not become a
        # durable public hash oracle.
        if self.secret_env or self.env_overlay or self.docker_cli_env_allowlist:
            return None
        # Where the docker CLI lives on this host and how long a cancel waits
        # before killing are operational, so neither is part of the identity.
        if self._runtime_evidence is not None:
            evidence = self._runtime_evidence
            return {
                "image_identity": evidence.image_identity.model_dump(mode="json"),
                "restrictions": evidence.restrictions.model_dump(mode="json"),
                "default_cwd": self.default_cwd,
                "close_action": self.close_action,
                "network_mode": evidence.network_mode,
                "runtime": evidence.runtime,
                "seccomp_profile_sha256": evidence.seccomp_profile_sha256,
                "credential_mode": self.credential_mode.value,
                "allow_raw_secret_env": self._allow_raw_secret_env,
                "cancellation_cleanup": self.cancellation_cleanup,
                "timeout_cleanup": self.timeout_cleanup,
                "required_executables": list(evidence.required_executables),
                "immutable_input_mounts": [
                    {"projection_fingerprint": fingerprint, "target_path": target}
                    for fingerprint, target in evidence.immutable_input_mounts
                ],
                "process_transport": (
                    "python_subreaper_supervisor_v3"
                    if "python3" in evidence.required_executables
                    else "shell_supervisor"
                ),
                "durable_command_receipt": "cayu.docker_command_receipt.v1",
            }
        material: dict[str, object] = {
            "name": self.name,
            "image": self.image,
            "default_cwd": self.default_cwd,
            "close_action": self.close_action,
            "credential_mode": self.credential_mode.value,
            "allow_raw_secret_env": self._allow_raw_secret_env,
            "cancellation_cleanup": self.cancellation_cleanup,
            "timeout_cleanup": self.timeout_cleanup,
        }
        if self._workload_restrictions is not None:
            material["restrictions"] = self._workload_restrictions.model_dump(mode="json")
        return material

    def __init__(
        self,
        name: str,
        *,
        default_cwd: str = DEFAULT_DOCKER_CWD,
        close_action: DockerCloseAction = "none",
        docker_path: str | None = None,
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        secret_env: Sequence[SecretEnv] | Mapping[str, SecretRef] = (),
        secret_resolver: SecretResolver | None = None,
        credential_mode: CredentialModeInput = CredentialMode.RAW_ENV,
        allow_raw_secret_env: bool = True,
        env_overlay: Mapping[str, str] | None = None,
        _env_overlay_secret_values_present: bool | None = None,
        docker_cli_env_allowlist: Sequence[str] = (),
        image: str | None = None,
        _container_id: str | None = None,
        _runtime_evidence: _DockerRuntimeEvidence | None = None,
        _strict_seccomp_profile: str | None = None,
        _strict_immutable_input_mounts: Sequence[DockerImmutableInputMount] = (),
        _workload_restrictions: DockerWorkloadRestrictions | None = None,
        _execution_environment_authority: ExecutionEnvironmentAuthority | None = None,
        _host_mount: tuple[HostFolder, ...] | None = None,
    ) -> None:
        self.name = require_clean_nonblank(name, "name")
        # The host folder mounted in the container: empty for none, None when a container
        # made elsewhere may have any.
        self._host_mount = _host_mount
        self._supervisor_python_path: str | None = None
        self._container_removed = False
        self.default_cwd = _validate_guest_cwd(default_cwd)
        self.close_action = _validate_close_action(close_action)
        self.docker_path = _require_docker(docker_path)
        self.image = None if image is None else require_clean_nonblank(image, "image")
        if _runtime_evidence is not None and not isinstance(
            _runtime_evidence,
            _DockerRuntimeEvidence,
        ):
            raise TypeError("_runtime_evidence must be Docker runtime evidence or None.")
        self._runtime_evidence = _runtime_evidence
        if _workload_restrictions is not None and not isinstance(
            _workload_restrictions, DockerWorkloadRestrictions
        ):
            raise TypeError("_workload_restrictions must be DockerWorkloadRestrictions or None.")
        if (
            _runtime_evidence is not None
            and _workload_restrictions is not None
            and _workload_restrictions != _runtime_evidence.restrictions
        ):
            raise ValueError("Docker runtime evidence names different workload restrictions.")
        self._workload_restrictions = _workload_restrictions or (
            None if _runtime_evidence is None else _runtime_evidence.restrictions
        )
        self._strict_seccomp_profile = validate_docker_seccomp_profile(_strict_seccomp_profile)
        self._strict_immutable_input_mounts = _normalize_immutable_input_mounts(
            _strict_immutable_input_mounts,
            restrictions=None if _runtime_evidence is None else _runtime_evidence.restrictions,
        )
        self._admission_refresh_lock = asyncio.Lock()
        if _execution_environment_authority is not None:
            from cayu.environments.admission import ExecutionEnvironmentAuthority

            if type(_execution_environment_authority) is not ExecutionEnvironmentAuthority:
                raise TypeError(
                    "_execution_environment_authority must be an "
                    "ExecutionEnvironmentAuthority or None."
                )
            vars(self)["_cayu_execution_environment_authority"] = _execution_environment_authority
        if _container_id is not None and (
            type(_container_id) is not str
            or _DOCKER_CONTAINER_ID_PATTERN.fullmatch(_container_id) is None
        ):
            raise ValueError("_container_id must be a full lowercase Docker container ID.")
        evidence_container_id = (
            None if _runtime_evidence is None else _runtime_evidence.container_id
        )
        if (
            _container_id is not None
            and evidence_container_id is not None
            and _container_id != evidence_container_id
        ):
            raise ValueError("Docker runtime evidence belongs to another container ID.")
        self.container_id = _container_id or evidence_container_id
        self.credential_mode = normalize_credential_mode(credential_mode)
        self._allow_raw_secret_env = allow_raw_secret_env
        self.secret_env, self.secret_resolver = normalize_runner_secret_env(
            secret_env,
            secret_resolver,
            credential_mode=self.credential_mode,
            allow_raw_secret_env=allow_raw_secret_env,
        )
        # Trusted egress overlay (proxy vars + CA trust). Applied last on every
        # exec so model-controlled env cannot unset the enforced egress path.
        self.env_overlay = dict(env_overlay) if env_overlay else {}
        if (
            _env_overlay_secret_values_present is not None
            and type(_env_overlay_secret_values_present) is not bool
        ):
            raise TypeError("_env_overlay_secret_values_present must be bool or None.")
        self._env_overlay_secret_values_present = (
            bool(self.env_overlay)
            if _env_overlay_secret_values_present is None
            else _env_overlay_secret_values_present
        )
        self.docker_cli_env_allowlist = normalize_docker_cli_env_allowlist(docker_cli_env_allowlist)
        self.cancel_timeout_s = validate_cancel_timeout(cancel_timeout_s)
        self.cancellation_cleanup = validate_runner_cleanup_policy(
            cancellation_cleanup, "cancellation_cleanup", allow_sandbox_fallback=True
        )
        self.timeout_cleanup = validate_runner_cleanup_policy(
            timeout_cleanup, "timeout_cleanup", allow_sandbox_fallback=True
        )

    @classmethod
    async def resolve_container_id(
        cls,
        name: str,
        *,
        docker_path: str | None = None,
    ) -> str | None:
        """Resolve one exact Docker name without authorizing replacement."""

        del cls
        name = require_clean_nonblank(name, "name")
        docker = _require_docker(docker_path)
        identifiers = await _lookup_docker_container_ids(
            docker,
            # Docker treats a name filter as a regular expression. Escape the
            # caller-controlled literal so an apparent exact-name lookup can
            # never authorize an unrelated container (for example, name=".*").
            filter_value=f"name=^/{re.escape(name)}$",
        )
        return None if not identifiers else identifiers[0]

    @classmethod
    async def require_allocation_identity(
        cls,
        container_id: str,
        *,
        allocation_identity: str,
        docker_path: str | None = None,
    ) -> None:
        """Validate immutable creation metadata by exact ID without guest execution."""
        del cls
        if _DOCKER_CONTAINER_ID_PATTERN.fullmatch(container_id) is None:
            raise ValueError("container_id must be a full lowercase Docker container ID.")
        inspection = await _inspect_strict_container(
            _require_docker(docker_path),
            container_id,
            docker_cli_env_allowlist=(),
        )
        config = _require_mapping(inspection.get("Config"), "container_config_missing")
        labels = _require_mapping(config.get("Labels"), "container_allocation_identity_missing")
        if inspection.get("Id") != container_id or (
            labels.get("io.cayu.allocation-identity") != allocation_identity
        ):
            raise DockerContainerOwnershipError(
                "Docker allocation identity belongs to another owner."
            )

    @classmethod
    async def container_exists(
        cls,
        container_id: str,
        *,
        docker_path: str | None = None,
    ) -> bool:
        """Return exact presence only after a successful daemon lookup."""

        del cls
        if (
            type(container_id) is not str
            or _DOCKER_CONTAINER_ID_PATTERN.fullmatch(container_id) is None
        ):
            raise ValueError("container_id must be a full lowercase Docker container ID.")
        docker = _require_docker(docker_path)
        identifiers = await _lookup_docker_container_ids(
            docker,
            filter_value=f"id={container_id}",
        )
        if identifiers and identifiers[0] != container_id:
            raise DockerRuntimeConfigurationError("container_lookup_identity_drift")
        return bool(identifiers)

    @classmethod
    async def create(
        cls,
        name: str,
        *,
        image: str = DEFAULT_DOCKER_IMAGE,
        runtime: str | None = None,
        mount_path: str | None = None,
        mount_read_only: bool = False,
        default_cwd: str | None = None,
        close_action: DockerCloseAction = "remove",
        setup_commands: tuple[str, ...] = (),
        setup_command_timeout_s: int = 300,
        setup_files: Mapping[str, bytes] | None = None,
        docker_path: str | None = None,
        replace: bool = True,
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        cancellation_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_CANCELLATION_CLEANUP_POLICY,
        timeout_cleanup: RunnerCleanupPolicy = DEFAULT_RUNNER_TIMEOUT_CLEANUP_POLICY,
        secret_env: Sequence[SecretEnv] | Mapping[str, SecretRef] = (),
        secret_resolver: SecretResolver | None = None,
        credential_mode: CredentialModeInput = CredentialMode.RAW_ENV,
        allow_raw_secret_env: bool = True,
        network: str | None = None,
        extra_hosts: Sequence[str] = (),
        env_overlay: Mapping[str, str] | None = None,
        _env_overlay_secret_values_present: bool | None = None,
        ca_mount: tuple[str, str] | None = None,
        seccomp_profile: str | None = None,
        docker_cli_env_allowlist: Sequence[str] = (),
        image_identity: DockerImageIdentity | None = None,
        workload_restrictions: DockerWorkloadRestrictions | None = None,
        required_executables: Sequence[str] = (),
        executable_probes: Sequence[ToolExecutableRequirement] = (),
        toolchain_profile_fingerprint: str | None = None,
        immutable_input_mounts: Sequence[DockerImmutableInputMount] = (),
        allocation_identity: str | None = None,
        _execution_environment_authority: ExecutionEnvironmentAuthority | None = None,
        _process_local_owner: str | None = None,
        _labels: Mapping[str, str] | None = None,
        _sleep_seconds: int | None = None,
    ) -> DockerRunner:
        """Start a long-lived container and return a runner bound to it.

        ``mount_read_only=True`` makes that host bind mount read-only.
        With ``mount_path`` the host dir is bind-mounted at the same absolute path
        (convenience; pair with ``LocalWorkspace``). Without it, an in-container
        ``default_cwd`` is created (hardened; pair with ``RunnerWorkspace``, which
        needs python3 — install it via ``setup_commands``). ``runtime`` is passed
        to ``docker run --runtime`` (e.g. ``runsc``/``kata``). ``setup_commands``
        run as root, or as the restricted user with ``workload_restrictions``,
        each for at most ``setup_command_timeout_s``.

        For virtual egress, ``network`` attaches the container to a Docker network
        (e.g. an ``--internal`` one that blocks direct internet), ``extra_hosts``
        adds ``--add-host`` entries, ``ca_mount`` bind-mounts a
        ``(host_path, guest_path)`` CA read-only, and ``env_overlay`` is applied to
        every exec's environment (after model env, so it cannot be unset).

        ``seccomp_profile`` applies an explicit host-side Docker seccomp profile
        to the container. ``docker_cli_env_allowlist`` explicitly grants named host environment
        variables to the trusted Docker CLI and its credential helpers. It is for
        registry or daemon authentication only and never enters the guest.
        Managed containers always use Docker's minimal init as PID 1 so cleanup
        descendants orphaned by a worker exit are reaped after they finish.

        ``workload_restrictions`` alone hardens the container (non-root user,
        read-only root, no-new-privileges, dropped capabilities, pid, memory and
        CPU limits, bounded tmpfs) on any ``network``, including a virtual-egress
        network. Cayu verifies the live Docker inspection and the guest user before
        returning the runner, and runs its own helpers as that user. A hardened
        container still shares the host kernel; it is not an untrusted-code
        isolation boundary.

        ``image_identity`` plus ``workload_restrictions`` selects the strict,
        evidence-bearing path. It requires an exact no-network, no-writable-host-mount,
        credential-free container and ``replace=False``; manager-issued immutable
        input mounts are the only supported host projections. The resulting runner
        retains the full container ID and verifies the live Docker inspection and
        root write refusal before it can be exposed.
        """
        docker = _require_docker(docker_path)
        name = require_clean_nonblank(name, "name")
        image = require_clean_nonblank(image, "image")
        if image_identity is not None and workload_restrictions is None:
            raise ValueError("image_identity requires workload_restrictions.")
        if workload_restrictions is not None and not isinstance(
            workload_restrictions, DockerWorkloadRestrictions
        ):
            raise TypeError("workload_restrictions must be DockerWorkloadRestrictions or None.")
        if allocation_identity is not None and (
            type(allocation_identity) is not str
            or re.fullmatch(r"sha256:[0-9a-f]{64}", allocation_identity) is None
        ):
            raise ValueError("allocation_identity must be a lowercase SHA-256 identity.")
        if _process_local_owner is not None and (
            type(_process_local_owner) is not str
            or re.fullmatch(r"v1:[0-9a-z:-]{1,240}", _process_local_owner) is None
        ):
            raise ValueError("_process_local_owner must be a process-local owner token.")
        strict_mode = image_identity is not None
        owned_image_identity = (
            None
            if image_identity is None
            else DockerImageIdentity.model_validate(image_identity.model_dump(mode="python"))
        )
        owned_restrictions = (
            None
            if workload_restrictions is None
            else DockerWorkloadRestrictions.model_validate(
                workload_restrictions.model_dump(mode="python")
            )
        )
        immutable_mounts = _normalize_immutable_input_mounts(
            immutable_input_mounts,
            restrictions=owned_restrictions,
        )
        if immutable_mounts and not strict_mode:
            raise ValueError(
                "Immutable input mounts require strict evidence-bearing Docker creation."
            )
        owned_probes = copy_tool_executable_probes(executable_probes)
        executable_requirements = _normalize_required_executables(
            tuple(
                sorted(
                    set(_normalize_required_executables(required_executables)).union(
                        probe.executable for probe in owned_probes
                    )
                )
            )
        )
        if toolchain_profile_fingerprint is not None and (
            type(toolchain_profile_fingerprint) is not str
            or re.fullmatch(r"sha256:[0-9a-f]{64}", toolchain_profile_fingerprint) is None
        ):
            raise ValueError(
                "toolchain_profile_fingerprint must be a lowercase SHA-256 identity or None."
            )
        if toolchain_profile_fingerprint is not None and not strict_mode:
            raise ValueError(
                "toolchain_profile_fingerprint requires strict evidence-bearing Docker creation."
            )
        if executable_requirements and not strict_mode:
            raise ValueError(
                "required_executables require image_identity and workload_restrictions."
            )
        if owned_image_identity is not None:
            if image not in {DEFAULT_DOCKER_IMAGE, owned_image_identity.reference}:
                raise ValueError("image must match image_identity.reference.")
            image = owned_image_identity.reference
        runtime = _validate_runtime(runtime)
        if mount_path is not None:
            mount_path = _validate_mount_path(mount_path)
        if type(mount_read_only) is not bool:
            raise TypeError("mount_read_only must be a bool.")
        if mount_read_only and mount_path is None:
            raise ValueError("mount_read_only requires mount_path.")
        _validate_close_action(close_action)
        if type(replace) is not bool:
            raise TypeError("replace must be a bool.")
        if type(setup_command_timeout_s) is not int or setup_command_timeout_s <= 0:
            raise ValueError(
                "setup_command_timeout_s must be a positive integer number of seconds."
            )
        from cayu.environments._setup_files import stage_setup_files, validate_setup_files_bytes

        validated_setup_files = validate_setup_files_bytes(setup_files)
        if validated_setup_files and mount_path is not None:
            raise ValueError("DockerRunner.create forbids setup_files when mount_path is set.")
        environment_overlay = dict(env_overlay) if env_overlay else {}
        # Setup and diagnostics must use the same preflight-owned overlay as
        # the returned runner, even if caller data changes during allocation.
        env_overlay = environment_overlay
        if (
            _env_overlay_secret_values_present is not None
            and type(_env_overlay_secret_values_present) is not bool
        ):
            raise TypeError("_env_overlay_secret_values_present must be bool or None.")
        cancel_timeout = validate_cancel_timeout(cancel_timeout_s)
        cancellation_policy = validate_runner_cleanup_policy(
            cancellation_cleanup, "cancellation_cleanup", allow_sandbox_fallback=True
        )
        timeout_policy = validate_runner_cleanup_policy(
            timeout_cleanup, "timeout_cleanup", allow_sandbox_fallback=True
        )
        docker_cli_allowlist = normalize_docker_cli_env_allowlist(docker_cli_env_allowlist)
        seccomp_profile = validate_docker_seccomp_profile(seccomp_profile)
        if default_cwd is None:
            default_cwd = mount_path if mount_path is not None else DEFAULT_DOCKER_CWD
        default_cwd = _validate_guest_cwd(default_cwd)
        mode = normalize_credential_mode(credential_mode)
        validated_secret_env, validated_secret_resolver = normalize_runner_secret_env(
            secret_env,
            secret_resolver,
            credential_mode=mode,
            allow_raw_secret_env=allow_raw_secret_env,
        )
        if strict_mode:
            assert owned_image_identity is not None
            assert owned_restrictions is not None
            if replace:
                raise ValueError("Evidence-bearing Docker creation requires replace=False.")
            if mount_path is not None or ca_mount is not None:
                raise ValueError("Evidence-bearing Docker creation forbids host mounts.")
            if extra_hosts:
                raise ValueError("Evidence-bearing Docker creation forbids extra host mappings.")
            if network != "none":
                raise ValueError("Evidence-bearing Docker creation requires network='none'.")
            if setup_commands:
                raise ValueError(
                    "Evidence-bearing Docker creation requires tools baked into the image."
                )
            if validated_setup_files:
                raise ValueError("Evidence-bearing Docker creation forbids staging setup_files.")
            if validated_secret_env or env_overlay:
                raise ValueError(
                    "Evidence-bearing Docker creation forbids workload secret injection."
                )
            if mode is CredentialMode.RAW_ENV or allow_raw_secret_env:
                raise ValueError(
                    "Evidence-bearing Docker creation requires a non-readable credential mode."
                )
            if close_action != "remove":
                raise ValueError("Evidence-bearing Docker creation requires close_action='remove'.")
            if (
                cancellation_policy not in _STRICT_CLEANUP_POLICIES
                or timeout_policy not in _STRICT_CLEANUP_POLICIES
            ):
                raise ValueError(
                    "Evidence-bearing Docker creation requires container-level cleanup "
                    "or confirmed command cleanup with container fallback."
                )
            if not _cwd_in_tmpfs(default_cwd, owned_restrictions):
                raise ValueError(
                    "Evidence-bearing Docker default_cwd must be inside bounded tmpfs."
                )
        elif owned_restrictions is not None and mount_path is None:
            if not _cwd_in_tmpfs(default_cwd, owned_restrictions):
                raise ValueError("Hardened Docker default_cwd must be inside a configured tmpfs.")
        # Without capabilities, root cannot override file permissions or signal
        # the workload, so Cayu's own guest helpers run as the restricted user.
        helper_user = "root" if owned_restrictions is None else owned_restrictions.user
        seccomp_profile_sha256 = _seccomp_profile_fingerprint(seccomp_profile)
        owned_container_id: str | None = None
        runtime_evidence: _DockerRuntimeEvidence | None = None
        try:
            if replace:
                await _run_docker(
                    docker,
                    ["rm", "-f", name],
                    docker_cli_env_allowlist=docker_cli_allowlist,
                )
            # `docker exec` commands can intentionally delegate bounded cleanup
            # to a descendant which outlives the command's process group. Keep
            # Docker's minimal init as PID 1 so those orphaned owners are reaped
            # after they finish; plain `sleep infinity` cannot reap zombies.
            run_argv = ["run", "-d", "--init"]
            if owned_restrictions is not None:
                run_argv.extend(owned_restrictions.run_args())
            if runtime:
                run_argv += ["--runtime", runtime]
            if seccomp_profile is not None:
                run_argv += ["--security-opt", f"seccomp={seccomp_profile}"]
            run_argv += ["--name", name]
            if allocation_identity is not None:
                run_argv += ["--label", f"io.cayu.allocation-identity={allocation_identity}"]
            if _process_local_owner is not None:
                # Only allocations whose records end with this process carry it;
                # see cayu.environments.process_ownership.
                run_argv += [
                    "--label",
                    f"{DOCKER_PROCESS_LOCAL_OWNER_LABEL}={_process_local_owner}",
                ]
            if _labels is not None:
                for label_key, label_value in _labels.items():
                    run_argv += [
                        "--label",
                        f"{require_clean_nonblank(label_key, '_labels')}="
                        f"{require_clean_nonblank(label_value, '_labels')}",
                    ]
            if network is not None:
                run_argv += ["--network", require_clean_nonblank(network, "network")]
            for host_entry in extra_hosts:
                run_argv += ["--add-host", require_clean_nonblank(host_entry, "extra_hosts")]
            if mount_path is not None:
                run_argv += [
                    "--mount",
                    f"type=bind,source={mount_path},target={mount_path}"
                    + (",readonly" if mount_read_only else ""),
                ]
            if ca_mount is not None:
                ca_host, ca_guest = _validate_ca_mount(ca_mount)
                run_argv += [
                    "--mount",
                    f"type=bind,source={ca_host},target={ca_guest},readonly",
                ]
            for immutable_mount in immutable_mounts:
                run_argv += [
                    "--mount",
                    "type=bind,"
                    f"source={immutable_mount.source_path},"
                    f"target={immutable_mount.target_path},readonly",
                ]
            if _sleep_seconds is not None:
                if type(_sleep_seconds) is not int or _sleep_seconds < 1:
                    raise ValueError("_sleep_seconds must be a positive integer.")
                run_argv += ["--entrypoint", "sleep", image, str(_sleep_seconds)]
            elif strict_mode:
                # Ignore image-authored ENTRYPOINT/CMD startup hooks. The exact
                # admitted command path starts only through later docker exec.
                run_argv += ["--entrypoint", "sleep", image, "infinity"]
            else:
                run_argv += [image, "sleep", "infinity"]
            started = await _run_docker(
                docker,
                run_argv,
                docker_cli_env_allowlist=docker_cli_allowlist,
            )
            if started.exit_code != 0:
                detail = _docker_lifecycle_detail(
                    started.stderr,
                    _docker_lifecycle_redactor(env_overlay, docker_cli_allowlist),
                )
                raise RuntimeError(f"docker run failed (exit {started.exit_code}): {detail}")
            candidate_container_id = started.stdout.strip()
            if _DOCKER_CONTAINER_ID_PATTERN.fullmatch(candidate_container_id) is not None:
                owned_container_id = candidate_container_id
            elif owned_restrictions is not None:
                raise DockerContainerOwnershipError(
                    "Docker did not return a full exact container ID; cleanup ownership is "
                    "ambiguous and no name-based cleanup was attempted."
                )
            container_reference = owned_container_id or name
            # Isolated mode: create the in-container workspace root (runs as root;
            # plain docker's default exec user is root, so no chmod needed). Bind
            # mode reuses the existing host dir, so skip (and never chmod the host).
            if mount_path is None:
                mkdir_script = f"mkdir -p {shlex.quote(default_cwd)}"
                if validated_setup_files and owned_restrictions is None:
                    # A custom image may declare a non-root USER without
                    # workload_restrictions. Creating default_cwd as root would
                    # leave it root-owned and unwritable by staging_runner
                    # (which runs as the container's default user). Give a
                    # newly created directory to the container's default user.
                    user_probe = await _run_docker(
                        docker,
                        [
                            "exec",
                            container_reference,
                            "sh",
                            "-c",
                            'printf "%s:%s" "$(id -u)" "$(id -g)"',
                        ],
                        docker_cli_env_allowlist=docker_cli_allowlist,
                    )
                    if user_probe.exit_code != 0:
                        detail = _docker_lifecycle_detail(
                            user_probe.stderr,
                            _docker_lifecycle_redactor(env_overlay, docker_cli_allowlist),
                        )
                        raise RuntimeError(f"docker workspace user probe failed: {detail}")
                    guest_uid_gid = user_probe.stdout.strip()
                    if (
                        guest_uid_gid
                        and guest_uid_gid != "0:0"
                        and re.fullmatch(r"[0-9]+:[0-9]+", guest_uid_gid) is not None
                    ):
                        quoted_cwd = shlex.quote(default_cwd)
                        mkdir_script = (
                            f"if [ ! -e {quoted_cwd} ]; then "
                            f"mkdir -p {quoted_cwd} && chown {guest_uid_gid} {quoted_cwd}; "
                            f"else mkdir -p {quoted_cwd}; fi"
                        )
                made = await _run_docker(
                    docker,
                    [
                        "exec",
                        "-u",
                        helper_user,
                        container_reference,
                        "sh",
                        "-c",
                        mkdir_script,
                    ],
                    docker_cli_env_allowlist=docker_cli_allowlist,
                )
                if made.exit_code != 0:
                    detail = _docker_lifecycle_detail(
                        made.stderr,
                        _docker_lifecycle_redactor(env_overlay, docker_cli_allowlist),
                    )
                    raise RuntimeError(f"docker workspace mkdir failed: {detail}")
            if owned_restrictions is not None:
                # Fresh private tmpfs; never initialize tool state as root or copy host state.
                paths = " ".join(
                    shlex.quote(path) for path in owned_restrictions.home_environment.values()
                )
                initialized = await _run_docker(
                    docker,
                    ["exec", container_reference, "sh", "-c", f"umask 077; mkdir -p {paths}"],
                    docker_cli_env_allowlist=docker_cli_allowlist,
                    timeout_s=30,
                )
                if initialized.exit_code != 0 or initialized.timed_out:
                    raise DockerRuntimeConfigurationError("writable_home_initialization_failed")
            # Setup runs on the (already-attached) network with the egress
            # overlay applied, so any setup traffic is brokered like the app's —
            # it is subject to the same egress policy, so bake tools that need
            # arbitrary hosts into the image rather than installing them here.
            if validated_setup_files:
                staging_runner = cls(
                    name,
                    image=image,
                    default_cwd=default_cwd,
                    close_action="none",
                    docker_path=docker,
                    cancel_timeout_s=cancel_timeout,
                    cancellation_cleanup=cancellation_policy,
                    timeout_cleanup=timeout_policy,
                    credential_mode=mode,
                    allow_raw_secret_env=allow_raw_secret_env,
                    env_overlay=environment_overlay,
                    _env_overlay_secret_values_present=_env_overlay_secret_values_present,
                    docker_cli_env_allowlist=docker_cli_allowlist,
                    _container_id=owned_container_id,
                    _workload_restrictions=owned_restrictions,
                )
                await stage_setup_files(
                    staging_runner,
                    validated_setup_files,
                    label="docker setup file",
                    timeout_s=setup_command_timeout_s,
                )
            setup_environment = dict(env_overlay or {})
            for cmd in setup_commands:
                with runner_env_file(setup_environment) as setup_env_file:
                    setup_argv = ["exec", "-u", helper_user]
                    if validated_setup_files:
                        setup_argv += ["-w", default_cwd]
                    if setup_env_file is not None:
                        setup_argv += ["--env-file", setup_env_file]
                    setup_argv += [container_reference, "sh", "-c", cmd]
                    res = await _run_docker(
                        docker,
                        setup_argv,
                        docker_cli_env_allowlist=docker_cli_allowlist,
                        timeout_s=setup_command_timeout_s,
                    )
                if res.exit_code != 0:
                    detail = _docker_lifecycle_detail(
                        res.stderr,
                        _docker_lifecycle_redactor(env_overlay, docker_cli_allowlist),
                    )
                    raise RuntimeError(f"docker setup command failed: {detail}")
            if strict_mode:
                assert owned_container_id is not None
                assert owned_image_identity is not None
                assert owned_restrictions is not None
                observed_at = datetime.now(UTC)
                inspection = await _inspect_strict_container(
                    docker,
                    owned_container_id,
                    docker_cli_env_allowlist=docker_cli_allowlist,
                )
                image_id, image_reference = _verify_strict_container_inspection(
                    inspection,
                    container_id=owned_container_id,
                    image_identity=owned_image_identity,
                    restrictions=owned_restrictions,
                    network_mode="none",
                    runtime=runtime,
                    seccomp_profile=seccomp_profile,
                    immutable_input_mounts=immutable_mounts,
                )
                await _probe_immutable_input_mounts(
                    docker,
                    owned_container_id,
                    immutable_mounts,
                    docker_cli_env_allowlist=docker_cli_allowlist,
                    supervise_guest=False,
                )
                executable_availability = await _probe_strict_container(
                    docker,
                    owned_container_id,
                    restrictions=owned_restrictions,
                    required_executables=executable_requirements,
                    executable_probes=owned_probes,
                    docker_cli_env_allowlist=docker_cli_allowlist,
                    supervise_guest=False,
                )
                runtime_evidence = _DockerRuntimeEvidence(
                    container_id=owned_container_id,
                    image_id=image_id,
                    image_reference=image_reference,
                    network_mode="none",
                    default_cwd=default_cwd,
                    runtime=runtime,
                    seccomp_profile_sha256=seccomp_profile_sha256,
                    restrictions=owned_restrictions,
                    image_identity=owned_image_identity,
                    toolchain_profile_fingerprint=toolchain_profile_fingerprint,
                    required_executables=executable_requirements,
                    executable_probes=owned_probes,
                    executable_availability=executable_availability,
                    immutable_input_mounts=tuple(
                        (mount.projection_fingerprint, mount.target_path)
                        for mount in immutable_mounts
                    ),
                    observed_at=observed_at,
                    valid_until=observed_at + timedelta(seconds=300),
                )
            elif owned_restrictions is not None:
                assert owned_container_id is not None
                inspection = await _inspect_strict_container(
                    docker,
                    owned_container_id,
                    docker_cli_env_allowlist=docker_cli_allowlist,
                )
                _verify_container_restrictions(
                    inspection,
                    container_id=owned_container_id,
                    restrictions=owned_restrictions,
                    network_mode=network,
                    runtime=runtime,
                    seccomp_profile=seccomp_profile,
                )
                await _probe_strict_container(
                    docker,
                    owned_container_id,
                    restrictions=owned_restrictions,
                    required_executables=(),
                    docker_cli_env_allowlist=docker_cli_allowlist,
                    supervise_guest=False,
                )
        except BaseException as create_error:
            # Retained rollback must never target a name that a replacement
            # can reuse after this failed constructor returns.
            cleanup_reference = owned_container_id
            if cleanup_reference is not None:

                async def rollback(progress):
                    cleanup = await _run_docker(
                        docker,
                        ["rm", "-f", cleanup_reference],
                        docker_cli_env_allowlist=docker_cli_allowlist,
                    )
                    if cleanup.exit_code != 0 or cleanup.timed_out:
                        raise DockerContainerOwnershipError(
                            "Docker creation failed and exact-container cleanup was not confirmed."
                        )

                await settle_creation_cleanup(
                    rollback,
                    adapter="docker",
                    original=create_error,
                    message="Docker creation and cleanup both failed.",
                    timeout_s=cancel_timeout,
                    identity=cleanup_reference,
                )
            raise
        return cls(
            name,
            image=image,
            default_cwd=default_cwd,
            close_action=close_action,
            docker_path=docker,
            cancel_timeout_s=cancel_timeout,
            cancellation_cleanup=cancellation_policy,
            timeout_cleanup=timeout_policy,
            secret_env=validated_secret_env,
            secret_resolver=validated_secret_resolver,
            credential_mode=mode,
            allow_raw_secret_env=allow_raw_secret_env,
            env_overlay=environment_overlay,
            _env_overlay_secret_values_present=_env_overlay_secret_values_present,
            docker_cli_env_allowlist=docker_cli_allowlist,
            _container_id=owned_container_id,
            _runtime_evidence=runtime_evidence,
            _strict_seccomp_profile=seccomp_profile,
            _strict_immutable_input_mounts=immutable_mounts,
            _workload_restrictions=owned_restrictions,
            _execution_environment_authority=_execution_environment_authority,
            _host_mount=(
                None
                if runtime_evidence is not None
                else docker_host_mount(mount_path, read_only=mount_read_only)
            ),
        )

    @classmethod
    async def reconnect_strict(
        cls,
        name: str,
        *,
        container_id: str,
        image_identity: DockerImageIdentity,
        workload_restrictions: DockerWorkloadRestrictions,
        default_cwd: str = DEFAULT_DOCKER_CWD,
        runtime: str | None = None,
        seccomp_profile: str | None = None,
        docker_path: str | None = None,
        required_executables: Sequence[str] = (),
        executable_probes: Sequence[ToolExecutableRequirement] = (),
        toolchain_profile_fingerprint: str | None = None,
        immutable_input_mounts: Sequence[DockerImmutableInputMount] = (),
        cancellation_cleanup: RunnerCleanupPolicy = "sandbox",
        timeout_cleanup: RunnerCleanupPolicy = "sandbox",
        cancel_timeout_s: float | None = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS,
        _execution_environment_authority: ExecutionEnvironmentAuthority | None = None,
    ) -> DockerRunner:
        """Reattach to one exact strict container after re-verifying live evidence."""

        name = require_clean_nonblank(name, "name")
        cancel_timeout = validate_cancel_timeout(cancel_timeout_s)
        cancellation_policy = validate_runner_cleanup_policy(
            cancellation_cleanup, "cancellation_cleanup", allow_sandbox_fallback=True
        )
        timeout_policy = validate_runner_cleanup_policy(
            timeout_cleanup, "timeout_cleanup", allow_sandbox_fallback=True
        )
        if (
            cancellation_policy not in _STRICT_CLEANUP_POLICIES
            or timeout_policy not in _STRICT_CLEANUP_POLICIES
        ):
            raise ValueError(
                "Strict Docker reconnect requires container-level cleanup "
                "or confirmed command cleanup with container fallback."
            )
        if (
            type(container_id) is not str
            or _DOCKER_CONTAINER_ID_PATTERN.fullmatch(container_id) is None
        ):
            raise ValueError("container_id must be a full lowercase Docker container ID.")
        if not isinstance(image_identity, DockerImageIdentity):
            raise TypeError("image_identity must be DockerImageIdentity.")
        if not isinstance(workload_restrictions, DockerWorkloadRestrictions):
            raise TypeError("workload_restrictions must be DockerWorkloadRestrictions.")
        owned_image_identity = DockerImageIdentity.model_validate(
            image_identity.model_dump(mode="python")
        )
        owned_restrictions = DockerWorkloadRestrictions.model_validate(
            workload_restrictions.model_dump(mode="python")
        )
        default_cwd = _validate_guest_cwd(default_cwd)
        if not _cwd_in_tmpfs(default_cwd, owned_restrictions):
            raise ValueError("Strict Docker reconnect cwd must be inside bounded tmpfs.")
        runtime = _validate_runtime(runtime)
        seccomp_profile = validate_docker_seccomp_profile(seccomp_profile)
        immutable_mounts = _normalize_immutable_input_mounts(
            immutable_input_mounts,
            restrictions=owned_restrictions,
        )
        owned_probes = copy_tool_executable_probes(executable_probes)
        executable_requirements = _normalize_required_executables(
            tuple(
                sorted(
                    set(_normalize_required_executables(required_executables)).union(
                        probe.executable for probe in owned_probes
                    )
                )
            )
        )
        if toolchain_profile_fingerprint is not None and (
            type(toolchain_profile_fingerprint) is not str
            or re.fullmatch(r"sha256:[0-9a-f]{64}", toolchain_profile_fingerprint) is None
        ):
            raise ValueError(
                "toolchain_profile_fingerprint must be a lowercase SHA-256 identity or None."
            )
        docker = _require_docker(docker_path)
        require_creation_cleanup_settled("docker", container_id)
        observed_at = datetime.now(UTC)
        inspection = await _inspect_strict_container(
            docker,
            container_id,
            docker_cli_env_allowlist=(),
        )
        image_id, image_reference = _verify_strict_container_inspection(
            inspection,
            container_id=container_id,
            image_identity=owned_image_identity,
            restrictions=owned_restrictions,
            network_mode="none",
            runtime=runtime,
            seccomp_profile=seccomp_profile,
            immutable_input_mounts=immutable_mounts,
        )
        await _probe_immutable_input_mounts(
            docker,
            container_id,
            immutable_mounts,
            docker_cli_env_allowlist=(),
        )
        executable_availability = await _probe_strict_container(
            docker,
            container_id,
            restrictions=owned_restrictions,
            required_executables=executable_requirements,
            executable_probes=owned_probes,
            docker_cli_env_allowlist=(),
        )
        runtime_evidence = _DockerRuntimeEvidence(
            container_id=container_id,
            image_id=image_id,
            image_reference=image_reference,
            network_mode="none",
            default_cwd=default_cwd,
            runtime=runtime,
            seccomp_profile_sha256=_seccomp_profile_fingerprint(seccomp_profile),
            restrictions=owned_restrictions,
            image_identity=owned_image_identity,
            toolchain_profile_fingerprint=toolchain_profile_fingerprint,
            required_executables=executable_requirements,
            executable_probes=owned_probes,
            executable_availability=executable_availability,
            immutable_input_mounts=tuple(
                (mount.projection_fingerprint, mount.target_path) for mount in immutable_mounts
            ),
            observed_at=observed_at,
            valid_until=observed_at + timedelta(seconds=300),
        )
        require_creation_cleanup_settled("docker", container_id)
        return cls(
            name,
            image=owned_image_identity.reference,
            default_cwd=default_cwd,
            close_action="remove",
            docker_path=docker,
            credential_mode=CredentialMode.TRUSTED_TOOL,
            allow_raw_secret_env=False,
            cancel_timeout_s=cancel_timeout,
            cancellation_cleanup=cancellation_policy,
            timeout_cleanup=timeout_policy,
            _container_id=container_id,
            _runtime_evidence=runtime_evidence,
            _strict_seccomp_profile=seccomp_profile,
            _strict_immutable_input_mounts=immutable_mounts,
            _execution_environment_authority=_execution_environment_authority,
        )

    async def refresh_execution_admission(self) -> None:
        """Revalidate one exact strict container without extending stale claims."""

        async with self._admission_refresh_lock:
            self._ensure_exec_open()
            evidence = self._runtime_evidence
            if evidence is None or evidence.valid_until > datetime.now(UTC):
                return
            if (
                self.container_id != evidence.container_id
                or _seccomp_profile_fingerprint(self._strict_seccomp_profile)
                != evidence.seccomp_profile_sha256
                or tuple(
                    (mount.projection_fingerprint, mount.target_path)
                    for mount in self._strict_immutable_input_mounts
                )
                != evidence.immutable_input_mounts
            ):
                raise DockerRuntimeConfigurationError("admission_configuration_drift")
            # Timestamp the start, not the end, of live observation. Slow probes
            # must not turn old observations into newly valid evidence.
            observed_at = datetime.now(UTC)
            inspection = await _inspect_strict_container(
                self.docker_path,
                evidence.container_id,
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
            )
            image_id, image_reference = _verify_strict_container_inspection(
                inspection,
                container_id=evidence.container_id,
                image_identity=evidence.image_identity,
                restrictions=evidence.restrictions,
                network_mode=evidence.network_mode,
                runtime=evidence.runtime,
                seccomp_profile=self._strict_seccomp_profile,
                immutable_input_mounts=self._strict_immutable_input_mounts,
            )
            if (image_id, image_reference) != (evidence.image_id, evidence.image_reference):
                raise DockerRuntimeConfigurationError("image_identity_drift")
            await _probe_immutable_input_mounts(
                self.docker_path,
                evidence.container_id,
                self._strict_immutable_input_mounts,
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
            )
            availability = await _probe_strict_container(
                self.docker_path,
                evidence.container_id,
                restrictions=evidence.restrictions,
                required_executables=evidence.required_executables,
                executable_probes=evidence.executable_probes,
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
            )
            self._ensure_exec_open()
            self._runtime_evidence = replace(
                evidence,
                observed_at=observed_at,
                valid_until=observed_at + timedelta(seconds=300),
                executable_availability=availability,
            )

    async def collect_execution_admission_candidate(self):
        """Re-observe the exact strict container after lifecycle-owned setup."""

        evidence = self._runtime_evidence
        if evidence is None:
            return self.execution_admission_candidate()
        container_id = self.container_id
        if container_id is None:
            raise DockerRuntimeConfigurationError("container_identity_missing")
        require_creation_cleanup_settled("docker", container_id)
        if _seccomp_profile_fingerprint(self._strict_seccomp_profile) != (
            evidence.seccomp_profile_sha256
        ):
            raise DockerRuntimeConfigurationError("seccomp_profile_drift")
        # Timestamp the start, not the end, of the complete observation. The
        # sequential live probes must not make an old inspection appear fresh.
        observed_at = datetime.now(UTC)
        inspection = await _inspect_strict_container(
            self.docker_path,
            container_id,
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        image_id, image_reference = _verify_strict_container_inspection(
            inspection,
            container_id=container_id,
            image_identity=evidence.image_identity,
            restrictions=evidence.restrictions,
            network_mode=evidence.network_mode,
            runtime=evidence.runtime,
            seccomp_profile=self._strict_seccomp_profile,
            immutable_input_mounts=self._strict_immutable_input_mounts,
        )
        await _probe_immutable_input_mounts(
            self.docker_path,
            container_id,
            self._strict_immutable_input_mounts,
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        executable_availability = await _probe_strict_container(
            self.docker_path,
            container_id,
            restrictions=evidence.restrictions,
            required_executables=evidence.required_executables,
            executable_probes=evidence.executable_probes,
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        self._runtime_evidence = replace(
            evidence,
            image_id=image_id,
            image_reference=image_reference,
            executable_availability=executable_availability,
            observed_at=observed_at,
            valid_until=observed_at + timedelta(seconds=300),
        )
        require_creation_cleanup_settled("docker", container_id)
        return self.execution_admission_candidate()

    def execution_capability_evidence(self):
        """Describe Docker honestly and bind strict evidence to the exact container."""

        from cayu.environments.admission import (
            ExecutionCapabilityClaim,
            ExecutionCapabilityEvidence,
            ExecutionExecutableEvidence,
            ExecutionToolRequirementEvidence,
        )

        evidence = self._runtime_evidence
        command_tree_cleanup = (
            self.timeout_cleanup == "command_or_sandbox"
            and self.cancellation_cleanup == "command_or_sandbox"
            and _command_tree_is_verifiable(evidence)
        )
        if evidence is None:
            unsupported = {
                "untrusted_code_isolation": "docker_untrusted_isolation_unsupported",
                "real_credential_non_possession": "docker_credential_boundary_unverified",
                "deny_by_default_network": "docker_network_boundary_unverified",
                "brokered_egress": "docker_brokered_egress_unverified",
                "guest_privilege_containment": "docker_privilege_boundary_unverified",
                "unprivileged_guest": "docker_privilege_boundary_unverified",
                "host_filesystem_isolation": "docker_host_filesystem_unverified",
                "read_only_host_inputs": "docker_host_filesystem_unverified",
                "reconnect": "docker_reconnect_unsupported",
            }
            # Hardening verified at creation backs the privilege claims on any
            # network; it says nothing about the network or host filesystem.
            hardened_claims = (
                ()
                if self._workload_restrictions is None
                else docker_privilege_claims(self._workload_restrictions)
            )
            for claim in hardened_claims:
                unsupported.pop(claim.capability)
            return ExecutionCapabilityEvidence(
                subject="docker",
                claims=(
                    ExecutionCapabilityClaim.available("confirmed_cancellation"),
                    ExecutionCapabilityClaim.available("confirmed_cleanup"),
                    *hardened_claims,
                    *(
                        ExecutionCapabilityClaim.unsupported(
                            capability,
                            reason_code=reason_code,
                            remediation_code=(
                                "select_reconnectable_execution"
                                if capability == "reconnect"
                                else "use_verified_docker_restrictions"
                            ),
                        )
                        for capability, reason_code in unsupported.items()
                    ),
                ),
            )

        def live_claim(
            capability: str,
            *,
            observation: Literal["denied", "supported"],
            details: tuple[CapabilityDetail, ...] = (),
        ) -> ExecutionCapabilityClaim:
            return ExecutionCapabilityClaim(
                capability=capability,
                state="live_verified",
                proof_source="runtime_preflight",
                observation=observation,
                observed_at=evidence.observed_at,
                valid_until=evidence.valid_until,
                adapter_details=details,
            )

        privilege_claims = docker_privilege_claims(
            evidence.restrictions,
            observed_at=evidence.observed_at,
            valid_until=evidence.valid_until,
        )
        read_only_input_claim = (
            live_claim(
                "read_only_host_inputs",
                observation="supported",
                details=(
                    CapabilityDetail(
                        name="projection_count",
                        value=len(evidence.immutable_input_mounts),
                    ),
                    CapabilityDetail(
                        name="manager_bind_mount",
                        value=True,
                    ),
                    CapabilityDetail(name="root_write_refused", value=True),
                ),
            )
            if evidence.immutable_input_mounts
            else ExecutionCapabilityClaim.unsupported(
                "read_only_host_inputs",
                reason_code="docker_host_inputs_not_mounted",
                remediation_code="configure_immutable_input_projection",
            )
        )
        unsupported = (
            ExecutionCapabilityClaim.unsupported(
                "untrusted_code_isolation",
                reason_code="docker_untrusted_isolation_unsupported",
                remediation_code="select_untrusted_isolation",
            ),
            ExecutionCapabilityClaim.unsupported(
                "brokered_egress",
                reason_code="docker_network_disabled",
                remediation_code="select_brokered_egress",
            ),
        )
        executable_availability = dict(evidence.executable_availability)
        probe_fingerprints = {
            probe.executable: probe.fingerprint for probe in evidence.executable_probes
        }
        tool_requirements = ExecutionToolRequirementEvidence(
            environment_fingerprint=evidence.environment_fingerprint,
            image_fingerprint=evidence.image_fingerprint,
            executables=tuple(
                ExecutionExecutableEvidence(
                    executable=executable,
                    requirement_fingerprint=probe_fingerprints.get(executable),
                    state=(
                        "live_verified" if executable_availability[executable] else "unavailable"
                    ),
                    observed_at=(
                        evidence.observed_at if executable_availability[executable] else None
                    ),
                    valid_until=(
                        evidence.valid_until if executable_availability[executable] else None
                    ),
                    reason_code=(
                        None if executable_availability[executable] else "executable_unavailable"
                    ),
                    remediation_code=(
                        None if executable_availability[executable] else "rebuild_trusted_image"
                    ),
                )
                for executable in evidence.required_executables
            ),
        )
        return ExecutionCapabilityEvidence(
            subject="docker",
            environment_fingerprint=evidence.environment_fingerprint,
            image_fingerprint=evidence.image_fingerprint,
            toolchain_profile_fingerprint=evidence.toolchain_profile_fingerprint,
            claims=(
                live_claim("real_credential_non_possession", observation="supported"),
                live_claim(
                    "deny_by_default_network",
                    observation="denied",
                    details=(CapabilityDetail(name="network_none", value=True),),
                ),
                *privilege_claims,
                live_claim(
                    "host_filesystem_isolation",
                    observation="supported",
                    details=(
                        CapabilityDetail(
                            name="read_only_host_mount_count",
                            value=len(evidence.immutable_input_mounts),
                        ),
                        CapabilityDetail(name="writable_host_mount_count", value=0),
                        CapabilityDetail(name="cwd_bounded_tmpfs", value=True),
                    ),
                ),
                read_only_input_claim,
                live_claim(
                    "confirmed_cancellation",
                    observation="supported",
                    details=(
                        # Container removal is the policy or its fallback.
                        CapabilityDetail(name="container_cleanup", value=True),
                        CapabilityDetail(name="command_tree_cleanup", value=command_tree_cleanup),
                        # The same stop for a command with a durable receipt
                        # (run_command and run_check in an app's tool call).
                        CapabilityDetail(
                            name="receipt_command_tree_cleanup", value=command_tree_cleanup
                        ),
                        CapabilityDetail(name="exact_container_owner", value=True),
                    ),
                ),
                live_claim(
                    "confirmed_cleanup",
                    observation="supported",
                    details=(
                        CapabilityDetail(name="close_remove", value=True),
                        CapabilityDetail(name="exact_container_owner", value=True),
                    ),
                ),
                live_claim(
                    "reconnect",
                    observation="supported",
                    details=(CapabilityDetail(name="exact_container_id", value=True),),
                ),
                *unsupported,
            ),
            tool_requirements=tool_requirements,
        )

    def execution_admission_candidate(self):
        """Return capability evidence for this exact Docker execution target."""

        from cayu.environments.admission import ExecutionAdmissionCandidate

        return ExecutionAdmissionCandidate(
            candidate="docker",
            evidence=self.execution_capability_evidence(),
        )

    def execution_admission_observer(self, requirements):
        if self._runtime_evidence is not None or not requirements.executable_names():
            return super().execution_admission_observer(requirements)
        return _DockerToolAdmissionObserver(self, requirements)

    def execution_admission_candidate_for(self, requirements):
        if self._runtime_evidence is not None or not requirements.executable_names():
            return self.execution_admission_candidate()
        return _DockerToolAdmissionObserver(self, requirements).snapshot()

    def workload_authority(self, name: str):
        """Declare a shipped workload only for its exact selected image."""

        if (
            name == BROWSER_FETCH_WORKLOAD_NAME
            and self.image == PINNED_BROWSER_FETCH_WORKLOAD.image
        ):
            return PINNED_BROWSER_FETCH_WORKLOAD
        if (
            name == BROWSER_SESSION_WORKLOAD_NAME
            and self.image == PINNED_BROWSER_SESSION_WORKLOAD.image
        ):
            return PINNED_BROWSER_SESSION_WORKLOAD
        return None

    def browser_recording_supported(self) -> bool:
        """Docker samples the active page and finalizes recordings before disposal."""

        return True

    def output_secret_values_present(self) -> bool:
        """Declare whether Docker resolves runner-owned secret environment values."""

        return bool(self.secret_env) or self._env_overlay_secret_values_present

    def _receipt_connection_identity(self) -> str:
        return sha256(
            command_receipt.canonical(
                {
                    "docker_path": self.docker_path,
                    "environment": docker_cli_env(self.docker_cli_env_allowlist),
                }
            )
        ).hexdigest()

    def _receipt_request_identity(self, prepared: tuple) -> str:
        command, cwd, env, overlay, removed, _secrets, _resolver, timeout, stdin, limit = prepared
        return sha256(
            command_receipt.canonical(
                {
                    "command": command.model_dump(mode="json"),
                    "cwd": cwd,
                    "env": env,
                    "overlay": overlay,
                    "removed": list(removed),
                    "timeout": timeout,
                    "stdin": stdin,
                    "limit": limit,
                }
            )
        ).hexdigest()

    def prepare_command_receipt(
        self,
        identity: dict[str, Any],
        *,
        command: ExecCommand,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_s: int,
        output_limit_bytes: int,
    ) -> dict[str, Any] | None:
        if (
            self._runtime_evidence is None
            or not self.container_id
            or "python3" not in self._runtime_evidence.required_executables
            or self.cancellation_cleanup not in _STRICT_CLEANUP_POLICIES
            or self.timeout_cleanup not in _STRICT_CLEANUP_POLICIES
            or self.output_secret_values_present()
            or command.kind != "process"
            or type(output_limit_bytes) is not int
            or not 0 <= output_limit_bytes <= command_receipt.MAX_OUTPUT_BYTES
        ):
            return None
        prepared = self._prepare_exec_request(
            command,
            cwd=cwd,
            env=env,
            env_remove=(),
            timeout_s=timeout_s,
            stdin=None,
            output_limit_bytes=output_limit_bytes,
        )
        return command_receipt.descriptor(
            {
                "schema": "cayu.docker_command_authority.v1",
                "identity": identity,
                "key": secrets.token_hex(32),
                "container_id": self.container_id,
                "connection_sha256": self._receipt_connection_identity(),
                "request_sha256": self._receipt_request_identity(prepared),
                "timeout_seconds": timeout_s,
                "output_limit": output_limit_bytes,
            }
        )

    async def exec_with_receipt(
        self,
        command: ExecCommand,
        *,
        receipt: dict[str, Any],
        redactor: SecretRedactor,
        cwd: str | None,
        env: dict[str, str] | None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None,
        stdin: str | None,
        output_limit_bytes: int | None,
        on_timeout: Callable[[ExecResult], Awaitable[None]] | None = None,
    ) -> ExecResult:
        return await self._exec(
            command,
            output_redactor=redactor,
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=stdin,
            output_limit_bytes=output_limit_bytes,
            receipt=command_receipt.descriptor(receipt),
            on_timeout=on_timeout,
        )

    async def _read_command_receipt(
        self,
        identity: dict[str, Any],
        receipt: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Return the exact operation's authenticated receipt payload, if there is one."""

        owned = command_receipt.descriptor(receipt)
        if (
            owned["identity"] != command_receipt.validate_identity(identity)
            or owned["container_id"] != self.container_id
            or owned["connection_sha256"] != self._receipt_connection_identity()
        ):
            return None
        paths = [
            f"{directory}/receipt.json"
            for directory in _receipt_directories(owned["identity"]["operation_id"])
        ]
        # This trusted read command cannot launch the original command. File
        # identity is not evidence: only the authenticated exact receipt is.
        script = (
            "import os,sys\n"
            "for path in sys.argv[1:]:\n"
            "    try: fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)\n"
            "    except OSError: continue\n"
            "    data=os.read(fd,3145729); os.close(fd)\n"
            "    sys.stdout.buffer.write(data)\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)"
        )
        result = await run_subprocess(
            SubprocessCommand(
                argv=[
                    self.docker_path,
                    "exec",
                    self.container_reference,
                    "python3",
                    "-I",
                    "-S",
                    "-c",
                    script,
                    *paths,
                ]
            ),
            env=docker_cli_env(self.docker_cli_env_allowlist),
            timeout_s=10,
            output_limit_bytes=command_receipt.MAX_RECEIPT_BYTES + 1,
        )
        if result.exit_code or result.timed_out or result.stdout_truncated:
            return None
        try:
            return command_receipt.verify(
                result.stdout.encode("utf-8"),
                identity=owned["identity"],
                key=bytes.fromhex(owned["key"]),
                output_limit=owned["output_limit"],
                timeout_seconds=owned["timeout_seconds"],
                request_sha256=owned["request_sha256"],
            )
        except ValueError:
            return None

    async def observe_command_receipt(
        self,
        identity: dict[str, Any],
        receipt: dict[str, Any],
    ) -> ExecResult | None:
        payload = await self._read_command_receipt(identity, receipt)
        if payload is None:
            return None
        # A timeout carries no cleanup artifact: the guest's word that its tree
        # is gone does not verify it.
        return ExecResult(
            stdout=base64.b64decode(payload["stdout"]).decode("utf-8", errors="replace"),
            stderr=base64.b64decode(payload["stderr"]).decode("utf-8", errors="replace"),
            exit_code=payload["exit_code"],
            timed_out=payload["timed_out"],
            stdout_bytes=payload["stdout_bytes"],
            stderr_bytes=payload["stderr_bytes"],
            stdout_truncated=payload["stdout_bytes"] > payload["output_limit"],
            stderr_truncated=payload["stderr_bytes"] > payload["output_limit"],
        )

    async def settle_timed_out_command(
        self,
        identity: dict[str, Any],
        receipt: dict[str, Any],
        *,
        before_removal: Callable[[], Awaitable[None]],
    ) -> list[dict[str, Any]]:
        owned = command_receipt.descriptor(receipt)
        if (
            owned["identity"] != command_receipt.validate_identity(identity)
            or owned["container_id"] != self.container_id
        ):
            raise ValueError("Durable command settlement names another allocation.")
        handle = _DockerCommandHandle(
            docker_path=self.docker_path,
            name=self.container_reference,
            pid_file="",  # Only the worker that launched the supervisor knows it.
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        # Verify whatever the cleanup policy is: a kept container needs proof.
        handle.require_confirmed_tree = True
        # No new command may start before the stop is verified.
        self._command_cleanups_pending += 1
        try:
            try:
                payload = await self._read_command_receipt(identity, receipt)
            except Exception:
                payload = None  # As if there were no receipt: nothing can be verified.
            except BaseException:
                self._poison_exec()
                raise
            if payload is not None and not payload["timed_out"]:
                raise ValueError("Durable command did not time out.")
            if (
                payload is not None
                and "supervisor" in payload
                and _command_tree_is_verifiable(self._runtime_evidence)
            ):
                assert self._runtime_evidence is not None
                supervisor, started = payload["supervisor"]
                handle.signed_supervisor = (supervisor, started)
                handle.tree_observer_writable_paths = _guest_writable_paths(
                    self._runtime_evidence.restrictions
                )
            # Without both, the handle refuses, so the container is removed.
            stopped = await self._settle_receipt_cleanup(handle, "command")
            if stopped.artifact["status"] == "completed":
                return stopped.artifacts
            await before_removal()
            removed = await self._settle_receipt_cleanup(None, "sandbox")
            return [*stopped.artifacts, *removed.artifacts]
        finally:
            self._command_cleanups_pending -= 1
            self._command_cleanup_settled()

    async def _settle_receipt_cleanup(
        self, handle: _DockerCommandHandle | None, policy: RunnerCleanupPolicy
    ) -> RunnerCleanupResult:
        return await self._settle_command_cleanup(
            lambda: cleanup_runner_command_with_diagnostic(
                self,
                handle=handle,
                adapter="docker",
                timeout_s=self.cancel_timeout_s,
                policy=policy,
            ),
            adapter="docker",
            timeout_s=runner_cleanup_observation_timeout(policy, self.cancel_timeout_s),
            policy=policy,
        )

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
            raise TypeError("DockerRunner redactor must be a SecretRedactor.")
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

    async def exec_stream(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stdout_limit_bytes: int | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        if stdin is None and stdout is None:
            raise ValueError("DockerRunner exec_stream requires binary stdin or stdout.")
        operation = self._exec(
            command,
            output_redactor=SecretRedactor(),
            cwd=cwd,
            env=env,
            env_remove=env_remove,
            timeout_s=timeout_s,
            stdin=None,
            output_limit_bytes=output_limit_bytes,
            stdin_stream=stdin,
            stdout_stream=stdout,
            stdout_limit_bytes=stdout_limit_bytes,
        )
        del command, cwd, env, env_remove, timeout_s, stdin, stdout, output_limit_bytes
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
        """Validate Docker's exact transport contract without side effects."""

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
    ) -> tuple[
        ExecCommand,
        str,
        dict[str, str],
        dict[str, str],
        tuple[str, ...],
        dict[str, SecretRef],
        SecretResolver | None,
        int | None,
        str | None,
        int | None,
    ]:
        """Own one complete Docker request before lookup or dispatch."""

        if type(command) is not ExecCommand:
            raise TypeError("DockerRunner command must be an ExecCommand.")
        self._ensure_exec_open()
        owned_command = copy_exec_command(command)
        environment = copy_runner_env(env, inherit_env=False)
        env_overlay = copy_runner_env(self.env_overlay, inherit_env=False)
        validated_env_remove = validate_runner_env_remove(env_remove)
        working_dir = self.resolve_cwd(cwd)
        timeout = validate_timeout(timeout_s)
        standard_input = validate_stdin(stdin)
        output_limit = validate_output_limit(output_limit_bytes)
        validate_runner_env_file_environment(environment)
        validate_runner_env_file_environment(env_overlay)
        declared_secret_env, secret_resolver = normalize_runner_secret_env(
            self.secret_env,
            self.secret_resolver,
            credential_mode=self.credential_mode,
            allow_raw_secret_env=self._allow_raw_secret_env,
        )
        validate_runner_env_file_environment(dict.fromkeys(declared_secret_env, ""))
        validate_secret_env_collisions(environment, declared_secret_env)
        return (
            owned_command,
            working_dir,
            environment,
            env_overlay,
            validated_env_remove,
            declared_secret_env,
            secret_resolver,
            timeout,
            standard_input,
            output_limit,
        )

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
        stdin_stream: BinaryIO | None = None,
        stdout_stream: BinaryIO | None = None,
        stdout_limit_bytes: int | None = None,
        receipt: dict[str, Any] | None = None,
        on_timeout: Callable[[ExecResult], Awaitable[None]] | None = None,
    ) -> ExecResult:
        binary_input = validate_binary_input_stream(stdin_stream)
        binary_output = validate_binary_output_stream(stdout_stream)
        if binary_input is not None and stdin is not None:
            raise ValueError("DockerRunner accepts either text stdin or binary stdin, not both.")
        if binary_output is None and stdout_limit_bytes is not None:
            raise ValueError("DockerRunner stdout_limit_bytes requires binary stdout.")
        if stdout_limit_bytes is not None:
            validate_output_limit(stdout_limit_bytes)
        try:
            (
                owned_command,
                working_dir,
                environment,
                env_overlay,
                validated_env_remove,
                declared_secret_env,
                secret_resolver,
                timeout,
                standard_input,
                output_limit,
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
            owned_command = None
            working_dir = ""
            environment = {}
            env_overlay = {}
            validated_env_remove = ()
            declared_secret_env = {}
            secret_resolver = None
            standard_input = None
            cwd = None
            env = None
            env_remove = ()
            stdin = None
            del output_redactor
            raise
        finally:
            del command
        if receipt is not None:
            receipt = command_receipt.descriptor(receipt)
            if (
                binary_input is not None
                or binary_output is not None
                or standard_input is not None
                or receipt["container_id"] != self.container_id
                or receipt["connection_sha256"] != self._receipt_connection_identity()
                or receipt["request_sha256"]
                != self._receipt_request_identity(
                    (
                        owned_command,
                        working_dir,
                        environment,
                        env_overlay,
                        validated_env_remove,
                        declared_secret_env,
                        secret_resolver,
                        timeout,
                        standard_input,
                        output_limit,
                    )
                )
                or self.output_secret_values_present()
                or self._runtime_evidence is None
                or self.cancellation_cleanup not in _STRICT_CLEANUP_POLICIES
                or self.timeout_cleanup not in _STRICT_CLEANUP_POLICIES
            ):
                raise ValueError("Durable command conflicts with its prepared authority.")
        env = None
        stdin = None
        resolved_secrets = (
            await resolve_secret_env(declared_secret_env, secret_resolver)
            if declared_secret_env and secret_resolver is not None
            else {}
        )
        environment = merge_secret_env_values(environment, resolved_secrets)
        environment = remove_runner_env(environment, validated_env_remove)
        invocation_redactor = resolved_secret_redactor(resolved_secrets).merged_with(
            output_redactor
        )
        if env_overlay:
            # Applied last: the enforced egress overlay must win over model env.
            environment.update(env_overlay)
        command_id = uuid4().hex
        pid_file = f"{DOCKER_COMMAND_STATE_DIR}/{command_id}.pid"
        handle = _DockerCommandHandle(
            docker_path=self.docker_path,
            name=self.container_reference,
            pid_file=pid_file,
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        python_executable = "python3"
        python_supervisor = (
            self._runtime_evidence is not None
            and "python3" in self._runtime_evidence.required_executables
        )
        if "PATH" in environment and python_supervisor:
            # Resolve under the admitted container environment, before the
            # command's PATH is applied. Keep that PATH intact for its child.
            if self._supervisor_python_path is None:
                interpreter = await _run_docker_admission_probe(
                    self.docker_path,
                    self.container_reference,
                    script="command -v python3",
                    supervise_guest=True,
                    docker_cli_env_allowlist=self.docker_cli_env_allowlist,
                )
                path = interpreter.stdout.strip()
                if (
                    interpreter.exit_code != 0
                    or interpreter.timed_out
                    or interpreter.cancelled
                    or not path.startswith("/")
                    or "\n" in path
                ):
                    raise DockerRuntimeConfigurationError("python_supervisor_unavailable")
                self._supervisor_python_path = path
            python_executable = self._supervisor_python_path
        if _command_tree_is_verifiable(self._runtime_evidence):
            assert self._runtime_evidence is not None
            handle.tree_observer_writable_paths = _guest_writable_paths(
                self._runtime_evidence.restrictions
            )
        verify_timeout = (
            receipt is not None
            and self.timeout_cleanup == "command_or_sandbox"
            and handle.tree_observer_writable_paths is not None
        )
        with runner_env_file(environment) as env_file:
            environment = {}
            argv = _build_docker_exec_argv(
                self.docker_path,
                self.container_reference,
                owned_command,
                cwd=working_dir,
                env_file=env_file,
                has_stdin=standard_input is not None or binary_input is not None,
                pid_file=pid_file,
                python_executable=python_executable,
                python_supervisor=python_supervisor,
            )
            if receipt is not None:
                prefix = [self.docker_path, "exec", "-i", "-w", working_dir]
                if env_file is not None:
                    prefix.extend(["--env-file", env_file])
                argv = [
                    *prefix,
                    self.container_reference,
                    python_executable,
                    "-I",
                    "-S",
                    "-c",
                    command_receipt.guest_program(),
                    # Unused by the program: the tree observer finds the
                    # supervisor by this argument.
                    pid_file,
                ]
                _validate_docker_exec_argv(argv)
                directory, fallback_directory = _receipt_directories(
                    receipt["identity"]["operation_id"]
                )
                standard_input = (
                    json.dumps(
                        {
                            "identity": receipt["identity"],
                            "key": receipt["key"],
                            "request_sha256": receipt["request_sha256"],
                            "argv": list(owned_command.argv or ()),
                            "directory": directory,
                            "fallback_directory": fallback_directory,
                            "timeout_seconds": receipt["timeout_seconds"],
                            "hold_after_timeout": verify_timeout,
                            "output_limit": receipt["output_limit"],
                        }
                    )
                    + "\n"
                )
                invocation_redactor = invocation_redactor.merged_with(
                    SecretRedactor((receipt["key"],))
                )
                timeout = receipt["timeout_seconds"] + (
                    _RECEIPT_VERIFICATION_GRACE_SECONDS
                    if verify_timeout
                    else _RECEIPT_TIMEOUT_GRACE_SECONDS
                )
            # The trusted host docker process receives only the bounded operational
            # allowlist. Container env values ride in --env-file,
            # never in the CLI's own environment, so a model-controlled env cannot hijack
            # the host CLI (e.g. by setting DOCKER_HOST to an attacker daemon).
            host_env = docker_cli_env(self.docker_cli_env_allowlist)
            observed: ExecResult | None = None
            try:
                result = await run_subprocess(
                    SubprocessCommand(argv=argv),
                    env=host_env,
                    timeout_s=timeout,
                    stdin=standard_input,
                    stdin_stream=binary_input,
                    stdout_stream=binary_output,
                    stdout_limit_bytes=stdout_limit_bytes,
                    output_limit_bytes=output_limit,
                    output_redactor=invocation_redactor,
                )
                # A receipt gives the command's outcome. It cannot clear the client's
                # own timeout, which still requires a verified stop.
                client_timed_out = result.timed_out
                if receipt is not None and (verify_timeout or not result.timed_out):
                    # No new command starts between the client's timeout and its cleanup,
                    # which takes this fence over without yielding.
                    self._command_cleanups_pending += client_timed_out
                    try:
                        observed = await self.observe_command_receipt(receipt["identity"], receipt)
                    finally:
                        self._command_cleanups_pending -= client_timed_out
                    if observed is not None:
                        result = redact_command_receipt_result(
                            observed, invocation_redactor, receipt["output_limit"]
                        )
                        if result.timed_out and on_timeout is not None:
                            self._command_cleanups_pending += 1  # As above.
                            try:
                                with contextlib.suppress(Exception):
                                    await on_timeout(result)
                            finally:
                                self._command_cleanups_pending -= 1
                    elif not result.timed_out:
                        if result.exit_code == command_receipt.DISK_FULL_EXIT_CODE:
                            self._record_loss("sandbox_disk_full")
                            raise OSError(
                                errno.ENOSPC,
                                "The sandbox's disk was full, so the command's result could not be saved.",
                            )
                        raise RuntimeError("Durable command terminal evidence is unavailable.")
            except SubprocessLaunchRefused:
                # The local exec syscall refused the CLI before guest dispatch.
                raise
            except asyncio.CancelledError as exc:
                cleanup = await self._cleanup_command(
                    handle=handle,
                    policy=self.cancellation_cleanup,
                    cancellation=exc,
                )
                self._apply_cleanup_result(cleanup)
                attach_cancellation_artifacts(exc, cleanup.artifacts)
                raise
            except Exception as exc:
                # A local Docker CLI transport or binary-stream failure does not
                # prove that the supervised guest command stopped. Settle it with
                # the same policy as an interrupted caller before returning the
                # primary failure; otherwise a failed source/sink can strand work
                # in the container while the runner still appears reusable.
                # Fence reuse before the loss probe yields, and keep the fence
                # until cleanup settles, so no new command starts in between.
                self._command_cleanups_pending += 1
                try:
                    try:
                        loss = await self._observe_container_loss()
                    except asyncio.CancelledError as cancellation:
                        cleanup = await self._cleanup_command(
                            handle=handle,
                            policy=self.cancellation_cleanup,
                            cancellation=cancellation,
                        )
                        self._apply_cleanup_result(cleanup)
                        attach_cancellation_artifacts(cancellation, cleanup.artifacts)
                        raise
                    if loss is not None:
                        self._record_loss(loss)
                    cleanup = await self._cleanup_command(
                        handle=handle,
                        policy=self.cancellation_cleanup,
                    )
                finally:
                    self._command_cleanups_pending -= 1
                    self._command_cleanup_settled()
                self._apply_cleanup_result(cleanup)
                attach_cancellation_artifacts(exc, cleanup.artifacts)
                raise
        if client_timed_out or result.timed_out:
            cleanup = await self._cleanup_command(
                handle=handle,
                policy=self.timeout_cleanup,
            )
            self._apply_cleanup_result(cleanup)
            if receipt is not None and observed is None:
                if not cleanup.close_runner:
                    # The guest can publish after the first read, up to its stop.
                    try:
                        observed = await self.observe_command_receipt(receipt["identity"], receipt)
                    except asyncio.CancelledError as exc:
                        attach_cancellation_artifacts(exc, cleanup.artifacts)
                        raise
                    except Exception:
                        observed = None  # The stop is settled; only the output is lost.
                if observed is not None:
                    result = redact_command_receipt_result(
                        observed, invocation_redactor, receipt["output_limit"]
                    )
                else:
                    # These are the Docker client's streams, not the command's.
                    result = result.model_copy(
                        update={
                            "stdout": "",
                            "stderr": "",
                            "stdout_truncated": True,
                            "stderr_truncated": True,
                            "stdout_bytes": None,
                            "stderr_bytes": None,
                        }
                    )
            result = result.model_copy(
                update={"artifacts": [*result.artifacts, *cleanup.artifacts]}
            )
        return redact_exec_result(result, resolved_secrets)

    async def _cleanup_command(
        self,
        *,
        handle: _DockerCommandHandle,
        policy: RunnerCleanupPolicy,
        cancellation: asyncio.CancelledError | None = None,
    ) -> RunnerCleanupResult:
        preserving_sandbox = preserve_sandbox_on_command_cleanup.get() and policy in {
            "sandbox",
            "command_or_sandbox",
        }
        handle.require_confirmed_tree = policy == "command_or_sandbox" or preserving_sandbox
        if preserving_sandbox:
            # Preserve strict termination evidence when replacing sandbox removal
            # with command-only cleanup. Unverified stop acknowledgements cannot
            # authorize runner reuse, even if the guest reports success.
            policy = "command"

        async def cleanup_owned() -> RunnerCleanupResult:
            if policy == "none" and not await handle.has_started():
                self._poison_exec()
            return await cleanup_runner_command_with_diagnostic(
                self,
                handle=handle,
                adapter="docker",
                timeout_s=self.cancel_timeout_s,
                policy=policy,
            )

        return await self._settle_command_cleanup(
            cleanup_owned,
            adapter="docker",
            timeout_s=runner_cleanup_observation_timeout(policy, self.cancel_timeout_s),
            policy=policy,
            cancellation=cancellation,
        )

    @classmethod
    async def drain_failed_creations(
        cls, *, timeout_s: float = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS
    ) -> int:
        """Join or retry retained constructor rollback without reallocating."""
        return await drain_creation_cleanups("docker", timeout_s=timeout_s)

    @classmethod
    async def drain_failed_attachments(
        cls, *, timeout_s: float = DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS
    ) -> int:
        """Retry exact retained admission-probe cleanup without reconnecting."""
        return await drain_acquisition_restorations("docker", timeout_s=timeout_s)

    async def _finalize_browser_recordings(self, *, normal: bool) -> None:
        """Settle optional media before allocation disposal; never browser input."""
        if (
            self.workload_authority(PINNED_BROWSER_SESSION_WORKLOAD.name)
            != PINNED_BROWSER_SESSION_WORKLOAD
        ):
            return
        with contextlib.suppress(Exception):
            await _run_docker(
                self.docker_path,
                [
                    "exec",
                    self.container_reference,
                    "python3",
                    "/opt/cayu-browser/worker.py",
                    "--finalize-recordings",
                    "normal" if normal else "partial",
                ],
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
                timeout_s=6,
            )
        # Missing acknowledgement is reconciled as partial/unavailable. Never
        # repeat browser input or business work to fill a media gap.

    async def close(self) -> None:
        action = self.close_action
        await self._settle_terminal_lifecycle(
            lambda: self._close_owned(action),
            action=action,
            timeout_s=self.cancel_timeout_s,
            waiting_for=_DOCKER_CLOSE_STEPS.get(action),
        )

    @classmethod
    def _close_all_at_interpreter_exit(cls, entries: Sequence[tuple[Runner, str | None]]) -> int:
        """Remove owned containers with one bounded ``docker rm -f`` per daemon.

        Only removals count: an unsettled ``remove`` (``close()`` with
        ``close_action="remove"``, or ``kill()``), or ``None`` when the
        configured close action removes. A ``stop`` or ``none`` runner keeps
        its container, as its owner asked, and only an exact owned container ID
        is ever removed, never a name.
        """

        groups: dict[tuple[str, tuple[str, ...]], list[DockerRunner]] = {}
        for runner, action in entries:
            if (
                not isinstance(runner, DockerRunner)
                or (runner.close_action if action is None else action) != "remove"
                or runner._container_removed
                or runner.container_id is None
            ):
                continue
            key = (runner.docker_path, tuple(runner.docker_cli_env_allowlist))
            groups.setdefault(key, []).append(runner)
        removed = 0
        for (docker_path, allowlist), runners in groups.items():
            container_ids = list(dict.fromkeys(cast("str", r.container_id) for r in runners))
            try:
                result = subprocess.run(
                    [docker_path, "rm", "-f", *container_ids],
                    env=docker_cli_env(allowlist),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=_DOCKER_EXIT_REMOVE_TIMEOUT_S,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode != 0:
                continue
            for runner in runners:
                runner._container_removed = True
            removed += len(container_ids)
        return removed

    async def _close_owned(self, action: DockerCloseAction) -> None:
        if action == "remove":
            await self._remove_container()
        elif action == "stop":
            await self._stop_container()

    async def fence_guest_processes_for_egress_cutover(self) -> None:
        """Terminate detached guest work while retaining container/workspace identity."""

        self._ensure_exec_open()
        restrictions = self._workload_restrictions
        result = await _run_docker(
            self.docker_path,
            [
                "exec",
                "-u",
                # Root without capabilities cannot signal the restricted workload.
                "root" if restrictions is None else restrictions.user,
                self.container_reference,
                "python3",
                "-I",
                "-S",
                "-c",
                _DOCKER_EGRESS_CUTOVER_FENCE_SCRIPT,
            ],
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
            timeout_s=10,
        )
        if result.exit_code != 0 or result.timed_out:
            raise RuntimeError("Docker guest processes could not be fenced for egress cutover.")

    async def kill(self) -> bool:
        """Remove the Docker container for shared runner cleanup diagnostics."""

        await self._settle_terminal_lifecycle(
            self._remove_container,
            action="remove",
            timeout_s=self.cancel_timeout_s,
            waiting_for=_DOCKER_CLOSE_STEPS["remove"],
        )
        if self._container_removed:
            # Command cleanup, not session finalization, removed the sandbox.
            self._record_loss("container_removed")
        return True

    async def _observe_container_loss(self) -> str | None:
        """Classify why a failed command's container may be unusable, never raising.

        Runs one bounded ``docker container inspect`` after an exec failure and
        before cleanup, so the classification describes the container as the
        failure left it. The result is a fixed code; Docker's text is not kept.
        """

        try:
            result = await _run_docker(
                self.docker_path,
                ["container", "inspect", "--format", "{{.State.Status}}", self.container_reference],
                docker_cli_env_allowlist=self.docker_cli_env_allowlist,
                timeout_s=_CONTAINER_LOSS_PROBE_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        return _classify_container_probe(result)

    async def _remove_container(self) -> None:
        result = await _run_docker(
            self.docker_path,
            ["rm", "-f", self.container_reference],
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        if result.exit_code != 0 or result.timed_out:
            detail = _docker_lifecycle_detail(
                result.stderr,
                _docker_lifecycle_redactor(
                    self.env_overlay,
                    self.docker_cli_env_allowlist,
                ),
            )
            raise RuntimeError(
                f"docker rm failed for the owned container (exit {result.exit_code}): {detail}"
            )
        self._container_removed = True

    async def _stop_container(self) -> None:
        result = await _run_docker(
            self.docker_path,
            ["stop", self.container_reference],
            docker_cli_env_allowlist=self.docker_cli_env_allowlist,
        )
        if result.exit_code != 0 or result.timed_out:
            detail = _docker_lifecycle_detail(
                result.stderr,
                _docker_lifecycle_redactor(
                    self.env_overlay,
                    self.docker_cli_env_allowlist,
                ),
            )
            raise RuntimeError(
                f"docker stop failed for the owned container (exit {result.exit_code}): {detail}"
            )
