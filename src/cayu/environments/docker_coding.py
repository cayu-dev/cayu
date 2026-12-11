"""Bounded trusted-code Docker environment with conflict-aware workspace sync."""

from __future__ import annotations

import asyncio
import re
import socket
import subprocess
import threading
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from cayu._coding_product_authority import (
    CODING_PRODUCT_FINAL_GIT_MAX_CHANGES,
    CodingProductSourceCopyAuthority,
    is_final_git_result_envelope,
    source_copy_authority_from_metadata,
)
from cayu._filesystem_lock import cooperative_path_lock
from cayu._task_wait import await_shielded_task_outcome
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    require_durable_clean_nonblank,
    thaw_json_value,
)
from cayu.artifacts.base import ArtifactStore
from cayu.credentials import CredentialMode
from cayu.environments._cleanup_handoff import keep_cleanup_owners
from cayu.environments._ephemeral_git import (
    GIT_ENV_REMOVE,
    EphemeralGitBaseline,
    ephemeral_git_baseline,
    git_filter_configuration_is_safe,
    initialize_ephemeral_git_baseline,
    sync_bound_tree_size,
)
from cayu.environments._finalization_disposal import checkpoint_finalization_disposal
from cayu.environments._phase_timing import environment_phase_step
from cayu.environments._setup_commands import (
    run_setup_commands,
    setup_commands_sha256,
    validate_setup_command_timeout,
    validated_setup_commands,
)
from cayu.environments._sync_staging import SyncBindingStagingCapacity
from cayu.environments.admission import (
    ExecutionAdmissionCandidate,
    ExecutionCapabilityClaim,
    ExecutionCapabilityEvidence,
    ExecutionEnvironmentAuthority,
    ExecutionExecutableEvidence,
    ExecutionRequirements,
    ExecutionToolRequirementEvidence,
)
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import (
    MAX_WORKSPACE_TRANSFER_ARCHIVE_BYTES,
    MAX_WORKSPACE_TRANSFER_FILE_BYTES,
    MAX_WORKSPACE_TRANSFER_FILES,
    MAX_WORKSPACE_TRANSFER_TOTAL_BYTES,
    BoundWorkspace,
    SyncBinding,
    SyncCopyBackScope,
    WorkspaceSnapshot,
    _should_sync_back,
)
from cayu.environments.coding_toolchains import (
    CodingAdmissionProbe,
    CodingToolchainProfile,
    _fingerprint,
    owned_coding_toolchain_profile,
)
from cayu.environments.deferred import DeferredMaterialization, EnvironmentMaterializationError
from cayu.environments.docker_toolchains import (
    DockerCodingToolchainError,
    DockerCodingToolchainProfile,
    verify_local_docker_coding_toolchain_dependencies,
)
from cayu.environments.factory import (
    EnvironmentAllocationContext,
    EnvironmentAllocationScope,
    EnvironmentAllocationState,
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
)
from cayu.environments.process_ownership import process_local_owner_exited
from cayu.environments.warm_spares import WarmSparePool, WarmSpareRequirementsUnsatisfied
from cayu.immutable_inputs import (
    DockerImmutableInputMount,
    ImmutableInputAdapterCapability,
    ImmutableInputAttachment,
    ImmutableInputStore,
    LocalImmutableInput,
    docker_immutable_input_capability,
)
from cayu.runners._cleanup import validate_cancel_timeout
from cayu.runners.base import ExecCommand, Runner
from cayu.runners.docker import (
    DOCKER_PROCESS_LOCAL_OWNER_LABEL,
    DockerRunner,
    _require_docker,
    _run_docker,
    validate_docker_seccomp_profile,
)
from cayu.runners.docker_workload import DockerImageIdentity, DockerWorkloadRestrictions
from cayu.runtime._binding_cleanup import (
    BindingFinalizeFailure,
    binding_finalize_status,
    record_binding_finalize_failures,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.tools.base import ToolContext
from cayu.workspaces._workspace_origin import metadata_with_workspace_origin
from cayu.workspaces.base import Workspace, WorkspaceManifestLimits, matches_list_pattern
from cayu.workspaces.local import LocalWorkspace
from cayu.workspaces.revisions import (
    WorkspaceRevisionDeltaStatus,
    WorkspaceRevisionObservation,
    WorkspaceRevisionObservationLimits,
    WorkspaceRevisionObservationStatus,
    compare_workspace_revisions,
    observe_deterministic_workspace,
)
from cayu.workspaces.runner import RunnerWorkspace
from cayu.workspaces.sources import _source_name

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.scopes import KnowledgeAccessScope

DOCKER_CODING_PROTECTED_DIRECTORY_NAMES = (".cayu", ".git", ".runtime")
_DEFERRED_RECONNECT_KIND = "docker_coding_deferred"
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
_ALLOCATION_ID = re.compile(r"ealloc_[0-9a-f]{32}\Z")
_SPARE_NAME_PREFIX = "cayu-coding-spare-"
_WARM_SPARE_DOCKER_TIMEOUT_S = 30.0
# How long a coding runner's command cleanup or container removal waits for
# Docker. The final close of a finished session waits this long, and
# ``docker rm -f`` on a loaded host can take far longer than the standalone
# runner's five seconds.
DEFAULT_DOCKER_CODING_CANCEL_TIMEOUT_SECONDS = 30.0
#: How long each workspace setup command may run, unless the factory sets otherwise.
DEFAULT_DOCKER_CODING_SETUP_COMMAND_TIMEOUT_SECONDS = 600
_DOCKER_CODING_RUNTIME_EXECUTABLES = ("git", "python3", "rm", "sh", "sleep")
_GIT_HASH_PATH_CHUNK_BYTES = 24 * 1024
_GIT_HASH_PATH_CHUNK_COUNT = 512
_GIT_HASH_OUTPUT_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class _DockerCodingBindAuthority:
    session_id: str
    source: CodingProductSourceCopyAuthority | None
    workspace_baseline: WorkspaceRevisionObservation | None
    git: EphemeralGitBaseline | None
    git_transformed_baseline_paths: frozenset[str]


@dataclass(slots=True)
class _DockerCodingFinalizeState:
    snapshot: WorkspaceSnapshot | None
    runner_closed: bool = False
    # Copy-back finished; what remains is disposing of the container.
    output_committed: bool = False


class DockerWorkspaceTransferLimits(BaseModel):
    """Finite copy-in/copy-back limits for one coding container.

    Transfers spool to disk and reserve staging capacity from the files they
    measure, so these are ceilings, not reservations. A single file is held in
    memory while it is copied, which the staging capacity bounds.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    max_files: int = Field(default=100_000, ge=1, le=MAX_WORKSPACE_TRANSFER_FILES)
    max_file_bytes: int = Field(
        default=256 * 1024 * 1024,
        ge=1,
        le=MAX_WORKSPACE_TRANSFER_FILE_BYTES,
    )
    max_total_bytes: int = Field(
        default=4 * 1024 * 1024 * 1024,
        ge=1,
        le=MAX_WORKSPACE_TRANSFER_TOTAL_BYTES,
    )
    max_archive_bytes: int = Field(
        default=8 * 1024 * 1024 * 1024,
        ge=1024,
        le=MAX_WORKSPACE_TRANSFER_ARCHIVE_BYTES,
    )

    def manifest_limits(self) -> WorkspaceManifestLimits:
        """The bounds a command's workspace manifest is captured within."""

        return WorkspaceManifestLimits(
            max_paths=self.max_files,
            max_file_bytes=self.max_file_bytes,
            max_total_bytes=self.max_total_bytes,
        )


def _validate_immutable_inputs(
    inputs: Sequence[LocalImmutableInput],
    *,
    store: ImmutableInputStore | None,
    runtime_compatibility_fingerprint: str | None,
) -> tuple[LocalImmutableInput, ...]:
    if isinstance(inputs, str | bytes):
        raise TypeError("immutable_inputs must be a sequence of LocalImmutableInput values.")
    values = tuple(inputs)
    if len(values) > 32:
        raise ValueError("Docker coding supports at most 32 immutable inputs.")
    if any(type(value) is not LocalImmutableInput for value in values):
        raise TypeError("immutable_inputs must contain exact LocalImmutableInput values.")
    if store is not None and not isinstance(store, ImmutableInputStore):
        raise TypeError("immutable_input_store must be ImmutableInputStore or None.")
    if values and store is None:
        raise ValueError("immutable_input_store is required when immutable_inputs are configured.")
    if runtime_compatibility_fingerprint is not None and (
        type(runtime_compatibility_fingerprint) is not str
        or len(runtime_compatibility_fingerprint) != 71
        or not runtime_compatibility_fingerprint.startswith("sha256:")
        or any(
            character not in "0123456789abcdef"
            for character in runtime_compatibility_fingerprint.removeprefix("sha256:")
        )
    ):
        raise ValueError(
            "immutable_input_runtime_compatibility_fingerprint must be a lowercase SHA-256."
        )
    if values and runtime_compatibility_fingerprint is None:
        raise ValueError(
            "immutable_input_runtime_compatibility_fingerprint is required with immutable inputs."
        )
    for value in values:
        if value.projection.runtime_compatibility_fingerprint != runtime_compatibility_fingerprint:
            raise ValueError("Immutable input runtime compatibility identity does not match.")
        if store is not None and (
            store.root.is_relative_to(value.root) or value.root.is_relative_to(store.root)
        ):
            raise ValueError("Immutable input source and managed store must not overlap.")
    ordered = tuple(sorted(values, key=lambda value: value.projection.target_path))
    targets = tuple(value.projection.target_path for value in ordered)
    if len(targets) != len(set(targets)):
        raise ValueError("Immutable input target paths must be unique.")
    for index, target in enumerate(targets):
        if any(
            other.startswith(target.rstrip("/") + "/") or target.startswith(other.rstrip("/") + "/")
            for other in targets[index + 1 :]
        ):
            raise ValueError("Immutable input target paths must not overlap.")
    return ordered


def _immutable_input_attachment_id(
    request: EnvironmentFactoryRequest,
    source: LocalImmutableInput,
    *,
    allocation_id: str | None = None,
) -> str:
    return _immutable_input_attachment_id_from_owner(
        session_id=request.session_id,
        environment_name=request.environment_name,
        source=source,
        allocation_id=allocation_id or request.reconnect_metadata.get("allocation_id"),
    )


def _immutable_input_attachment_id_from_owner(
    *,
    session_id: str,
    environment_name: str,
    source: LocalImmutableInput,
    allocation_id: str | None = None,
) -> str:
    material = {
        "schema_version": 1,
        "session_id": session_id,
        "environment_name": environment_name,
        "projection_fingerprint": source.projection.fingerprint,
    }
    if allocation_id is not None:
        material["allocation_id"] = allocation_id
        material["schema_version"] = 2
    return (
        "docker:"
        + sha256(
            canonical_durable_json_bytes(material, "docker_immutable_input_attachment")
        ).hexdigest()
    )


def _docker_coding_container_name(
    request: EnvironmentFactoryRequest,
    *,
    configuration_fingerprint: str,
    allocation_id: str | None = None,
) -> str:
    if allocation_id is not None:
        return f"cayu-coding-{allocation_id}"
    material = {
        "schema_version": 1,
        "session_id": request.session_id,
        "environment_name": request.environment_name,
        "configuration_fingerprint": configuration_fingerprint,
    }
    return (
        "cayu-coding-"
        + sha256(canonical_durable_json_bytes(material, "docker_coding_container_name")).hexdigest()
    )


def _deferred_reserved_container_name(request: EnvironmentFactoryRequest) -> str:
    """Return the exact container name well-formed deferred metadata reserves.

    Every path that acts on the name (reconnect, use, disposal, discard,
    release) goes through this check, so metadata naming any other container is
    rejected before Docker sees it. The name must be exactly the reserved one:
    ``cayu-coding-<allocation id>`` when the metadata records an ``ealloc_``
    allocation ID, otherwise the name derived from this request's session and
    environment and the recorded configuration fingerprint. Configuration and
    image fingerprints are only checked for internal consistency here, so
    cleanup still reaches a container recorded before an image re-pin.
    """

    metadata = request.reconnect_metadata
    identity = {key: value for key, value in metadata.items() if key != "allocation_fingerprint"}
    container_name = identity.get("container_name")
    allocation_id = identity.get("allocation_id")
    configuration_fingerprint = identity.get("configuration_fingerprint")
    if allocation_id is not None:
        expected_name: str | None = (
            f"cayu-coding-{allocation_id}"
            if type(allocation_id) is str and _ALLOCATION_ID.fullmatch(allocation_id)
            else None
        )
    elif type(configuration_fingerprint) is str:
        expected_name = _docker_coding_container_name(
            request, configuration_fingerprint=configuration_fingerprint
        )
    else:
        expected_name = None
    well_formed = (
        identity.get("version") == 1
        and identity.get("kind") == _DEFERRED_RECONNECT_KIND
        and type(container_name) is str
        and container_name == expected_name
        and not container_name.startswith(_SPARE_NAME_PREFIX)
        and set(identity)
        <= {
            "version",
            "kind",
            "container_name",
            "configuration_fingerprint",
            "image_fingerprint",
            "toolchain_profile_fingerprint",
            "allocation_id",
        }
    )
    if not well_formed:
        raise ValueError("Deferred Docker release requires deferred allocation metadata.")
    try:
        expected = sha256(
            canonical_durable_json_bytes(identity, "docker_coding_deferred_reconnect")
        ).hexdigest()
    except (TypeError, ValueError):
        raise ValueError("Deferred Docker release metadata is malformed.") from None
    if metadata.get("allocation_fingerprint") != expected:
        raise ValueError("Deferred Docker release metadata is inconsistent.")
    return cast("str", container_name)


def _docker_allocation_identity(allocation: EnvironmentAllocationContext) -> str:
    return (
        "sha256:"
        + sha256(
            canonical_durable_json_bytes(
                allocation.intent.to_payload(),
                "docker_allocation_intent",
            )
        ).hexdigest()
    )


async def _release_immutable_input_attachments(
    store: ImmutableInputStore,
    attachments: tuple[ImmutableInputAttachment, ...],
) -> None:
    failures: list[BaseException] = []
    for attachment in attachments:
        try:
            await store.release(attachment.attachment_id)
        except BaseException as error:
            failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup(
            "Docker immutable input releases failed.",
            failures,
        )


class DockerCodingWorkspaceBinding(SyncBinding):
    """Sync a projected host tree, optionally with an ephemeral guest Git baseline.

    With ``git_baseline=False`` the guest needs no ``git`` executable: copy-in,
    copy-back, recovery and disposal are unchanged, but no Git evidence is
    captured and coding-product source-copy authority is unavailable.

    ``workspace_setup_commands`` run one at a time as shell commands in the
    workspace, as the workspace's user, after copy-in and after the Git
    baseline. Each may run for ``setup_command_timeout_s`` seconds; a failure
    fails the bind. They never run on copy-back. Coding-product source-copy
    authority refuses them, since they would change the admitted baseline.
    """

    def __init__(
        self,
        *,
        target_workspace: RunnerWorkspace,
        limits: DockerWorkspaceTransferLimits,
        source_copy_authority: CodingProductSourceCopyAuthority | None = None,
        immutable_input_store: ImmutableInputStore | None = None,
        immutable_input_attachments: Sequence[ImmutableInputAttachment] = (),
        path: str = "/workspace",
        git_baseline: bool = True,
        staging_capacity: SyncBindingStagingCapacity | None = None,
        workspace_repository: str | None = None,
        workspace_setup_commands: Sequence[str] = (),
        setup_command_timeout_s: int = DEFAULT_DOCKER_CODING_SETUP_COMMAND_TIMEOUT_SECONDS,
        copy_back_scope: SyncCopyBackScope = "changed",
    ) -> None:
        if type(git_baseline) is not bool:
            raise TypeError("git_baseline must be a bool.")
        owned_setup = validated_setup_commands(
            workspace_setup_commands, field_name="workspace_setup_commands"
        )
        self._setup_command_timeout_s = validate_setup_command_timeout(setup_command_timeout_s)
        if not isinstance(target_workspace, RunnerWorkspace):
            raise TypeError("Docker coding target_workspace must be a RunnerWorkspace.")
        if not isinstance(limits, DockerWorkspaceTransferLimits):
            raise TypeError("Docker coding limits must be DockerWorkspaceTransferLimits.")
        if source_copy_authority is not None and type(source_copy_authority) is not (
            CodingProductSourceCopyAuthority
        ):
            raise TypeError(
                "source_copy_authority must be CodingProductSourceCopyAuthority or None."
            )
        attachments = tuple(immutable_input_attachments)
        if any(type(value) is not ImmutableInputAttachment for value in attachments):
            raise TypeError(
                "immutable_input_attachments must contain exact ImmutableInputAttachment values."
            )
        if attachments and not isinstance(immutable_input_store, ImmutableInputStore):
            raise ValueError("immutable_input_store is required with immutable input attachments.")
        if source_copy_authority is not None and not git_baseline:
            raise ValueError(
                "Coding product source-copy authority requires the guest Git baseline."
            )
        if source_copy_authority is not None and owned_setup:
            raise ValueError(
                "Coding product source-copy authority can't be combined with "
                "workspace_setup_commands, which would change its admitted baseline."
            )
        expected_exclusions = frozenset(DOCKER_CODING_PROTECTED_DIRECTORY_NAMES)
        if not expected_exclusions.issubset(target_workspace.excluded_directory_names):
            raise ValueError(
                "Docker coding target workspace must exclude .cayu, .git, and .runtime."
            )
        self._docker_target = target_workspace
        self._git_baseline = git_baseline
        self._workspace_setup_commands = owned_setup
        self._workspace_repository = (
            None if workspace_repository is None else _source_name(workspace_repository)
        )
        self._source_copy_authority = source_copy_authority
        self._immutable_input_store = immutable_input_store
        self._immutable_input_attachments = attachments
        self._coding_authority_lock = threading.Lock()
        self._coding_authorities: dict[str, _DockerCodingBindAuthority] = {}
        self._coding_finalize_states: dict[str, _DockerCodingFinalizeState] = {}
        super().__init__(
            target_workspace=target_workspace,
            path=path,
            max_files=limits.max_files,
            max_file_bytes=limits.max_file_bytes,
            max_total_bytes=limits.max_total_bytes,
            max_archive_bytes=limits.max_archive_bytes,
            clean_target="always",
            sync_back="always",
            delete_missing=True,
            source_conflict_policy="require_revision",
            preserve_git_modes=True,
            staging_capacity=staging_capacity,
            copy_back_scope=copy_back_scope,
        )

    async def observe_revision(self, bound: BoundWorkspace) -> WorkspaceRevisionObservation:
        """Observe the bounded guest file tree, excluding protected runtime paths."""

        if type(bound) is not BoundWorkspace:
            raise TypeError("Workspace revision observation requires a BoundWorkspace.")
        if bound.workspace is not self._docker_target:
            raise ValueError("Docker coding observation requires its exact target workspace.")
        return await observe_deterministic_workspace(
            self._docker_target,
            observer=type(self).__name__,
            limits=WorkspaceRevisionObservationLimits(),
        )

    async def bind(
        self,
        workspace: Workspace | None,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BoundWorkspace:
        if not isinstance(workspace, LocalWorkspace):
            raise TypeError(
                "Docker coding requires a LocalWorkspace source so protected host paths "
                "can be excluded before traversal."
            )
        if not isinstance(runner, DockerRunner) or not self._docker_target.is_bound_to_runner(
            runner
        ):
            raise ValueError("Docker coding binding requires its exact DockerRunner.")
        protected_source = LocalWorkspace(
            workspace.root,
            workspace_id=workspace.id,
            excluded_directory_names=_merge_protected_directory_names(
                workspace.excluded_directory_names
            ),
            excluded_path_patterns=workspace.excluded_path_patterns,
        )
        if frozenset(self._docker_target.excluded_directory_names) != frozenset(
            protected_source.excluded_directory_names
        ) or frozenset(
            pattern.casefold() for pattern in self._docker_target.excluded_path_patterns
        ) != frozenset(pattern.casefold() for pattern in protected_source.excluded_path_patterns):
            raise ValueError("Docker coding source and target path projections must match exactly.")
        bound = await super().bind(
            protected_source,
            runner,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=environment_name,
            metadata=await metadata_with_workspace_origin(
                self._workspace_repository, protected_source, metadata
            ),
        )
        try:
            copied_workspace = bound.workspace
            if not isinstance(copied_workspace, RunnerWorkspace):
                raise RuntimeError("Docker coding binding lost its target workspace.")
            authority = self._source_copy_authority
            copied: WorkspaceRevisionObservation | None = None
            if authority is not None:
                if workspace.id != authority.source_workspace_id:
                    raise RuntimeError(
                        "Docker coding source workspace conflicts with product authority."
                    )
                copied = await observe_deterministic_workspace(
                    copied_workspace,
                    observer="cayu-coding-product-source",
                    limits=authority.observation_limits,
                )
                if (
                    copied.status is not WorkspaceRevisionObservationStatus.SUPPORTED
                    or copied.path_scope != "complete"
                    or copied.revision != authority.baseline_revision
                ):
                    raise RuntimeError(
                        "Docker coding copy-in conflicts with the admitted source revision."
                    )
            git_baseline: EphemeralGitBaseline | None = None
            if self._git_baseline:
                tree_bytes, tree_files = sync_bound_tree_size(bound.metadata)
                with environment_phase_step("git_baseline"):
                    await initialize_ephemeral_git_baseline(
                        runner, tree_bytes=tree_bytes, tree_files=tree_files
                    )
            with environment_phase_step(
                "workspace_setup_commands", when=bool(self._workspace_setup_commands)
            ):
                await run_setup_commands(
                    runner,
                    self._workspace_setup_commands,
                    label="Docker coding workspace setup command",
                    timeout_s=self._setup_command_timeout_s,
                )
            if self._git_baseline:
                # Read after setup, which may have amended the baseline.
                git_baseline = await ephemeral_git_baseline(runner)
                if self.sync_back != "never":
                    # Fail before the first model call, not after the session's
                    # work: copy-in already holds every source path Git ignores.
                    # Finalization checks again for paths the session creates.
                    await _require_no_publishable_ignored_paths(bound)
            transformed_baseline_paths = frozenset()
            if copied is not None:
                transformed = await _git_paths_with_transformed_bytes(
                    runner,
                    paths=_observable_file_paths(copied),
                )
                if transformed is None:
                    raise RuntimeError(
                        "Docker coding could not bind raw source bytes to its Git baseline."
                    )
                transformed_baseline_paths = transformed
            state_key = bound.state_key
            if state_key is None:
                raise RuntimeError("Docker coding binding lost its sync generation authority.")
            with self._coding_authority_lock:
                if state_key in self._coding_authorities:
                    raise RuntimeError("Docker coding generated duplicate bind authority.")
                self._coding_authorities[state_key] = _DockerCodingBindAuthority(
                    session_id=session_id,
                    source=authority,
                    workspace_baseline=copied,
                    git=git_baseline,
                    git_transformed_baseline_paths=transformed_baseline_paths,
                )
        except BaseException:
            self.abandon(bound)
            raise
        return bound

    def _completion_finalization_recovery_state(
        self,
        bound: BoundWorkspace,
    ) -> dict[str, Any] | None:
        sync_state = super()._completion_finalization_recovery_state(bound)
        if sync_state is None:  # pragma: no cover - SyncBinding is completion-critical.
            raise AssertionError("Docker coding recovery lost its sync state.")
        authority = self._bind_authority(bound)
        return copy_durable_json_object(
            {
                "version": 1,
                "kind": "docker_coding_sync_binding",
                "sync_binding": sync_state,
                "authority": {
                    "session_id": authority.session_id,
                    "source": (
                        None
                        if authority.source is None
                        else authority.source.model_dump(mode="json")
                    ),
                    "workspace_baseline": (
                        None
                        if authority.workspace_baseline is None
                        else authority.workspace_baseline.model_dump(mode="json")
                    ),
                    "git": (
                        None
                        if authority.git is None
                        else {
                            "head_revision": authority.git.head_revision,
                            "staged_entries_sha256": authority.git.staged_entries_sha256,
                            "tracked_flags_sha256": authority.git.tracked_flags_sha256,
                            "configuration_sha256": authority.git.configuration_sha256,
                        }
                    ),
                    "git_transformed_baseline_paths": sorted(
                        authority.git_transformed_baseline_paths
                    ),
                },
            },
            "Docker coding completion finalization recovery state",
        )

    async def _recover_completion_finalization(
        self,
        workspace: Workspace | None,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None,
        environment_name: str | None,
        recovery_state: dict[str, Any],
    ) -> BoundWorkspace:
        if not isinstance(workspace, LocalWorkspace):
            raise TypeError("Docker coding recovery requires a LocalWorkspace source.")
        if not isinstance(runner, DockerRunner) or not self._docker_target.is_bound_to_runner(
            runner
        ):
            raise ValueError("Docker coding recovery requires its exact DockerRunner.")
        protected_source = LocalWorkspace(
            workspace.root,
            workspace_id=workspace.id,
            excluded_directory_names=_merge_protected_directory_names(
                workspace.excluded_directory_names
            ),
            excluded_path_patterns=workspace.excluded_path_patterns,
        )
        if frozenset(self._docker_target.excluded_directory_names) != frozenset(
            protected_source.excluded_directory_names
        ) or frozenset(
            pattern.casefold() for pattern in self._docker_target.excluded_path_patterns
        ) != frozenset(pattern.casefold() for pattern in protected_source.excluded_path_patterns):
            raise ValueError("Docker coding recovery path projections changed.")

        state = copy_durable_json_object(
            recovery_state,
            "Docker coding completion finalization recovery state",
        )
        if state.get("version") != 1 or state.get("kind") != "docker_coding_sync_binding":
            raise ValueError("Docker coding recovery state has an unsupported format.")
        raw_sync_state = state.get("sync_binding")
        raw_authority = state.get("authority")
        if type(raw_sync_state) is not dict or type(raw_authority) is not dict:
            raise ValueError("Docker coding recovery state is incomplete.")
        sync_state = copy_durable_json_object(raw_sync_state, "Docker coding sync state")
        authority_state = copy_durable_json_object(
            raw_authority,
            "Docker coding bind authority",
        )
        if set(authority_state) != {
            "session_id",
            "source",
            "workspace_baseline",
            "git",
            "git_transformed_baseline_paths",
        }:
            raise ValueError("Docker coding bind authority has unsupported fields.")
        recovered_session_id = require_durable_clean_nonblank(
            cast("str", authority_state.get("session_id")),
            "Docker coding recovery session id",
        )
        if recovered_session_id != session_id:
            raise RuntimeError("Docker coding recovery authority belongs to another session.")
        raw_source = authority_state.get("source")
        source = (
            None
            if raw_source is None
            else CodingProductSourceCopyAuthority.model_validate(raw_source)
        )
        if source != self._source_copy_authority:
            raise RuntimeError("Docker coding source-copy authority changed during recovery.")
        raw_workspace_baseline = authority_state.get("workspace_baseline")
        workspace_baseline = (
            None
            if raw_workspace_baseline is None
            else WorkspaceRevisionObservation.model_validate(raw_workspace_baseline)
        )
        if (source is None) != (workspace_baseline is None):
            raise ValueError("Docker coding recovery source authority is incomplete.")
        if workspace_baseline is not None:
            if source is None:  # pragma: no cover - paired authority checked above.
                raise AssertionError("Docker coding recovery source authority disappeared.")
            if (
                workspace_baseline.status is not WorkspaceRevisionObservationStatus.SUPPORTED
                or workspace_baseline.path_scope != "complete"
                or workspace_baseline.revision != source.baseline_revision
                or workspace_baseline.identity.workspace_id != self._docker_target.id
            ):
                raise RuntimeError("Docker coding recovery baseline conflicts with its authority.")
        raw_git = authority_state.get("git")
        git: EphemeralGitBaseline | None = None
        if not self._git_baseline:
            if raw_git is not None:
                raise ValueError("Docker coding recovery has Git authority without a baseline.")
        elif type(raw_git) is not dict or set(raw_git) != {
            "head_revision",
            "staged_entries_sha256",
            "tracked_flags_sha256",
            "configuration_sha256",
        }:
            raise ValueError("Docker coding recovery Git authority is malformed.")
        else:
            git = EphemeralGitBaseline(
                head_revision=require_durable_clean_nonblank(
                    raw_git.get("head_revision"),
                    "Docker coding recovery Git head",
                ),
                staged_entries_sha256=require_durable_clean_nonblank(
                    raw_git.get("staged_entries_sha256"),
                    "Docker coding recovery staged-entry identity",
                ),
                tracked_flags_sha256=require_durable_clean_nonblank(
                    raw_git.get("tracked_flags_sha256"),
                    "Docker coding recovery tracked-flag identity",
                ),
                configuration_sha256=require_durable_clean_nonblank(
                    raw_git.get("configuration_sha256"),
                    "Docker coding recovery Git configuration identity",
                ),
            )
        raw_transformed_paths = authority_state.get("git_transformed_baseline_paths")
        if type(raw_transformed_paths) is not list or len(raw_transformed_paths) > self.max_files:
            raise ValueError("Docker coding transformed-path authority must be bounded.")
        transformed_paths = tuple(
            require_durable_clean_nonblank(path, "Docker coding transformed path")
            for path in raw_transformed_paths
        )
        if tuple(sorted(set(transformed_paths))) != transformed_paths:
            raise ValueError("Docker coding transformed paths must be sorted and unique.")
        baseline_paths = (
            frozenset()
            if workspace_baseline is None
            else frozenset(entry.path for entry in workspace_baseline.paths)
        )
        if not set(transformed_paths).issubset(baseline_paths):
            raise ValueError("Docker coding transformed paths exceed the recovered baseline.")
        recovered_authority = _DockerCodingBindAuthority(
            session_id=session_id,
            source=source,
            workspace_baseline=workspace_baseline,
            git=git,
            git_transformed_baseline_paths=frozenset(transformed_paths),
        )

        bound: BoundWorkspace | None = None
        try:
            bound = await super()._recover_completion_finalization(
                protected_source,
                runner,
                session_id=session_id,
                agent_name=agent_name,
                environment_name=environment_name,
                recovery_state=sync_state,
            )
            state_key = bound.state_key
            if state_key is None:
                raise RuntimeError("Docker coding recovery lost its sync generation.")
            with self._coding_authority_lock:
                existing = self._coding_authorities.get(state_key)
                if existing is not None and existing != recovered_authority:
                    raise RuntimeError("Docker coding recovery authority changed.")
                self._coding_authorities[state_key] = recovered_authority
            return bound
        except BaseException:
            if bound is not None:
                with self._coding_authority_lock:
                    retained = self._coding_authorities.get(bound.state_key or "")
                if retained is None:
                    self.abandon(bound)
            raise

    async def finalize(
        self,
        bound: BoundWorkspace,
        *,
        outcome: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkspaceSnapshot | None:
        state_key = bound.state_key
        if state_key is None:
            raise RuntimeError("Docker coding finalization lost its sync generation.")
        with self._coding_authority_lock:
            cleanup_state = self._coding_finalize_states.get(state_key)
        runner = bound.runner
        if not isinstance(runner, DockerRunner) or not self._docker_target.is_bound_to_runner(
            runner
        ):
            raise ValueError("Docker coding cleanup requires its exact DockerRunner.")
        if cleanup_state is None:
            authority = self._bind_authority(bound)
            self._defer_finalize_release(bound)
            if runner.is_closed and runner.container_removed:
                # Timeout/cancellation can destroy the target before copy-back.
                # Fail this publication attempt, but retain a disposal-only retry
                # so the runtime can retire cleanup after persisting the failure.
                # A retry must never fabricate a source publication snapshot.
                with self._coding_authority_lock:
                    self._coding_finalize_states[state_key] = _DockerCodingFinalizeState(
                        snapshot=None,
                    )
                raise RuntimeError("Docker coding workspace was removed before source publication.")
            final_git_evidence = (
                None
                if authority.source is None
                else await _capture_final_git_evidence(bound, authority)
            )
            # Ignored scratch is valid when this outcome does not publish source.
            # Keep the decision identical to SyncBinding copy-back. Without a
            # guest Git baseline nothing is Git-ignored, so nothing can hide.
            if self._git_baseline and _should_sync_back(self.sync_back, outcome):
                await _require_no_publishable_ignored_paths(bound)
            snapshot = await super().finalize(bound, outcome=outcome, metadata=metadata)
            final_snapshot = (
                snapshot
                if snapshot is None or final_git_evidence is None
                else replace(
                    snapshot,
                    metadata={**snapshot.metadata, "final_git_evidence": final_git_evidence},
                )
            )
            cleanup_state = _DockerCodingFinalizeState(
                snapshot=final_snapshot,
                # Nothing was published when this outcome does not copy back.
                output_committed=_should_sync_back(self.sync_back, outcome),
            )
            with self._coding_authority_lock:
                existing = self._coding_finalize_states.setdefault(
                    state_key,
                    cleanup_state,
                )
            if existing is not cleanup_state:  # pragma: no cover - finalize is generation-owned
                raise RuntimeError("Docker coding finalization raced its owner.")
        try:
            return await self._dispose_finalized(bound, runner, state_key, cleanup_state)
        except Exception as exc:
            if cleanup_state.output_committed and binding_finalize_status(exc) is None:
                # Copy-back already committed. Report the failure as disposal so
                # the session outcome does not claim the output was lost.
                record_binding_finalize_failures(
                    exc,
                    (BindingFinalizeFailure(phase="managed_resource_cleanup", error=exc),),
                    workspace_output_committed=True,
                )
            raise

    async def _copy_back_while_bound(
        self, bound: BoundWorkspace, *, outcome: str = "completed"
    ) -> WorkspaceSnapshot | None:
        # The copy-back half of finalize: the container stays up.
        state_key = bound.state_key
        if state_key is None:
            raise RuntimeError("Docker coding copy-back lost its sync generation.")
        with self._coding_authority_lock:
            finalizing = state_key in self._coding_finalize_states
        runner = bound.runner
        if (
            finalizing
            or not isinstance(runner, DockerRunner)
            or runner.is_closed
            or not self._docker_target.is_bound_to_runner(runner)
        ):
            raise RuntimeError("Docker coding copy-back requires its live, unfinalized container.")
        if self._git_baseline and _should_sync_back(self.sync_back, outcome):
            await _require_no_publishable_ignored_paths(bound)
        return await super()._copy_back_while_bound(bound, outcome=outcome)

    async def _dispose_finalized(
        self,
        bound: BoundWorkspace,
        runner: DockerRunner,
        state_key: str,
        cleanup_state: _DockerCodingFinalizeState,
    ) -> WorkspaceSnapshot | None:
        # A retry must prove the same source/target generation before disposing
        # its runner; a state-key match alone is not cleanup authority.
        if not super()._requires_mutation_quiescence(bound):
            raise RuntimeError("Docker coding cleanup lost its sync ownership.")
        await checkpoint_finalization_disposal(
            {
                "version": 1,
                "kind": "docker_coding_disposal",
                "container_id": runner.container_id,
                "attachment_ids": [
                    attachment.attachment_id for attachment in self._immutable_input_attachments
                ],
            }
        )
        store = self._immutable_input_store
        if not cleanup_state.runner_closed:
            container_id = runner.container_id
            if container_id is None:  # pragma: no cover - strict runner invariant
                raise AssertionError("Docker coding cleanup lost its container id.")
            if self._immutable_input_attachments:
                if store is None:  # pragma: no cover - constructor invariant
                    raise AssertionError("Docker immutable input cleanup lost its store.")
                await store.mark_container_closing(
                    self._immutable_input_attachments,
                    container_id=container_id,
                )
            await runner.close()
            with self._coding_authority_lock:
                retained_state = self._coding_finalize_states.get(state_key)
                if retained_state is not cleanup_state:
                    raise RuntimeError("Docker coding cleanup lost its retry state.")
                cleanup_state.runner_closed = True
        if self._immutable_input_attachments:
            if store is None:  # pragma: no cover - constructor invariant
                raise AssertionError("Docker immutable input cleanup lost its store.")
            await _release_immutable_input_attachments(
                store,
                self._immutable_input_attachments,
            )
        if not super().abandon(bound):  # pragma: no cover - SyncBinding contract
            raise RuntimeError("Docker coding cleanup retained sync ownership.")
        with self._coding_authority_lock:
            self._coding_finalize_states.pop(state_key, None)
        self._discard_bind_authority(bound)
        return cleanup_state.snapshot

    def _completion_requires_successful_finalization(self, bound: BoundWorkspace) -> bool:
        # The fixed target's container is owned by this binding even when there
        # is no source publication. Use the runtime's durable finalization path
        # so a failed close retains a fenced, recoverable cleanup obligation.
        super()._completion_requires_successful_finalization(bound)
        return True

    def abandon(self, bound: BoundWorkspace) -> bool:
        state_key = bound.state_key
        if state_key is not None:
            with self._coding_authority_lock:
                if state_key in self._coding_finalize_states:
                    return False
        abandoned = super().abandon(bound)
        if abandoned:
            self._discard_bind_authority(bound)
        return abandoned

    def _bind_authority(self, bound: BoundWorkspace) -> _DockerCodingBindAuthority:
        state_key = bound.state_key
        if state_key is None:
            raise RuntimeError("Docker coding finalization lost its bind generation.")
        with self._coding_authority_lock:
            authority = self._coding_authorities.get(state_key)
        if authority is None:
            raise RuntimeError("Docker coding finalization lost its admitted authority.")
        return authority

    def _discard_bind_authority(self, bound: BoundWorkspace) -> None:
        state_key = bound.state_key
        if state_key is None:
            return
        with self._coding_authority_lock:
            self._coding_authorities.pop(state_key, None)


class DockerCodingEnvironmentFactory(EnvironmentFactory):
    """Create exact, non-networked Docker environments for explicitly trusted code.

    ``git_baseline=False`` drops the ephemeral guest Git baseline, so the image
    needs no ``git``. Use it for sandboxes that only sync files in and out; keep
    the default for coding products that publish Git changes.

    ``workspace_setup_commands`` run in the container as shell commands, one
    at a time, in ``/workspace`` as the workspace's user, after copy-in and
    after the Git baseline, so they can adjust the tree or the baseline commit
    before the agent starts. Each may run for ``setup_command_timeout_s``
    seconds (default 600). A nonzero exit or a timeout fails the binding with a
    masked tail of the command's output, and the allocation is discarded like
    any other failed binding. They never run on copy-back. They are part of the
    execution profile, so changing them changes the profile; the timeout is
    operational and is not. The container has no network, so they can't
    download anything, and whatever they write under ``/workspace`` is copied
    back like any other change. Coding products, which admit the copied tree as
    their baseline, refuse them.

    ``command_cleanup`` selects what a command timeout or cancellation stops.
    The default ``"sandbox"`` always removes the container. ``"command_or_sandbox"``
    kills the command's process tree and keeps the container and its workspace
    once Cayu verifies, from outside the command's user, that the tree exited;
    it removes the container whenever that cannot be verified. That stop applies
    only to commands without a durable receipt: ``run_command`` and ``run_check``
    inside an app's tool call have one, so their timeout or cancellation always
    removes the container.

    ``toolchain_profile`` is a ``DockerCodingToolchainProfile``, or a neutral
    ``CodingToolchainProfile`` together with ``image_identity`` (and
    ``platform_architecture`` unless the profile names one, optional
    ``restrictions`` and Docker-only ``extra_admission_probes``). With a neutral
    profile the factory builds the Docker profile itself with
    ``DockerCodingToolchainProfile.from_toolchain`` and verifies it exactly as a
    Docker-typed one, while its runners report the neutral profile's fingerprint
    so that tools holding that same neutral profile admit them.

    ``cancel_timeout_s`` bounds how long one command cleanup or container
    removal waits for Docker, as ``DockerRunner(cancel_timeout_s=...)`` does;
    ``None`` means 30 seconds (``DEFAULT_DOCKER_CODING_CANCEL_TIMEOUT_SECONDS``),
    longer than a standalone runner's five seconds. When it expires the
    removal keeps running in the background, but a session's final container
    close fails its workspace finalization and the session ends ``failed`` with
    a retained cleanup obligation; when copy-back had already finished, the
    session reports ``workspace_output_committed: true``. Raise it on hosts where ``docker rm -f`` can
    be slow, such as heavily loaded machines. It is operational and stays out
    of the factory's configuration fingerprint, so raising it does not strand
    sessions that are waiting to retry their cleanup.

    ``workspace_repository`` names the workspace source (registered with
    ``CayuApp.register_workspace_source``) that ``source_workspace`` is a Git
    checkout of. Each session then records the commit the checkout was at when
    it copied in, and whether it had uncommitted changes, so
    ``cayu eval add-session`` can start the case at that commit. A factory
    re-sourced with ``with_source_workspace`` doesn't carry it.
    """

    source_workspace: LocalWorkspace

    @property
    def secret_resolution_scope(self) -> Literal["static"]:
        """Every native Docker coding result is credential-free."""

        return "static"

    def __init__(
        self,
        *,
        source_workspace: LocalWorkspace,
        toolchain_profile: CodingToolchainProfile,
        image_identity: DockerImageIdentity | None = None,
        platform_architecture: Literal["amd64", "arm64"] | None = None,
        restrictions: DockerWorkloadRestrictions | None = None,
        extra_admission_probes: Sequence[CodingAdmissionProbe] = (),
        artifact_store: ArtifactStore | None = None,
        transfer_limits: DockerWorkspaceTransferLimits | None = None,
        runtime: str | None = None,
        seccomp_profile: str | None = None,
        docker_path: str | None = None,
        immutable_inputs: Sequence[LocalImmutableInput] = (),
        immutable_input_store: ImmutableInputStore | None = None,
        immutable_input_runtime_compatibility_fingerprint: str | None = None,
        git_baseline: bool = True,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope: KnowledgeAccessScope | None = None,
        deferred: bool = False,
        warm_spares: int = 0,
        command_cleanup: Literal["command_or_sandbox", "sandbox"] = "sandbox",
        cancel_timeout_s: float | None = None,
        staging_capacity: SyncBindingStagingCapacity | None = None,
        workspace_repository: str | None = None,
        workspace_setup_commands: Sequence[str] = (),
        setup_command_timeout_s: int = DEFAULT_DOCKER_CODING_SETUP_COMMAND_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(source_workspace, LocalWorkspace):
            raise TypeError("source_workspace must be LocalWorkspace.")
        if staging_capacity is not None and not isinstance(
            staging_capacity, SyncBindingStagingCapacity
        ):
            raise TypeError("staging_capacity must be a SyncBindingStagingCapacity or None.")
        if type(command_cleanup) is not str or command_cleanup not in {
            "command_or_sandbox",
            "sandbox",
        }:
            raise ValueError("command_cleanup must be 'command_or_sandbox' or 'sandbox'.")
        if type(git_baseline) is not bool:
            raise TypeError("git_baseline must be a bool.")
        if type(deferred) is not bool:
            raise TypeError("deferred must be a bool.")
        if type(warm_spares) is not int or warm_spares < 0:
            raise ValueError("warm_spares must be a non-negative integer.")
        if warm_spares and not deferred:
            raise ValueError(
                "warm_spares requires deferred=True: an eager allocation's container must "
                "carry its allocation identity from creation."
            )
        if deferred and immutable_inputs:
            raise ValueError(
                "deferred=True cannot be combined with immutable_inputs: immutable inputs are "
                "attached and mounted when an allocation is created, before a deferred "
                "container exists. Use deferred=False for factories with immutable inputs."
            )
        owned_profile = owned_coding_toolchain_profile(toolchain_profile)
        if type(owned_profile) is DockerCodingToolchainProfile:
            if (
                image_identity is not None
                or platform_architecture is not None
                or restrictions is not None
                or extra_admission_probes
            ):
                raise ValueError(
                    "A DockerCodingToolchainProfile already fixes its image, architecture, "
                    "restrictions and probes; pass them only with a neutral CodingToolchainProfile."
                )
            docker_profile = owned_profile
        else:
            if image_identity is None:
                raise ValueError(
                    "A neutral CodingToolchainProfile needs image_identity to run on Docker."
                )
            docker_profile = DockerCodingToolchainProfile.from_toolchain(
                owned_profile,
                image_identity=image_identity,
                platform_architecture=platform_architecture,
                restrictions=restrictions,
                extra_admission_probes=tuple(extra_admission_probes),
            )
        # Reuse the concrete environment's validation before any allocation.
        validated = Environment(
            EnvironmentSpec(name="coding"),
            artifact_store=artifact_store,
            knowledge_store=knowledge_store,
            knowledge_access_scope=knowledge_access_scope,
        )
        self._artifact_store = validated.artifact_store
        self._knowledge_store = validated.knowledge_store
        self._knowledge_access_scope = validated.knowledge_access_scope
        if transfer_limits is not None and not isinstance(
            transfer_limits, DockerWorkspaceTransferLimits
        ):
            raise TypeError("transfer_limits must be DockerWorkspaceTransferLimits or None.")
        self.source_workspace = source_workspace
        #: The registered workspace source ``source_workspace`` is a Git checkout of, if any.
        #: Evidence only, so it stays out of the configuration fingerprint.
        self.workspace_repository = (
            None if workspace_repository is None else _source_name(workspace_repository)
        )
        #: The Docker profile this factory verifies, built here from a neutral profile.
        self.toolchain_profile = docker_profile
        #: The profile tools must hold to admit this factory's runners.
        self.coding_toolchain_profile = owned_profile
        self._evidence_toolchain_fingerprint = owned_profile.fingerprint
        self.restrictions = self.toolchain_profile.restrictions
        self.image_identity = self.toolchain_profile.image_identity
        self.git_baseline = git_baseline
        self.workspace_setup_commands = validated_setup_commands(
            workspace_setup_commands, field_name="workspace_setup_commands"
        )
        # Operational, so it stays out of the configuration fingerprint.
        self.setup_command_timeout_s = validate_setup_command_timeout(setup_command_timeout_s)
        self.deferred = deferred
        self.warm_spares = warm_spares
        self.command_cleanup: Literal["command_or_sandbox", "sandbox"] = command_cleanup
        self.cancel_timeout_s = validate_cancel_timeout(
            DEFAULT_DOCKER_CODING_CANCEL_TIMEOUT_SECONDS
            if cancel_timeout_s is None
            else cancel_timeout_s
        )
        runtime_executables = (
            _DOCKER_CODING_RUNTIME_EXECUTABLES
            if git_baseline
            else tuple(name for name in _DOCKER_CODING_RUNTIME_EXECUTABLES if name != "git")
        )
        self.required_executables = tuple(
            sorted(
                {
                    *self.toolchain_profile.required_executables,
                    *runtime_executables,
                }
            )
        )
        self.transfer_limits = transfer_limits or DockerWorkspaceTransferLimits()
        # Process-local, so it stays out of the configuration fingerprint.
        self.staging_capacity = staging_capacity
        self.runtime = runtime
        self.seccomp_profile = validate_docker_seccomp_profile(seccomp_profile)
        self.docker_path = docker_path
        self._seccomp_sha256 = _read_seccomp_sha256(seccomp_profile)
        self.immutable_inputs = _validate_immutable_inputs(
            immutable_inputs,
            store=immutable_input_store,
            runtime_compatibility_fingerprint=(immutable_input_runtime_compatibility_fingerprint),
        )
        self.immutable_input_store = immutable_input_store
        self.immutable_input_runtime_compatibility_fingerprint = (
            immutable_input_runtime_compatibility_fingerprint
        )
        self._configuration_fingerprint = _docker_coding_configuration_fingerprint(
            image_identity=self.image_identity,
            restrictions=self.restrictions,
            artifact_store_fingerprint=(
                None
                if self._artifact_store is None
                else "sha256:" + sha256(self._artifact_store.id.encode("utf-8")).hexdigest()
            ),
            required_executables=self.required_executables,
            transfer_limits=self.transfer_limits,
            runtime=self.runtime,
            seccomp_sha256=self._seccomp_sha256,
            toolchain_profile_fingerprint=self.toolchain_profile.fingerprint,
            evidence_toolchain_profile_fingerprint=(
                None if owned_profile is docker_profile else self._evidence_toolchain_fingerprint
            ),
            source_excluded_directory_names=self.source_workspace.excluded_directory_names,
            source_excluded_path_patterns=self.source_workspace.excluded_path_patterns,
            immutable_input_projection_fingerprints=tuple(
                item.projection.fingerprint for item in self.immutable_inputs
            ),
            immutable_input_runtime_compatibility_fingerprint=(
                self.immutable_input_runtime_compatibility_fingerprint
            ),
            git_baseline=git_baseline,
            deferred=deferred,
            command_cleanup=command_cleanup,
            workspace_setup_commands=self.workspace_setup_commands,
        )
        self._profile_identity = ExecutionProfileBehaviorIdentity(
            name="cayu.docker_coding_environment",
            behavior_version="15",
            implementation_version=self._configuration_fingerprint,
        )
        self._execution_environment_authority = ExecutionEnvironmentAuthority(
            identity=f"docker_coding_{uuid4().hex}",
            profile_identity=self._configuration_fingerprint,
        )
        self._warm_pool: WarmSparePool[_DockerWarmSpare] | None = (
            WarmSparePool(
                _DockerWarmSpareBackend(self),
                size=warm_spares,
                name_prefix=_DockerWarmSpareBackend.owner_prefix(),
            )
            if warm_spares
            else None
        )
        # Everything but the source, for with_source_workspace: the values this
        # factory owns, so a caller changing what it passed changes neither.
        self._source_independent_arguments: dict[str, Any] = {
            "toolchain_profile": owned_profile,
            "image_identity": image_identity,
            "platform_architecture": platform_architecture,
            "restrictions": restrictions,
            "extra_admission_probes": tuple(extra_admission_probes),
            "artifact_store": self._artifact_store,
            "transfer_limits": self.transfer_limits,
            "runtime": self.runtime,
            "seccomp_profile": self.seccomp_profile,
            "docker_path": self.docker_path,
            "immutable_inputs": self.immutable_inputs,
            "immutable_input_store": self.immutable_input_store,
            "immutable_input_runtime_compatibility_fingerprint": (
                self.immutable_input_runtime_compatibility_fingerprint
            ),
            "git_baseline": self.git_baseline,
            "workspace_setup_commands": self.workspace_setup_commands,
            "setup_command_timeout_s": self.setup_command_timeout_s,
            "knowledge_store": self._knowledge_store,
            "knowledge_access_scope": self._knowledge_access_scope,
            "deferred": self.deferred,
            "warm_spares": self.warm_spares,
            "command_cleanup": self.command_cleanup,
            "cancel_timeout_s": self.cancel_timeout_s,
            "staging_capacity": self.staging_capacity,
        }

    def with_source_workspace(
        self, source_workspace: LocalWorkspace
    ) -> DockerCodingEnvironmentFactory | None:
        """Return this factory's configuration over ``source_workspace``.

        The source must exclude what this factory's source excludes, since the
        exclusions are part of the configuration fingerprint. The new factory
        keeps no warm spares: it serves the sessions of one checkout. A
        subclass gets ``None`` unless it overrides this, since this factory
        can't rebuild a subclass's own configuration.
        """

        if not isinstance(source_workspace, LocalWorkspace):
            raise TypeError("source_workspace must be LocalWorkspace.")
        if type(self) is not DockerCodingEnvironmentFactory:
            return None
        if (
            source_workspace.excluded_directory_names
            != self.source_workspace.excluded_directory_names
            or source_workspace.excluded_path_patterns
            != self.source_workspace.excluded_path_patterns
        ):
            raise ValueError(
                "source_workspace must exclude the same paths as the factory's own source."
            )
        arguments = dict(self._source_independent_arguments)
        arguments["warm_spares"] = 0
        factory = DockerCodingEnvironmentFactory(source_workspace=source_workspace, **arguments)
        if factory.execution_profile_identity != self.execution_profile_identity:
            raise ValueError(
                "The factory's configuration changed since it was created, so a factory "
                "rebuilt over another source would behave differently."
            )
        return factory

    @property
    def deferred_materialization(self) -> bool:
        """Whether sessions create their container on first runner use."""

        return self.deferred

    async def release_deferred_materialization(self, request: EnvironmentFactoryRequest) -> bool:
        """Remove the container a crashed run created under this allocation's name."""

        if not isinstance(request, EnvironmentFactoryRequest):
            raise TypeError("Deferred release requires EnvironmentFactoryRequest.")
        if not self.deferred or request.operation is not EnvironmentFactoryOperation.RECONNECT:
            return False
        # Shape only, like is_allocation_disposed: an image re-pin since the
        # crash must not strand the old container or fail recovery.
        container_name = _deferred_reserved_container_name(request)
        async with self._allocation_lock(request):
            existing = await DockerRunner.resolve_container_id(
                container_name, docker_path=self.docker_path
            )
            if existing is None:
                return False
            await self._remove_named_container(container_name)
            return True

    @property
    def warm_spare_pool(self) -> WarmSparePool[Any] | None:
        """The warm spare pool behind ``warm_spares``, or ``None`` without one."""

        return self._warm_pool

    async def release_idle_resources(self) -> None:
        """Remove idle warm spares; the next materialization refills the pool."""

        if self._warm_pool is not None:
            await self._warm_pool.release_idle()

    async def close_idle_resources(self) -> None:
        """Close the warm spare pool at shutdown; later sessions start cold."""

        if self._warm_pool is not None:
            await self._warm_pool.close()

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return self._profile_identity

    @property
    def configured_artifact_store(self) -> ArtifactStore | None:
        """Host-side store shared by results; its lifetime belongs to the application."""

        return self._artifact_store

    @property
    def configured_knowledge_store(self) -> KnowledgeStore | None:
        """The knowledge store every environment carries, for the knowledge tools."""

        return self._knowledge_store

    @property
    def configured_knowledge_access_scope(self) -> KnowledgeAccessScope | None:
        """A copy of the access scope that goes with ``configured_knowledge_store``."""

        from cayu.knowledge.scopes import copy_knowledge_access_scope

        scope = self._knowledge_access_scope
        return None if scope is None else copy_knowledge_access_scope(scope)

    def execution_environment_authority(self) -> ExecutionEnvironmentAuthority:
        """Return the exact authority every runner from this factory preserves."""

        return self._execution_environment_authority

    @property
    def immutable_input_capability(self) -> ImmutableInputAdapterCapability:
        """Describe the concrete read-only projection mechanism used by this factory."""

        return docker_immutable_input_capability()

    def construction_admission_candidate(self) -> ExecutionAdmissionCandidate:
        return self._configured_candidate()

    def execution_admission_candidate(
        self,
        request: EnvironmentFactoryRequest,
    ) -> ExecutionAdmissionCandidate:
        if not isinstance(request, EnvironmentFactoryRequest):
            raise TypeError("Docker coding admission requires EnvironmentFactoryRequest.")
        self._validate_request(request)
        return self._configured_candidate(request.execution_requirements)

    async def observe_command_receipt(self, identity: dict[str, Any], receipt: dict[str, Any]):
        """Read authenticated command evidence without allocating or attaching."""
        from cayu.runners._docker_command_receipt import descriptor

        owned = descriptor(receipt)
        observer = DockerRunner(
            owned["container_id"], _container_id=owned["container_id"], docker_path=self.docker_path
        )
        return await observer.observe_command_receipt(identity, owned)

    def create_workspace_binding(
        self,
        request: EnvironmentFactoryRequest,
        *,
        target_workspace: RunnerWorkspace,
        immutable_input_attachments: Sequence[ImmutableInputAttachment] = (),
    ) -> DockerCodingWorkspaceBinding:
        """Construct the exact request-bound publication seam for an admitted runner."""

        self._validate_request(request)
        source_copy_authority = source_copy_authority_from_metadata(request.metadata)
        if (
            source_copy_authority is not None
            and source_copy_authority.source_workspace_id != self.source_workspace.id
        ):
            raise RuntimeError(
                "Docker coding source-copy authority names another source workspace."
            )
        return DockerCodingWorkspaceBinding(
            target_workspace=target_workspace,
            limits=self.transfer_limits,
            source_copy_authority=source_copy_authority,
            immutable_input_store=self.immutable_input_store,
            immutable_input_attachments=immutable_input_attachments,
            git_baseline=self.git_baseline,
            staging_capacity=self.staging_capacity,
            workspace_repository=self.workspace_repository,
            workspace_setup_commands=self.workspace_setup_commands,
            setup_command_timeout_s=self.setup_command_timeout_s,
        )

    def allocation_scope(
        self,
        request: EnvironmentFactoryRequest,
    ) -> EnvironmentAllocationScope | None:
        self._validate_request(request)
        if request.operation is not EnvironmentFactoryOperation.CREATE:
            return None
        return EnvironmentAllocationScope(
            provider="docker",
            adapter_generation="cayu.docker_coding.v12",
        )

    @asynccontextmanager
    async def _allocation_lock(self, request: EnvironmentFactoryRequest) -> AsyncIterator[None]:
        # The immutable store is shared across reconstructed factories/processes.
        # Serialize admission, Docker's name-based create, publication and disposal.
        root = (
            self.immutable_input_store.root
            if self.immutable_input_store is not None
            else self.source_workspace.root
        )
        while True:
            lock = cooperative_path_lock(
                root,
                _docker_coding_container_name(
                    request,
                    configuration_fingerprint=self._configuration_fingerprint,
                ),
                lock_directory_name="cayu-docker-allocation-locks",
                blocking=False,
                remove_on_release=True,
            )
            try:
                lock.__enter__()
                break
            except BlockingIOError:
                # Contended locks must not occupy executor threads needed by the
                # active owner's immutable materialization and checkpoint writes.
                await asyncio.sleep(0.01)
        try:
            yield
        finally:
            lock.__exit__(None, None, None)

    async def create_recoverable(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> EnvironmentFactoryResult:
        self._validate_request(request)
        async with self._allocation_lock(request):
            return await self._create_recoverable(request, allocation)

    async def _create_recoverable(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> EnvironmentFactoryResult:
        self._validate_request(request)
        if not isinstance(allocation, EnvironmentAllocationContext):
            raise TypeError("Recoverable Docker coding requires an allocation context.")
        if request.operation is not EnvironmentFactoryOperation.CREATE:
            raise ValueError("Recoverable Docker coding only accepts create operations.")
        intent = allocation.intent
        if (
            intent.session_id != request.session_id
            or intent.environment_name != request.environment_name
            or intent.provider != "docker"
            or intent.adapter_generation != "cayu.docker_coding.v12"
        ):
            raise ValueError("Docker allocation authority conflicts with its request or adapter.")
        expected_name = _docker_coding_container_name(
            request,
            configuration_fingerprint=self._configuration_fingerprint,
            allocation_id=allocation.intent.allocation_id,
        )
        expected_metadata = self._allocation_provider_metadata(expected_name)
        if allocation.state is EnvironmentAllocationState.UNPREPARED:
            await allocation.prepare(expected_metadata)
        if allocation.intent.provider_metadata != expected_metadata:
            raise RuntimeError("Docker coding allocation intent changed after preparation.")
        if allocation.state is EnvironmentAllocationState.REAPING:
            await self._reap_allocation(request, allocation)
            raise RuntimeError("A reaping Docker coding allocation cannot be replaced.")
        if allocation.state is EnvironmentAllocationState.REAPED:
            raise RuntimeError("A reaped Docker coding allocation cannot be replaced.")
        return await self._create(request, allocation=allocation)

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        self._validate_request(request)
        async with self._allocation_lock(request):
            return await self._create(request, allocation=None)

    async def reap_allocation(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> None:
        self._validate_request(request)
        async with self._allocation_lock(request):
            await self._reap_allocation(request, allocation)

    async def _reap_allocation(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> None:
        self._validate_request(request)
        intent = allocation.intent
        if (
            request.operation is not EnvironmentFactoryOperation.CREATE
            or intent.session_id != request.session_id
            or intent.environment_name != request.environment_name
            or intent.scope != self.allocation_scope(request)
        ):
            raise ValueError("Docker cleanup allocation authority changed.")
        expected_name = _docker_coding_container_name(
            request,
            configuration_fingerprint=self._configuration_fingerprint,
            allocation_id=intent.allocation_id,
        )
        if intent.provider_metadata != self._allocation_provider_metadata(expected_name):
            raise ValueError("Docker cleanup configuration changed.")
        if allocation.state is EnvironmentAllocationState.REAPED:
            return
        if allocation.state is EnvironmentAllocationState.PREPARED:
            await allocation.mark_reaping()
        if self.deferred:
            # A deferred allocation reserves its name; a container exists only
            # once a run materialized it, so absence is a settled outcome.
            acknowledged = allocation.acknowledged_reconnect_metadata
            if acknowledged is not None:
                self._validate_deferred_metadata(
                    EnvironmentFactoryRequest(
                        session_id=request.session_id,
                        agent_name=request.agent_name,
                        environment_name=request.environment_name,
                        operation=EnvironmentFactoryOperation.RECONNECT,
                        reconnect_metadata=acknowledged,
                    )
                )
                if acknowledged.get("allocation_id") != intent.allocation_id:
                    raise ValueError(
                        "Docker cleanup acknowledgement belongs to another allocation."
                    )
            if not await allocation.mark_reaping():
                return
            await self._remove_named_container(expected_name)
            await allocation.mark_reaped()
            return
        acknowledged = allocation.acknowledged_reconnect_metadata
        if acknowledged is None and not allocation.dispatch_precluded:
            if allocation.state not in {
                EnvironmentAllocationState.DISPATCHED,
                EnvironmentAllocationState.REAPING,
            }:
                raise RuntimeError("Docker cleanup lacks an acknowledged allocation identity.")
            container_id = await DockerRunner.resolve_container_id(
                expected_name,
                docker_path=self.docker_path,
            )
            if container_id is None:
                # An empty observation cannot rule out a late daemon create.
                raise RuntimeError("Docker create remains ambiguous; retry allocation recovery.")
            await DockerRunner.require_allocation_identity(
                container_id,
                allocation_identity=_docker_allocation_identity(allocation),
                docker_path=self.docker_path,
            )
            acknowledged = _docker_coding_reconnect_metadata(
                container_id=container_id,
                configuration_fingerprint=self._configuration_fingerprint,
                image_fingerprint=self.image_identity.fingerprint,
                toolchain_profile_fingerprint=self._evidence_toolchain_fingerprint,
                allocation_id=intent.allocation_id,
            )
            await allocation.acknowledge(acknowledged)
        if acknowledged is not None:
            self._validate_request(
                EnvironmentFactoryRequest(
                    session_id=request.session_id,
                    agent_name=request.agent_name,
                    environment_name=request.environment_name,
                    operation=EnvironmentFactoryOperation.RECONNECT,
                    reconnect_metadata=acknowledged,
                )
            )
            if acknowledged.get("allocation_id") != intent.allocation_id:
                raise ValueError("Docker cleanup acknowledgement belongs to another allocation.")
            if not await allocation.mark_reaping():
                return
            container_id = acknowledged["container_id"]
            if await DockerRunner.container_exists(container_id, docker_path=self.docker_path):
                await DockerRunner(
                    container_id,
                    close_action="remove",
                    docker_path=self.docker_path,
                    cancel_timeout_s=self.cancel_timeout_s,
                    _container_id=container_id,
                ).close()
        store = self.immutable_input_store
        if store is not None:
            outcome = await await_shielded_task_outcome(
                asyncio.create_task(
                    asyncio.to_thread(store.release_allocation_sync, intent.allocation_id),
                )
            )
            if outcome.error is not None:
                raise outcome.error
            if outcome.cancellation is not None:
                raise outcome.cancellation
        await allocation.mark_reaped()

    async def is_allocation_disposed(self, request: EnvironmentFactoryRequest) -> bool:
        """Prove that a finished session's exact container is gone.

        Full Docker container IDs are never reused, so absence after a
        successful daemon lookup proves disposal and lets the next invocation
        of a completed session start a fresh container. A failed lookup raises
        instead of answering. Configuration is not compared: an image re-pin
        must not strand completed sessions. Factories with immutable inputs keep
        exact reconnect, since their attachments have their own disposal state.
        """

        if not isinstance(request, EnvironmentFactoryRequest):
            raise TypeError("Docker disposal verification requires EnvironmentFactoryRequest.")
        if request.operation is not EnvironmentFactoryOperation.RECONNECT:
            raise ValueError("Docker disposal verification requires reconnect metadata.")
        if self.immutable_inputs:
            return False
        metadata = request.reconnect_metadata
        if metadata.get("kind") == _DEFERRED_RECONNECT_KIND:
            container_name = metadata.get("container_name")
            if type(container_name) is not str:
                return False
            return (
                await DockerRunner.resolve_container_id(
                    container_name, docker_path=self.docker_path
                )
                is None
            )
        container_id = metadata.get("container_id")
        if metadata.get("kind") != "docker_coding" or type(container_id) is not str:
            return False
        return not await DockerRunner.container_exists(container_id, docker_path=self.docker_path)

    async def recover_finalization_disposal(
        self,
        request: EnvironmentFactoryRequest,
        state: dict[str, Any],
    ) -> None:
        self._validate_request(request)
        async with self._allocation_lock(request):
            await self._recover_finalization_disposal(request, state)

    async def _recover_finalization_disposal(
        self,
        request: EnvironmentFactoryRequest,
        state: dict[str, Any],
    ) -> None:
        self._validate_request(request)
        if request.operation is not EnvironmentFactoryOperation.RECONNECT:
            raise ValueError("Docker disposal recovery requires reconnect authority.")
        if request.reconnect_metadata.get("kind") == _DEFERRED_RECONNECT_KIND:
            # The container was created at materialization; its exact ID is in
            # the disposal checkpoint the binding recorded before removal.
            container_id = state.get("container_id")
            if type(container_id) is not str or _CONTAINER_ID.fullmatch(container_id) is None:
                raise ValueError("Deferred Docker disposal state lacks an exact container ID.")
        else:
            container_id = cast("str", request.reconnect_metadata["container_id"])
        attachment_ids = [
            _immutable_input_attachment_id(request, source) for source in self.immutable_inputs
        ]
        expected = {
            "version": 1,
            "kind": "docker_coding_disposal",
            "container_id": container_id,
            "attachment_ids": attachment_ids,
        }
        if copy_durable_json_object(state, "Docker disposal state") != expected:
            raise ValueError("Docker disposal state conflicts with its exact allocation.")
        # Full immutable container IDs cannot name a replacement. Do not perform
        # guest admission or reattach inputs after publication has completed.
        if await DockerRunner.container_exists(container_id, docker_path=self.docker_path):
            await DockerRunner(
                container_id,
                close_action="remove",
                docker_path=self.docker_path,
                cancel_timeout_s=self.cancel_timeout_s,
                _container_id=container_id,
            ).close()
        store = self.immutable_input_store
        if store is not None:
            for attachment_id in attachment_ids:
                await store.release(attachment_id)

    async def _create(
        self,
        request: EnvironmentFactoryRequest,
        *,
        allocation: EnvironmentAllocationContext | None,
    ) -> EnvironmentFactoryResult:
        self._validate_request(request)
        effective_requirements = ExecutionRequirements.model_validate(
            {
                **request.execution_requirements.model_dump(mode="python", warnings=False),
                "required_executables": tuple(
                    sorted(
                        set(request.execution_requirements.required_executables).union(
                            self.required_executables
                        )
                    )
                ),
            }
        )
        verify_local_docker_coding_toolchain_dependencies(
            self.toolchain_profile,
            self.source_workspace.root,
        )
        if _read_seccomp_sha256(self.seccomp_profile) != self._seccomp_sha256:
            raise RuntimeError("Docker coding seccomp profile changed after factory admission.")
        if self.deferred:
            return await self._create_deferred(
                request,
                allocation=allocation,
                effective_requirements=effective_requirements,
            )

        allocation_id = (
            allocation.intent.allocation_id
            if allocation is not None
            else request.reconnect_metadata.get("allocation_id")
        )
        if (
            allocation_id is None
            and self.immutable_inputs
            and request.operation is EnvironmentFactoryOperation.CREATE
        ):
            assert self.immutable_input_store is not None
            allocation_id = await asyncio.to_thread(
                self.immutable_input_store.reserve_allocation_sync,
                _docker_coding_container_name(
                    request,
                    configuration_fingerprint=self._configuration_fingerprint,
                ),
                tuple(source.projection.fingerprint for source in self.immutable_inputs),
            )
        attachments: tuple[ImmutableInputAttachment, ...] = ()
        runner: DockerRunner | None = None
        try:
            if request.operation is EnvironmentFactoryOperation.RECONNECT:
                await self._reconcile_interrupted_immutable_cleanup(request)
            attachments = await self._attach_immutable_inputs(request, allocation_id=allocation_id)
            immutable_mounts = tuple(attachment.docker_mount() for attachment in attachments)
            if request.operation is EnvironmentFactoryOperation.CREATE:
                if allocation is not None:
                    if allocation.state is EnvironmentAllocationState.PREPARED:
                        await allocation.mark_dispatched()
                    if allocation.state is EnvironmentAllocationState.ACKNOWLEDGED:
                        acknowledged = allocation.acknowledged_reconnect_metadata
                        if acknowledged is None:
                            raise RuntimeError(
                                "Docker coding allocation acknowledgement disappeared."
                            )
                        container_id = cast("str", acknowledged.get("container_id"))
                        runner = await self._reconnect_runner(
                            container_id,
                            immutable_mounts=immutable_mounts,
                            requirements=effective_requirements,
                        )
                    elif allocation.state is EnvironmentAllocationState.DISPATCHED:
                        container_name = cast(
                            "str",
                            allocation.intent.provider_metadata.get("container_name"),
                        )
                        # Records that end with this process name their owner on
                        # the container, so a later process can reap it.
                        owner = request.process_local_owner
                        runner = await self._create_or_recover_runner(
                            container_name,
                            immutable_mounts=immutable_mounts,
                            requirements=effective_requirements,
                            allocation_identity=_docker_allocation_identity(allocation),
                            **({} if owner is None else {"process_local_owner": owner}),
                        )
                    else:
                        raise RuntimeError("Docker coding allocation is not dispatchable.")
                else:
                    owner = request.process_local_owner
                    runner = await self._create_or_recover_runner(
                        _docker_coding_container_name(
                            request,
                            configuration_fingerprint=self._configuration_fingerprint,
                            allocation_id=allocation_id,
                        ),
                        immutable_mounts=immutable_mounts,
                        requirements=effective_requirements,
                        **({} if owner is None else {"process_local_owner": owner}),
                    )
            else:
                container_id = cast("str", request.reconnect_metadata.get("container_id"))
                runner = await self._reconnect_runner(
                    container_id,
                    immutable_mounts=immutable_mounts,
                    requirements=effective_requirements,
                )
            exact_container_id = runner.container_id
            if exact_container_id is None:
                raise RuntimeError("Docker coding runner lost its exact container identity.")
            await _run_toolchain_admission_probes(
                runner,
                self.toolchain_profile,
            )
            final_evidence = self._require_final_evidence(runner, effective_requirements)
            workspace = RunnerWorkspace(
                runner,
                cwd=None,
                workspace_id=f"docker:{exact_container_id}:workspace",
                python_executable="python3",
                default_read_limit_bytes=self.transfer_limits.max_file_bytes,
                default_list_limit=self.transfer_limits.max_files,
                manifest_limits=self.transfer_limits.manifest_limits(),
                excluded_directory_names=_merge_protected_directory_names(
                    self.source_workspace.excluded_directory_names
                ),
                excluded_path_patterns=self.source_workspace.excluded_path_patterns,
            )
            binding = self.create_workspace_binding(
                request,
                target_workspace=workspace,
                immutable_input_attachments=attachments,
            )
            evidence_metadata = final_evidence.to_metadata()
            metadata = {
                "kind": "docker_coding",
                "container_id": exact_container_id,
                "image_fingerprint": self.image_identity.fingerprint,
                "configuration_fingerprint": self._configuration_fingerprint,
                **self.toolchain_profile.evidence(),
                "toolchain_command_authorities": [
                    {
                        "selector": authority.selector,
                        "revision": authority.revision,
                        "exposure": authority.exposure,
                        "fingerprint": authority.fingerprint,
                    }
                    for authority in self.toolchain_profile.command_authorities
                ],
                "execution_capabilities": evidence_metadata,
                "execution_requirements": effective_requirements.model_dump(mode="json"),
                "protected_directory_names": list(DOCKER_CODING_PROTECTED_DIRECTORY_NAMES),
                "source_excluded_directory_names": list(
                    self.source_workspace.excluded_directory_names
                ),
                "source_excluded_path_patterns": list(self.source_workspace.excluded_path_patterns),
                "immutable_inputs": [
                    {
                        "attachment_id": attachment.attachment_id,
                        "projection_fingerprint": attachment.projection.fingerprint,
                        "content_root": attachment.projection.content_root,
                        "target_path": attachment.projection.target_path,
                        "logical_bytes": attachment.projection.logical_bytes,
                        "reused": attachment.reused,
                    }
                    for attachment in attachments
                ],
                "immutable_input_capability": self.immutable_input_capability.model_dump(
                    mode="json"
                ),
            }
            environment = Environment(
                EnvironmentSpec(
                    name=request.environment_name,
                    metadata=metadata,
                    execution_profile_identity=self.execution_profile_identity,
                ),
                workspace=self.source_workspace,
                artifact_store=self.configured_artifact_store,
                knowledge_store=self._knowledge_store,
                knowledge_access_scope=self._knowledge_access_scope,
                runner=runner,
                binding=binding,
            )
            reconnect_metadata = _docker_coding_reconnect_metadata(
                container_id=exact_container_id,
                configuration_fingerprint=self._configuration_fingerprint,
                image_fingerprint=self.image_identity.fingerprint,
                toolchain_profile_fingerprint=self._evidence_toolchain_fingerprint,
                allocation_id=allocation_id,
            )
            if allocation is not None:
                if allocation.state is EnvironmentAllocationState.DISPATCHED:
                    await allocation.acknowledge(reconnect_metadata)
                elif allocation.acknowledged_reconnect_metadata != reconnect_metadata:
                    raise RuntimeError(
                        "Recovered Docker coding allocation changed its durable identity."
                    )

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                if action is EnvironmentFactoryReleaseAction.DISCARD:
                    async with self._allocation_lock(request):
                        await runner.close()
                        await self._release_immutable_inputs(attachments)
                        if (
                            allocation is not None
                            and allocation.state is EnvironmentAllocationState.REAPING
                        ):
                            await allocation.mark_reaped()

            return EnvironmentFactoryResult(
                environment=environment,
                metadata=metadata,
                reconnect_metadata=reconnect_metadata,
                release=release,
                allocation_fingerprint=reconnect_metadata["allocation_fingerprint"],
            )
        except BaseException as original:
            if (
                request.operation is EnvironmentFactoryOperation.RECONNECT
                or allocation is not None
                or allocation_id is not None
            ):
                # Admission belongs to the durable allocation, including an ambiguous
                # Docker outcome. A retry must adopt it or exact reaping must release it.
                raise
            cleanup_error: BaseException | None = None
            if runner is not None:
                try:
                    await runner.close()
                except BaseException as error:
                    cleanup_error = error
            if cleanup_error is None:
                try:
                    await self._release_immutable_inputs(attachments)
                except BaseException as error:
                    cleanup_error = error
            if cleanup_error is not None:
                raise BaseExceptionGroup(
                    "Docker coding creation and resource cleanup both failed.",
                    [original, cleanup_error],
                ) from None
            raise

    async def _create_or_recover_runner(
        self,
        container_name: str,
        *,
        immutable_mounts: tuple[DockerImmutableInputMount, ...],
        requirements: ExecutionRequirements,
        allocation_identity: str | None = None,
        process_local_owner: str | None = None,
    ) -> DockerRunner:
        existing_id = await DockerRunner.resolve_container_id(
            container_name,
            docker_path=self.docker_path,
        )
        if existing_id is not None:
            if allocation_identity is not None:
                await DockerRunner.require_allocation_identity(
                    existing_id,
                    allocation_identity=allocation_identity,
                    docker_path=self.docker_path,
                )
            return await self._reconnect_runner(
                existing_id,
                immutable_mounts=immutable_mounts,
                requirements=requirements,
            )
        try:
            return await DockerRunner.create(
                container_name,
                image=self.image_identity.reference,
                runtime=self.runtime,
                default_cwd="/workspace",
                close_action="remove",
                docker_path=self.docker_path,
                replace=False,
                cancel_timeout_s=self.cancel_timeout_s,
                cancellation_cleanup=self.command_cleanup,
                timeout_cleanup=self.command_cleanup,
                credential_mode=CredentialMode.TRUSTED_TOOL,
                allow_raw_secret_env=False,
                network="none",
                seccomp_profile=self.seccomp_profile,
                image_identity=self.image_identity,
                workload_restrictions=self.restrictions,
                required_executables=requirements.executable_names(),
                executable_probes=requirements.executable_probes(),
                toolchain_profile_fingerprint=self._evidence_toolchain_fingerprint,
                immutable_input_mounts=immutable_mounts,
                allocation_identity=allocation_identity,
                _execution_environment_authority=(self._execution_environment_authority),
                _process_local_owner=process_local_owner,
            )
        except Exception:
            recovered_id = await DockerRunner.resolve_container_id(
                container_name,
                docker_path=self.docker_path,
            )
            if recovered_id is None:
                raise
            if allocation_identity is not None:
                await DockerRunner.require_allocation_identity(
                    recovered_id,
                    allocation_identity=allocation_identity,
                    docker_path=self.docker_path,
                )
            return await self._reconnect_runner(
                recovered_id,
                immutable_mounts=immutable_mounts,
                requirements=requirements,
            )

    async def _reconnect_runner(
        self,
        container_id: str,
        *,
        immutable_mounts: tuple[DockerImmutableInputMount, ...],
        requirements: ExecutionRequirements,
    ) -> DockerRunner:
        return await DockerRunner.reconnect_strict(
            f"cayu-coding-reconnect-{container_id[:12]}",
            container_id=container_id,
            image_identity=self.image_identity,
            workload_restrictions=self.restrictions,
            default_cwd="/workspace",
            runtime=self.runtime,
            seccomp_profile=self.seccomp_profile,
            docker_path=self.docker_path,
            required_executables=requirements.executable_names(),
            executable_probes=requirements.executable_probes(),
            toolchain_profile_fingerprint=self._evidence_toolchain_fingerprint,
            immutable_input_mounts=immutable_mounts,
            cancellation_cleanup=self.command_cleanup,
            timeout_cleanup=self.command_cleanup,
            cancel_timeout_s=self.cancel_timeout_s,
            _execution_environment_authority=(self._execution_environment_authority),
        )

    async def _reconcile_interrupted_immutable_cleanup(
        self,
        request: EnvironmentFactoryRequest,
    ) -> None:
        store = self.immutable_input_store
        if store is None or not self.immutable_inputs:
            return
        attachment_ids = tuple(
            _immutable_input_attachment_id(request, source) for source in self.immutable_inputs
        )
        closing_container_id = await store.interrupted_cleanup_container_id(attachment_ids)
        if closing_container_id is None:
            return
        expected_container_id = cast("str", request.reconnect_metadata.get("container_id"))
        if closing_container_id != expected_container_id:
            raise RuntimeError("Immutable input cleanup names another Docker container.")
        container_exists = await DockerRunner.container_exists(
            closing_container_id,
            docker_path=self.docker_path,
        )
        reactivated = await store.reconcile_interrupted_container_cleanup(
            attachment_ids,
            container_id=closing_container_id,
            container_exists=container_exists,
        )
        if not reactivated:
            raise RuntimeError(
                "Docker immutable input cleanup completed after the container disappeared."
            )

    async def _attach_immutable_inputs(
        self,
        request: EnvironmentFactoryRequest,
        *,
        allocation_id: str | None = None,
    ) -> tuple[ImmutableInputAttachment, ...]:
        if not self.immutable_inputs:
            return ()
        store = self.immutable_input_store
        if store is None:  # pragma: no cover - constructor invariant
            raise AssertionError("Docker immutable input store was not retained.")
        attached: list[ImmutableInputAttachment] = []
        for source in self.immutable_inputs:
            # Cancellation must not release a convergent attachment another worker
            # may already be using. Durable allocation reaping owns rollback.
            outcome = await await_shielded_task_outcome(
                asyncio.create_task(
                    asyncio.to_thread(
                        store.attach_sync,
                        source,
                        attachment_id=_immutable_input_attachment_id(
                            request,
                            source,
                            allocation_id=allocation_id,
                        ),
                        owner_id=allocation_id
                        or request.reconnect_metadata.get("allocation_id")
                        or request.session_id,
                    )
                )
            )
            if outcome.error is not None:
                raise outcome.error
            if outcome.cancellation is not None:
                raise outcome.cancellation
            assert isinstance(outcome.result, ImmutableInputAttachment)
            attached.append(outcome.result)
        return tuple(attached)

    async def _release_immutable_inputs(
        self,
        attachments: tuple[ImmutableInputAttachment, ...],
    ) -> None:
        store = self.immutable_input_store
        if store is None:
            if attachments:  # pragma: no cover - constructor invariant
                raise AssertionError("Docker immutable input store was not retained.")
            return
        await _release_immutable_input_attachments(store, attachments)

    def _allocation_provider_metadata(self, container_name: str) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "container_name": container_name,
            "configuration_fingerprint": self._configuration_fingerprint,
        }
        if self.deferred:
            metadata["materialization"] = "deferred"
        return metadata

    def _deferred_reconnect_metadata(
        self, container_name: str, allocation_id: str | None
    ) -> dict[str, Any]:
        identity: dict[str, Any] = {
            "version": 1,
            "kind": _DEFERRED_RECONNECT_KIND,
            "container_name": require_durable_clean_nonblank(container_name, "container_name"),
            "configuration_fingerprint": self._configuration_fingerprint,
            "image_fingerprint": self.image_identity.fingerprint,
            "toolchain_profile_fingerprint": self._evidence_toolchain_fingerprint,
        }
        if allocation_id is not None:
            identity["allocation_id"] = require_durable_clean_nonblank(
                allocation_id, "allocation_id"
            )
        return {
            **identity,
            "allocation_fingerprint": sha256(
                canonical_durable_json_bytes(identity, "docker_coding_deferred_reconnect")
            ).hexdigest(),
        }

    def _validate_deferred_metadata(self, request: EnvironmentFactoryRequest) -> str:
        """Require this factory's metadata naming exactly the session's reserved name."""

        metadata = request.reconnect_metadata
        if metadata.get("kind") != _DEFERRED_RECONNECT_KIND:
            raise ValueError("Deferred Docker reconnect requires deferred allocation metadata.")
        container_name = _deferred_reserved_container_name(request)
        if metadata != self._deferred_reconnect_metadata(
            container_name, metadata.get("allocation_id")
        ):
            raise ValueError("Deferred Docker reconnect metadata does not match this factory.")
        return container_name

    async def _remove_named_container(self, container_name: str) -> None:
        container_id = await DockerRunner.resolve_container_id(
            container_name, docker_path=self.docker_path
        )
        if container_id is not None:
            await DockerRunner(
                container_id,
                close_action="remove",
                docker_path=self.docker_path,
                cancel_timeout_s=self.cancel_timeout_s,
                _container_id=container_id,
            ).close()

    def _require_final_evidence(
        self, runner: DockerRunner, effective_requirements: ExecutionRequirements
    ) -> Any:
        # The factory records the runner's already-collected construction
        # evidence for diagnostics only.  The common runtime lifecycle
        # performs the authoritative live refresh after binding/setup.
        final_candidate = runner.execution_admission_candidate()
        if final_candidate is None:
            raise RuntimeError("Docker coding runner omitted final environment evidence.")
        final_evidence = final_candidate.evidence
        if (
            final_candidate.candidate != "docker"
            or final_evidence.environment_fingerprint is None
            or final_evidence.image_fingerprint != self.image_identity.fingerprint
            or final_evidence.toolchain_profile_fingerprint != self._evidence_toolchain_fingerprint
            or final_evidence.tool_requirements is None
            or tuple(claim.executable for claim in final_evidence.tool_requirements.executables)
            != effective_requirements.executable_names()
            or (
                bool(self.immutable_inputs)
                and (
                    final_evidence.claim_for("read_only_host_inputs") is None
                    or final_evidence.claim_for("read_only_host_inputs").state != "live_verified"
                )
            )
        ):
            raise RuntimeError(
                "Docker coding runner did not produce exact final environment evidence."
            )
        return final_evidence

    def _target_workspace(self, runner: Runner, workspace_id: str) -> RunnerWorkspace:
        return RunnerWorkspace(
            runner,
            cwd=None,
            workspace_id=workspace_id,
            python_executable="python3",
            default_read_limit_bytes=self.transfer_limits.max_file_bytes,
            default_list_limit=self.transfer_limits.max_files,
            manifest_limits=self.transfer_limits.manifest_limits(),
            excluded_directory_names=_merge_protected_directory_names(
                self.source_workspace.excluded_directory_names
            ),
            excluded_path_patterns=self.source_workspace.excluded_path_patterns,
        )

    async def _create_deferred(
        self,
        request: EnvironmentFactoryRequest,
        *,
        allocation: EnvironmentAllocationContext | None,
        effective_requirements: ExecutionRequirements,
    ) -> EnvironmentFactoryResult:
        """Reserve the allocation's container name; create the container on first use."""

        if request.operation is EnvironmentFactoryOperation.RECONNECT:
            # Exactly the session's reserved name: use, disposal and discard
            # all remove whatever container carries it.
            container_name = self._validate_deferred_metadata(request)
            allocation_id = request.reconnect_metadata.get("allocation_id")
        else:
            allocation_id = None if allocation is None else allocation.intent.allocation_id
            container_name = _docker_coding_container_name(
                request,
                configuration_fingerprint=self._configuration_fingerprint,
                allocation_id=allocation_id,
            )
        reconnect_metadata = self._deferred_reconnect_metadata(container_name, allocation_id)
        if allocation is not None:
            if allocation.state is EnvironmentAllocationState.PREPARED:
                await allocation.mark_dispatched()
            if allocation.state is EnvironmentAllocationState.DISPATCHED:
                await allocation.acknowledge(reconnect_metadata)
            elif allocation.acknowledged_reconnect_metadata != reconnect_metadata:
                raise RuntimeError("Recovered deferred Docker allocation changed its identity.")

        # Creation and reconnect alike: a reconnect that materializes a new
        # container must carry the owner of records that end with this process.
        owner = request.process_local_owner

        async def materialize(mode):
            return await self._materialize_deferred(
                request,
                container_name=container_name,
                effective_requirements=effective_requirements,
                mode=mode,
                process_local_owner=owner,
            )

        async def dispose_unmaterialized() -> None:
            # A crashed process may have created, but never bound, the container.
            async with self._allocation_lock(request):
                await self._remove_named_container(container_name)

        materialization = DeferredMaterialization(
            materialize,
            default_cwd="/workspace",
            placeholder_workspace=lambda runner: self._target_workspace(
                runner, f"docker:deferred:{container_name}:workspace"
            ),
            configured_candidate=self._configured_candidate,
            environment_authority=self._execution_environment_authority,
            dispose_unmaterialized=dispose_unmaterialized,
            isolation="docker",
        )
        metadata = {
            "kind": "docker_coding",
            "materialization": "deferred",
            "container_name": container_name,
            "image_fingerprint": self.image_identity.fingerprint,
            "configuration_fingerprint": self._configuration_fingerprint,
            **self.toolchain_profile.evidence(),
            "execution_requirements": effective_requirements.model_dump(mode="json"),
            "protected_directory_names": list(DOCKER_CODING_PROTECTED_DIRECTORY_NAMES),
            "source_excluded_directory_names": list(self.source_workspace.excluded_directory_names),
            "source_excluded_path_patterns": list(self.source_workspace.excluded_path_patterns),
        }
        environment = Environment(
            EnvironmentSpec(
                name=request.environment_name,
                metadata=metadata,
                execution_profile_identity=self.execution_profile_identity,
            ),
            workspace=self.source_workspace,
            artifact_store=self.configured_artifact_store,
            knowledge_store=self._knowledge_store,
            knowledge_access_scope=self._knowledge_access_scope,
            runner=materialization.runner,
            binding=materialization.binding,
        )

        async def release(action: EnvironmentFactoryReleaseAction) -> None:
            if action is EnvironmentFactoryReleaseAction.DISCARD:
                async with self._allocation_lock(request):
                    live = materialization.materialized_runner
                    if live is not None:
                        await live.close()
                    else:
                        await self._remove_named_container(container_name)
                    if (
                        allocation is not None
                        and allocation.state is EnvironmentAllocationState.REAPING
                    ):
                        await allocation.mark_reaped()

        return EnvironmentFactoryResult(
            environment=environment,
            metadata=metadata,
            reconnect_metadata=reconnect_metadata,
            release=release,
            allocation_fingerprint=reconnect_metadata["allocation_fingerprint"],
        )

    async def _materialize_deferred(
        self,
        request: EnvironmentFactoryRequest,
        *,
        container_name: str,
        effective_requirements: ExecutionRequirements,
        mode: str,
        process_local_owner: str | None = None,
    ) -> tuple[DockerRunner, DockerCodingWorkspaceBinding]:
        """Create a fresh container (``use``) or adopt the existing one (``recover``).

        A clean run end, completed or paused, finalizes the binding and removes
        the container. One found under the reserved name in ``use`` mode was
        therefore left by a crash or a failed disposal; it is removed rather
        than adopted, so its /tmp, HOME and processes never reach a new run.
        Only completion recovery adopts, because that container holds output
        the runtime still has to publish.
        """

        async with self._allocation_lock(request):
            existing = await DockerRunner.resolve_container_id(
                container_name, docker_path=self.docker_path
            )
            adopted = mode == "recover"
            pooled = False
            if adopted:
                if existing is None:
                    raise EnvironmentMaterializationError(
                        "The deferred Docker container holding unpublished output is gone.",
                        reason="deferred_resource_missing",
                    )
                runner = await self._reconnect_runner(
                    existing, immutable_mounts=(), requirements=effective_requirements
                )
            else:
                if existing is not None:
                    await self._remove_named_container(container_name)
                runner = None
                if self._warm_pool is not None:
                    # Never raises for a Docker failure: no spare means a cold start.
                    spare = await self._warm_pool.take(container_name, effective_requirements)
                    runner = None if spare is None else spare.runner
                pooled = runner is not None
                if runner is None:
                    # A claimed warm spare cannot gain the owner label: Docker
                    # labels are fixed at creation, so it is never reaped.
                    runner = await self._create_or_recover_runner(
                        container_name,
                        immutable_mounts=(),
                        requirements=effective_requirements,
                        **(
                            {}
                            if process_local_owner is None
                            else {"process_local_owner": process_local_owner}
                        ),
                    )
            try:
                container_id = runner.container_id
                if container_id is None:
                    raise RuntimeError("Docker coding runner lost its exact container identity.")
                if adopted or not pooled:
                    # A spare already passed these probes on this exact container.
                    await _run_toolchain_admission_probes(runner, self.toolchain_profile)
                self._require_final_evidence(runner, effective_requirements)
                binding = self.create_workspace_binding(
                    request,
                    target_workspace=self._target_workspace(
                        runner, f"docker:{container_id}:workspace"
                    ),
                )
            except BaseException:
                if not adopted:
                    await runner.close()
                raise
        if self._warm_pool is not None:
            self._warm_pool.schedule_refill()
        return runner, binding

    def _validate_request(self, request: EnvironmentFactoryRequest) -> None:
        if not isinstance(request, EnvironmentFactoryRequest):
            raise TypeError("Docker coding create requires EnvironmentFactoryRequest.")
        if request.operation is EnvironmentFactoryOperation.CREATE:
            if request.reconnect_metadata:
                raise ValueError("Docker coding creation forbids reconnect metadata.")
            return
        if self.deferred:
            self._validate_deferred_metadata(request)
            return
        container_id = request.reconnect_metadata.get("container_id")
        if (
            type(container_id) is not str
            or len(container_id) != 64
            or any(character not in "0123456789abcdef" for character in container_id)
        ):
            raise ValueError("Docker coding reconnect requires one full lowercase container ID.")
        expected = _docker_coding_reconnect_metadata(
            container_id=container_id,
            configuration_fingerprint=self._configuration_fingerprint,
            image_fingerprint=self.image_identity.fingerprint,
            toolchain_profile_fingerprint=self._evidence_toolchain_fingerprint,
            allocation_id=request.reconnect_metadata.get("allocation_id"),
        )
        if request.reconnect_metadata != expected:
            raise ValueError("Docker coding reconnect metadata does not match this factory.")

    def _configured_candidate(
        self, requirements: ExecutionRequirements | None = None
    ) -> ExecutionAdmissionCandidate:
        requirements = requirements or ExecutionRequirements.trusted()
        names = tuple(sorted(set(self.required_executables).union(requirements.executable_names())))
        if len(names) > 64:
            raise ValueError("Docker execution requirements exceed the executable evidence bound.")
        probes = {probe.executable: probe.fingerprint for probe in requirements.executable_probes()}
        environment_fingerprint = self._configuration_fingerprint
        image_fingerprint = self.image_identity.fingerprint
        if self.restrictions.supports_strict_privilege_evidence:
            privilege_claims = (
                ExecutionCapabilityClaim.declared("guest_privilege_containment"),
                ExecutionCapabilityClaim.declared("unprivileged_guest"),
            )
        else:
            privilege_claims = (
                ExecutionCapabilityClaim.unsupported(
                    "guest_privilege_containment",
                    reason_code="docker_privilege_restrictions_weakened",
                    remediation_code="use_verified_docker_restrictions",
                ),
                ExecutionCapabilityClaim.unsupported(
                    "unprivileged_guest",
                    reason_code="docker_privilege_restrictions_weakened",
                    remediation_code="use_verified_docker_restrictions",
                ),
            )
        read_only_input_claim = (
            ExecutionCapabilityClaim.declared("read_only_host_inputs")
            if self.immutable_inputs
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
        evidence = ExecutionCapabilityEvidence(
            subject="docker",
            environment_fingerprint=environment_fingerprint,
            image_fingerprint=image_fingerprint,
            toolchain_profile_fingerprint=self._evidence_toolchain_fingerprint,
            claims=(
                ExecutionCapabilityClaim.declared("real_credential_non_possession"),
                ExecutionCapabilityClaim.declared("deny_by_default_network"),
                *privilege_claims,
                ExecutionCapabilityClaim.declared("host_filesystem_isolation"),
                ExecutionCapabilityClaim.declared("confirmed_cancellation"),
                ExecutionCapabilityClaim.declared("confirmed_cleanup"),
                ExecutionCapabilityClaim.declared("reconnect"),
                read_only_input_claim,
                *unsupported,
            ),
            tool_requirements=ExecutionToolRequirementEvidence(
                environment_fingerprint=environment_fingerprint,
                image_fingerprint=image_fingerprint,
                executables=tuple(
                    ExecutionExecutableEvidence(
                        executable=executable,
                        requirement_fingerprint=probes.get(executable),
                        state="declared",
                    )
                    for executable in names
                ),
            ),
        )
        return ExecutionAdmissionCandidate(candidate="docker", evidence=evidence)


async def _capture_final_git_evidence(
    bound: BoundWorkspace,
    authority: _DockerCodingBindAuthority,
) -> dict[str, object]:
    # Import lazily because the public tools package also imports environment
    # adapters while the module graph is being initialized.
    from cayu.tools.git import (
        MAX_GIT_CHANGES_RESULT_BYTES,
        GitChangesTool,
    )

    runner = bound.runner
    workspace = bound.workspace
    source = authority.source
    if (
        not isinstance(runner, DockerRunner)
        or not isinstance(workspace, RunnerWorkspace)
        or source is None
    ):
        raise TypeError("Docker coding final Git capture lost its admitted authority.")
    before_identity = await ephemeral_git_baseline(runner)
    if before_identity != authority.git:
        raise RuntimeError("Docker coding ephemeral Git authority changed during execution.")
    before = await observe_deterministic_workspace(
        workspace,
        observer="cayu-coding-product-source",
        limits=source.observation_limits,
    )
    if (
        before.status is not WorkspaceRevisionObservationStatus.SUPPORTED
        or before.path_scope != "complete"
        or before.revision is None
    ):
        raise RuntimeError("Docker coding could not observe its final workspace revision.")
    context = ToolContext(
        session_id=authority.session_id,
        environment_name="coding",
        workspace=workspace,
        runner=runner,
    )
    captured: dict[str, dict[str, object]] = {}
    tool = GitChangesTool()
    for mode in ("status", "summary", "diff"):
        result = await tool.run(
            context,
            {
                "mode": mode,
                "scope": "all",
                "limit": CODING_PRODUCT_FINAL_GIT_MAX_CHANGES,
                "max_result_bytes": MAX_GIT_CHANGES_RESULT_BYTES,
            },
        )
        structured = thaw_json_value(result.structured)
        if result.is_error or not is_final_git_result_envelope(structured, mode=mode):
            detail = (
                structured.get("error")
                if type(structured) is dict and type(structured.get("error")) is str
                else "invalid_result_shape"
            )
            raise RuntimeError(f"Docker coding final Git {mode} evidence is incomplete ({detail}).")
        assert type(structured) is dict
        captured[mode] = {
            "structured": copy_durable_json_object(
                structured,
                f"final_git_{mode}",
            ),
            **({"content": result.content} if mode == "diff" else {}),
        }
    if not _final_git_evidence_covers_workspace_delta(
        baseline=authority.workspace_baseline,
        final=before,
        status=captured["status"]["structured"],
        summary=captured["summary"]["structured"],
        diff=captured["diff"]["structured"],
    ) or not await _git_diff_preserves_workspace_bytes(
        runner,
        baseline=authority.workspace_baseline,
        final=before,
        transformed_baseline_paths=authority.git_transformed_baseline_paths,
    ):
        _mark_final_git_diff_incomplete(captured["diff"]["structured"])
    after = await observe_deterministic_workspace(
        workspace,
        observer="cayu-coding-product-source",
        limits=source.observation_limits,
    )
    after_identity = await ephemeral_git_baseline(runner)
    if after != before or after_identity != authority.git:
        raise RuntimeError("Docker coding workspace changed during final Git capture.")
    return {
        "request_fingerprint": source.request_fingerprint,
        "source_workspace_id": source.source_workspace_id,
        "baseline_revision": source.baseline_revision,
        "workspace_revision": before.revision,
        **captured,
    }


def _final_git_evidence_covers_workspace_delta(
    *,
    baseline: WorkspaceRevisionObservation | None,
    final: WorkspaceRevisionObservation,
    status: object,
    summary: object,
    diff: object,
) -> bool:
    """Require Git evidence to cover every byte-level workspace path change."""

    if baseline is None:
        return False
    delta = compare_workspace_revisions(baseline, final)
    if delta.status not in {
        WorkspaceRevisionDeltaStatus.CHANGED,
        WorkspaceRevisionDeltaStatus.NO_CHANGE,
    }:
        return False
    status_entries = _final_git_change_identities(status)
    summary_entries = _final_git_change_identities(summary)
    diff_entries = _final_git_change_identities(diff)
    if (
        status_entries is None
        or status_entries != summary_entries
        or status_entries != diff_entries
    ):
        return False
    workspace_paths = {
        path
        for change in delta.paths
        for path in (change.path, change.renamed_from)
        if path is not None
    }
    git_paths = {
        path
        for path, _index, _worktree, original_path in status_entries
        for path in (path, original_path)
        if path is not None
    }
    if workspace_paths != git_paths or type(summary) is not dict:
        return False
    summary = cast("dict[str, Any]", summary)
    changes = summary.get("changes")
    if type(changes) is not list:
        return False
    return all(
        type(change) is dict
        and (
            change.get("count_kind") == "untracked"
            if change.get("index") == "?"
            else change.get("count_kind") in {"text", "binary"}
        )
        for change in changes
    )


def _final_git_change_identities(
    structured: object,
) -> tuple[tuple[str, str, str, str | None], ...] | None:
    if type(structured) is not dict:
        return None
    structured = cast("dict[str, Any]", structured)
    changes = structured.get("changes")
    if type(changes) is not list:
        return None
    entries: list[tuple[str, str, str, str | None]] = []
    for change in changes:
        if type(change) is not dict:
            return None
        path = change.get("path")
        index = change.get("index")
        worktree = change.get("worktree")
        original_path = change.get("original_path")
        if (
            type(path) is not str
            or not path
            or type(index) is not str
            or len(index) != 1
            or type(worktree) is not str
            or len(worktree) != 1
            or (original_path is not None and type(original_path) is not str)
            or original_path == ""
        ):
            return None
        entries.append((path, index, worktree, original_path))
    return tuple(entries)


async def _git_diff_preserves_workspace_bytes(
    runner: DockerRunner,
    *,
    baseline: WorkspaceRevisionObservation | None,
    final: WorkspaceRevisionObservation,
    transformed_baseline_paths: frozenset[str],
) -> bool:
    """Require Git's real pre/post images to equal the copied raw source bytes."""

    if baseline is None:
        return False
    delta = compare_workspace_revisions(baseline, final)
    if delta.status not in {
        WorkspaceRevisionDeltaStatus.CHANGED,
        WorkspaceRevisionDeltaStatus.NO_CHANGE,
    }:
        return False
    changed_paths = {
        path
        for change in delta.paths
        for path in (change.path, change.renamed_from)
        if path is not None
    }
    if not changed_paths:
        return True
    if changed_paths.intersection(transformed_baseline_paths):
        return False
    final_paths = tuple(sorted(changed_paths.intersection(_observable_file_paths(final))))
    transformed_final_paths = await _git_paths_with_transformed_bytes(
        runner,
        paths=final_paths,
    )
    return transformed_final_paths == frozenset()


def _observable_file_paths(observation: WorkspaceRevisionObservation) -> tuple[str, ...]:
    return tuple(
        sorted(
            entry.path
            for entry in observation.paths
            if entry.kind in {"file", "symlink"} and entry.content_sha256 is not None
        )
    )


def _git_hash_path_chunks(paths: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    chunks: list[tuple[str, ...]] = []
    current: list[str] = []
    current_bytes = 0
    for path in paths:
        path_bytes = len(path.encode("utf-8")) + 1
        if current and (
            len(current) >= _GIT_HASH_PATH_CHUNK_COUNT
            or current_bytes + path_bytes > _GIT_HASH_PATH_CHUNK_BYTES
        ):
            chunks.append(tuple(current))
            current = []
            current_bytes = 0
        current.append(path)
        current_bytes += path_bytes
    if current:
        chunks.append(tuple(current))
    return tuple(chunks)


async def _git_paths_with_transformed_bytes(
    runner: DockerRunner,
    *,
    paths: tuple[str, ...],
) -> frozenset[str] | None:
    if not paths:
        return frozenset()
    if not await git_filter_configuration_is_safe(runner):
        return None
    transformed: set[str] = set()
    for chunk in _git_hash_path_chunks(paths):
        raw = await _git_hash_paths(runner, paths=chunk, filtered=False)
        filtered = await _git_hash_paths(runner, paths=chunk, filtered=True)
        if raw is None or filtered is None:
            return None
        transformed.update(
            path
            for path, raw_object, filtered_object in zip(
                chunk,
                raw,
                filtered,
                strict=True,
            )
            if raw_object != filtered_object
        )
    return frozenset(transformed)


async def _git_hash_paths(
    runner: DockerRunner,
    *,
    paths: tuple[str, ...],
    filtered: bool,
) -> tuple[str, ...] | None:
    result = await runner.exec_system(
        ExecCommand.process(
            "git",
            "hash-object",
            "--filters" if filtered else "--no-filters",
            "--",
            *paths,
        ),
        env={
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_CONFIG_COUNT": "0",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        },
        env_remove=GIT_ENV_REMOVE,
        timeout_s=60,
        output_limit_bytes=_GIT_HASH_OUTPUT_BYTES,
    )
    if (
        result.exit_code != 0
        or result.timed_out
        or result.cancelled
        or result.stdout_truncated
        or result.stderr_truncated
    ):
        return None
    object_ids = tuple(result.stdout.splitlines())
    if len(object_ids) != len(paths) or any(
        len(value) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in value)
        for value in object_ids
    ):
        return None
    return object_ids


def _mark_final_git_diff_incomplete(structured: object) -> None:
    if type(structured) is not dict:
        raise RuntimeError("Docker coding final Git diff evidence lost its trusted shape.")
    structured = cast("dict[str, Any]", structured)
    reasons = structured.get("truncation_reasons")
    if type(reasons) is not list:
        raise RuntimeError("Docker coding final Git diff evidence lost its trusted shape.")
    reason = "workspace_delta_unrepresented"
    if reason not in reasons:
        reasons.append(reason)
    structured["truncated"] = True
    if not is_final_git_result_envelope(structured, mode="diff"):
        raise RuntimeError("Docker coding final Git diff evidence lost its trusted shape.")


async def _require_no_publishable_ignored_paths(bound: BoundWorkspace) -> None:
    """Refuse copy-back when Git would hide a path in the published source scope."""

    runner = bound.runner
    workspace = bound.workspace
    if not isinstance(runner, DockerRunner) or not isinstance(workspace, RunnerWorkspace):
        raise TypeError("Docker coding publication lost its admitted runner workspace.")
    result = await runner.exec_system(
        ExecCommand.process(
            "git",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
            "-z",
            "--",
        ),
        env={
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        },
        env_remove=GIT_ENV_REMOVE,
        timeout_s=60,
        output_limit_bytes=1024 * 1024,
    )
    if (
        result.exit_code != 0
        or result.timed_out
        or result.cancelled
        or result.stdout_truncated
        or result.stderr_truncated
    ):
        raise RuntimeError(
            "Docker coding could not prove that publication excludes Git-ignored paths."
        )
    excluded = {name.rstrip(" .").casefold() for name in workspace.excluded_directory_names}
    ignored_paths = tuple(path for path in result.stdout.split("\0") if path)
    publishable_ignored_paths = tuple(
        path
        for path in ignored_paths
        if not (
            any(
                part.rstrip(" .").casefold() in excluded
                for part in path.rstrip("/").replace("\\", "/").split("/")
                if part
            )
            or _path_matches_projection_pattern(
                path,
                workspace.excluded_path_patterns,
            )
        )
    )
    if publishable_ignored_paths:
        # Count and fingerprint only: the paths are repository content.
        fingerprint = _fingerprint(
            {"paths": sorted(publishable_ignored_paths)}, "ignored_source_paths"
        )
        count = len(publishable_ignored_paths)
        raise RuntimeError(
            "Docker coding refused publication because Git would omit a source path: "
            f"{count} Git-ignored {'path is' if count == 1 else 'paths are'} outside the "
            f"workspace's source exclusions (paths fingerprint {fingerprint}). Exclude "
            "them from the source workspace (excluded_directory_names or "
            "excluded_path_patterns) or stop ignoring them."
        )


def _path_matches_projection_pattern(path: str, patterns: tuple[str, ...]) -> bool:
    normalized_parts = tuple(
        part.rstrip(" .").casefold()
        for part in path.rstrip("/").replace("\\", "/").split("/")
        if part
    )
    return any(
        matches_list_pattern("/".join(normalized_parts[:end]), pattern.casefold())
        for pattern in patterns
        for end in range(1, len(normalized_parts) + 1)
    )


def _read_seccomp_sha256(path: str | None) -> str | None:
    if path is None:
        return None
    return sha256(Path(path).read_bytes()).hexdigest()


def _merge_protected_directory_names(existing: tuple[str, ...]) -> tuple[str, ...]:
    names = {name.casefold(): name for name in existing}
    for protected in DOCKER_CODING_PROTECTED_DIRECTORY_NAMES:
        names[protected.casefold()] = protected
    return tuple(names[key] for key in sorted(names))


def _docker_coding_configuration_fingerprint(
    *,
    image_identity: DockerImageIdentity,
    restrictions: DockerWorkloadRestrictions,
    artifact_store_fingerprint: str | None,
    required_executables: tuple[str, ...],
    transfer_limits: DockerWorkspaceTransferLimits,
    runtime: str | None,
    seccomp_sha256: str | None,
    toolchain_profile_fingerprint: str,
    source_excluded_directory_names: tuple[str, ...],
    source_excluded_path_patterns: tuple[str, ...],
    immutable_input_projection_fingerprints: tuple[str, ...],
    immutable_input_runtime_compatibility_fingerprint: str | None,
    evidence_toolchain_profile_fingerprint: str | None = None,
    git_baseline: bool = True,
    deferred: bool = False,
    command_cleanup: Literal["command_or_sandbox", "sandbox"] = "sandbox",
    workspace_setup_commands: tuple[str, ...] = (),
) -> str:
    material = {
        "schema": "cayu.docker_coding_environment.v3",
        "artifact_store_fingerprint": artifact_store_fingerprint,
        "image_identity": image_identity.model_dump(mode="json"),
        "restrictions": restrictions.model_dump(mode="json"),
        "required_executables": list(required_executables),
        "transfer_limits": transfer_limits.model_dump(mode="json"),
        "runtime": runtime,
        "seccomp_sha256": seccomp_sha256,
        "toolchain_profile_fingerprint": toolchain_profile_fingerprint,
        "network": "none",
        "default_cwd": "/workspace",
        "host_mounts": (
            "verified_read_only_immutable_inputs"
            if immutable_input_projection_fingerprints
            else False
        ),
        "immutable_input_projection_fingerprints": list(immutable_input_projection_fingerprints),
        "immutable_input_runtime_compatibility_fingerprint": (
            immutable_input_runtime_compatibility_fingerprint
        ),
        "credential_mode": CredentialMode.TRUSTED_TOOL.value,
        "protected_directory_names": list(DOCKER_CODING_PROTECTED_DIRECTORY_NAMES),
        "source_excluded_directory_names": list(source_excluded_directory_names),
        "source_excluded_path_patterns": list(source_excluded_path_patterns),
        "sync_back": "revision_aware",
        "guest_git_baseline": "ephemeral" if git_baseline else "none",
    }
    if deferred:
        # Eager fingerprints stay byte-for-byte unchanged.
        material["materialization"] = "deferred"
    if evidence_toolchain_profile_fingerprint is not None:
        # A factory built from a neutral profile reports that profile to tools;
        # factories given a Docker profile keep their fingerprints unchanged.
        material["evidence_toolchain_profile_fingerprint"] = evidence_toolchain_profile_fingerprint
    if command_cleanup != "sandbox":
        # Container removal is the behaviour every earlier fingerprint
        # described, so it keeps them byte-for-byte unchanged. Keeping the
        # container changes the identity: a preserved session cannot resume
        # under different cleanup rules.
        material["command_cleanup"] = command_cleanup
    if workspace_setup_commands:
        # Factories without setup commands keep their earlier fingerprints.
        material["workspace_setup_commands_sha256"] = setup_commands_sha256(
            workspace_setup_commands
        )
    return (
        "sha256:"
        + sha256(canonical_durable_json_bytes(material, "docker_coding_configuration")).hexdigest()
    )


def _docker_coding_reconnect_metadata(
    *,
    container_id: str,
    configuration_fingerprint: str,
    image_fingerprint: str,
    toolchain_profile_fingerprint: str,
    allocation_id: str | None = None,
) -> dict[str, Any]:
    identity = {
        "version": 1,
        "kind": "docker_coding",
        "container_id": container_id,
        "configuration_fingerprint": configuration_fingerprint,
        "image_fingerprint": image_fingerprint,
        "toolchain_profile_fingerprint": toolchain_profile_fingerprint,
    }
    if allocation_id is not None:
        identity["allocation_id"] = require_durable_clean_nonblank(allocation_id, "allocation_id")
        identity["version"] = 2
    return {
        **identity,
        "allocation_fingerprint": sha256(
            canonical_durable_json_bytes(identity, "docker_coding_reconnect")
        ).hexdigest(),
    }


async def _run_toolchain_admission_probes(
    runner: DockerRunner,
    profile: DockerCodingToolchainProfile,
) -> None:
    """Run bounded probes only after exact final-container admission."""

    expected_uid, expected_gid = profile.runtime_user.split(":", 1)
    try:
        platform_result = await runner.exec(
            ExecCommand.process(
                "python3",
                "-c",
                (
                    "import os,platform,sys; "
                    "expected_cwd,uid,gid=sys.argv[1:4]; support=sys.argv[4:]; "
                    "ok=(os.getcwd()==expected_cwd and os.getuid()==int(uid) and "
                    "os.getgid()==int(gid) and all(os.path.exists(path) and "
                    "os.access(path,os.R_OK) for path in support)); "
                    "probe=os.path.join(expected_cwd,'.cayu-toolchain-write-probe'); "
                    "fd=os.open(probe,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600) if ok else -1; "
                    "os.close(fd) if fd>=0 else None; "
                    "os.unlink(probe) if fd>=0 else None; "
                    "sys.exit(73) if not ok else None; "
                    "machine={'x86_64':'amd64','aarch64':'arm64'}.get("
                    "platform.machine().lower(),platform.machine().lower()); "
                    "print(platform.system().lower()+'/'+machine)"
                ),
                profile.working_directory,
                expected_uid,
                expected_gid,
                *profile.read_only_support_paths,
            ),
            cwd=profile.working_directory,
            env=None,
            timeout_s=10,
            stdin=None,
            output_limit_bytes=4096,
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise DockerCodingToolchainError(
            "platform_probe_unavailable",
            "Docker coding toolchain platform could not be verified.",
        ) from None
    expected_platform = f"{profile.platform_os}/{profile.platform_architecture}\n"
    if (
        platform_result.exit_code != 0
        or platform_result.timed_out
        or platform_result.cancelled
        or platform_result.stdout_truncated
        or platform_result.stderr_truncated
        or platform_result.stdout != expected_platform
    ):
        raise DockerCodingToolchainError(
            "platform_mismatch",
            "Docker coding toolchain platform does not match its admitted profile.",
        )

    for probe in profile.admission_probes:
        try:
            result = await runner.exec(
                ExecCommand.process(*probe.argv),
                cwd=profile.working_directory,
                env=None,
                timeout_s=probe.timeout_seconds,
                stdin=None,
                output_limit_bytes=probe.max_output_bytes,
            )
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise DockerCodingToolchainError(
                "admission_probe_unavailable",
                "Docker coding toolchain admission probe could not settle.",
            ) from None
        if result.timed_out:
            raise DockerCodingToolchainError(
                "admission_probe_timeout",
                "Docker coding toolchain admission probe timed out.",
            )
        if (
            result.cancelled
            or result.stdout_truncated
            or result.stderr_truncated
            or result.exit_code not in probe.expected_exit_codes
        ):
            raise DockerCodingToolchainError(
                "admission_probe_mismatch",
                "Docker coding toolchain admission probe did not match its declaration.",
            )
        if probe.stdout_sha256 is not None:
            observed = "sha256:" + sha256(result.stdout.encode("utf-8")).hexdigest()
            if observed != probe.stdout_sha256:
                raise DockerCodingToolchainError(
                    "admission_probe_mismatch",
                    "Docker coding toolchain admission probe did not match its declaration.",
                )


def _unavailable_executables(runner: DockerRunner) -> tuple[str, ...]:
    """Executables (or probes) the runner's live check found unavailable."""

    evidence = runner.execution_capability_evidence()
    requirements = None if evidence is None else evidence.tool_requirements
    if requirements is None:
        return ()
    return tuple(
        item.executable for item in requirements.executables if item.state == "unavailable"
    )


@dataclass(slots=True)
class _DockerWarmSpare:
    runner: DockerRunner
    requirements_key: tuple[tuple[str, ...], tuple[str, ...]]


def _requirements_key(
    requirements: ExecutionRequirements,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(requirements.executable_names()),
        tuple(sorted(probe.fingerprint for probe in requirements.executable_probes())),
    )


class _DockerWarmSpareBackend:
    """The Docker side of the factory's warm spare pool.

    Spares come from the factory's exact cold-start call and pass the same
    toolchain admission probes on their own container. A claimed spare is
    renamed to the allocation's container name. When the session's tools need
    executables or probes the spare was not created with, the claim verifies
    them on that exact container through the strict reconnect that completion
    recovery uses.
    """

    def __init__(self, factory: DockerCodingEnvironmentFactory) -> None:
        self._factory = factory

    @staticmethod
    def owner_prefix() -> str:
        host = sha256(socket.gethostname().encode("utf-8")).hexdigest()[:8]
        return f"{_SPARE_NAME_PREFIX}{host}-"

    def base_requirements(self) -> ExecutionRequirements:
        return ExecutionRequirements.model_validate(
            {
                **ExecutionRequirements.trusted().model_dump(mode="python", warnings=False),
                "required_executables": tuple(sorted(self._factory.required_executables)),
            }
        )

    async def _docker(self, *arguments: str) -> tuple[int, str]:
        process = await asyncio.create_subprocess_exec(
            _require_docker(self._factory.docker_path),
            *arguments,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            # A stalled daemon must not hold a refill, handout or shutdown forever.
            async with asyncio.timeout(_WARM_SPARE_DOCKER_TIMEOUT_S):
                stdout, _ = await process.communicate()
        except BaseException:
            with suppress(ProcessLookupError):
                process.kill()
            with suppress(Exception):
                await asyncio.shield(process.wait())
            raise
        return process.returncode or 0, stdout.decode("utf-8", "replace")

    async def create_spare(self, name: str) -> _DockerWarmSpare:
        requirements = self.base_requirements()
        runner = await self._factory._create_or_recover_runner(
            name, immutable_mounts=(), requirements=requirements
        )
        try:
            # Same admission probes a cold start runs, on this exact container.
            await _run_toolchain_admission_probes(runner, self._factory.toolchain_profile)
        except BaseException as error:
            try:
                await runner.close()
            except Exception as close_error:
                keep_cleanup_owners(close_error, into=error)
            raise
        return _DockerWarmSpare(runner=runner, requirements_key=_requirements_key(requirements))

    async def spare_is_alive(self, spare: _DockerWarmSpare) -> bool:
        container_id = spare.runner.container_id
        if container_id is None or spare.runner.is_closed:
            return False
        code, state = await self._docker("inspect", "--format", "{{.State.Running}}", container_id)
        return code == 0 and state.strip() == "true"

    async def claim_spare(
        self, spare: _DockerWarmSpare, name: str, requirements: ExecutionRequirements
    ) -> _DockerWarmSpare:
        container_id = spare.runner.container_id
        if container_id is None:
            raise RuntimeError("The warm spare lost its exact container identity.")
        code, _ = await self._docker("rename", container_id, name)
        if code != 0:
            raise RuntimeError("Docker could not rename the warm spare.")
        key = _requirements_key(requirements)
        if spare.requirements_key == key:
            return spare
        # The session's tools need executables or probes the spare was not
        # created with: verify them on this exact container through the strict
        # reconnect that completion recovery uses. Any error there (a daemon
        # hiccup, a timeout) just raises; the pool removes this container and
        # the session cold-starts. Only an executable the check found
        # unavailable means the image cannot serve these requirements.
        runner = await self._factory._reconnect_runner(
            container_id, immutable_mounts=(), requirements=requirements
        )
        if _unavailable_executables(runner):
            # The pool removes this container through the spare's own runner.
            raise WarmSpareRequirementsUnsatisfied(
                "The warm spare's image lacks executables the session requires."
            )
        return _DockerWarmSpare(runner=runner, requirements_key=key)

    async def discard_spare(self, spare: _DockerWarmSpare) -> None:
        await spare.runner.close()

    async def list_spare_names(self, prefix: str) -> list[str]:
        code, listed = await self._docker(
            "ps", "-a", "--filter", f"name={prefix}", "--format", "{{.Names}}"
        )
        if code != 0:
            raise RuntimeError("Docker could not list warm spares.")
        return listed.split()

    async def remove_spare_named(self, name: str) -> None:
        await self._docker("rm", "-f", name)

    def remove_spares_at_exit(self, spares: list[_DockerWarmSpare]) -> None:
        """Remove idle spares synchronously at interpreter exit (bounded, best effort)."""

        container_ids = [spare.runner.container_id for spare in spares if spare.runner.container_id]
        if not container_ids:
            return
        subprocess.run(
            [_require_docker(self._factory.docker_path), "rm", "-f", *container_ids],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )


@dataclass(frozen=True)
class DockerCodingBackendOptions:
    """How the ``docker`` coding backend runs a neutral toolchain profile.

    ``image_identity`` is the exact image built for the profile.
    ``platform_architecture`` is needed unless the profile names one;
    ``restrictions`` and ``extra_admission_probes`` are Docker-only additions.
    With ``verify_local_image`` (the default) the backend checks, when it is
    built, that the local daemon holds exactly that image, so a stale or
    missing image fails at startup rather than in the first session.
    ``cancel_timeout_s`` and ``staging_capacity`` are passed to every factory
    the backend builds.
    """

    image_identity: DockerImageIdentity
    platform_architecture: Literal["amd64", "arm64"] | None = None
    restrictions: DockerWorkloadRestrictions | None = None
    extra_admission_probes: tuple[CodingAdmissionProbe, ...] = ()
    transfer_limits: DockerWorkspaceTransferLimits | None = None
    docker_path: str | None = None
    verify_local_image: bool = True
    cancel_timeout_s: float | None = None
    staging_capacity: SyncBindingStagingCapacity | None = None

    def __post_init__(self) -> None:
        if type(self.image_identity) is not DockerImageIdentity:
            raise TypeError("image_identity must be a DockerImageIdentity.")
        if self.staging_capacity is not None and not isinstance(
            self.staging_capacity, SyncBindingStagingCapacity
        ):
            raise TypeError("staging_capacity must be a SyncBindingStagingCapacity or None.")
        if type(self.verify_local_image) is not bool:
            raise TypeError("verify_local_image must be a bool.")
        if self.cancel_timeout_s is not None:
            validate_cancel_timeout(self.cancel_timeout_s)
        object.__setattr__(self, "extra_admission_probes", tuple(self.extra_admission_probes))


def verify_local_docker_image(
    image_identity: DockerImageIdentity,
    *,
    docker_path: str | None = None,
    timeout_s: float = 30.0,
) -> str:
    """Require the local daemon to hold exactly ``image_identity``; return the docker CLI."""

    docker = _require_docker(docker_path)
    try:
        inspected = subprocess.run(
            [docker, "image", "inspect", "--format", "{{.Id}}", image_identity.reference],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError("The Docker daemon could not be asked about the coding image.") from None
    observed = inspected.stdout.decode("ascii", errors="ignore").strip()
    if inspected.returncode != 0:
        raise RuntimeError(
            f"The Docker coding image {image_identity.reference} is not available locally; "
            "build it first."
        )
    if image_identity.content_digest is not None and observed != image_identity.content_digest:
        raise RuntimeError(
            f"The Docker coding image {image_identity.reference} does not match its recorded "
            "immutable ID; rebuild it or update the recorded identity."
        )
    return docker


_ORPHAN_REAP_DOCKER_TIMEOUT_S = 30


async def reap_orphaned_docker_coding_containers(
    *,
    docker_path: str | None = None,
    label: str | None = None,
) -> tuple[str, ...]:
    """Remove Docker coding containers whose process-local owner has exited.

    Returns the IDs of the removed containers. A container is removed only when
    all of these hold:

    - Its name starts with ``cayu-coding-`` and it carries the
      ``io.cayu.process-local-owner`` label. The Docker coding factory sets
      that label only on a container it creates for an allocation whose
      records end with the creating process: the application's session store
      does not outlive the process (the in-memory store, or SQLite
      ``:memory:``). No other process can resume, reconnect to or recover such
      an allocation.
    - :func:`cayu.environments.process_local_owner_exited` proves the owner
      gone: it ran under this kernel boot and in this PID namespace, and its
      process no longer runs (or its PID now belongs to a process with another
      start time). A live owner, another boot, host or PID namespace, an
      unreadable start time or a malformed label keeps the container.

    Containers of durable stores never carry the owner label, so this never
    touches them: their sessions may still be resumed or recovered, and
    ``CayuApp.recover_incomplete_sessions`` releases them through their
    allocation records. Warm spares are reaped by their own pool. ``label``
    (``key`` or ``key=value``) further restricts the candidates, for example to
    one test run's namespace.
    """

    docker = _require_docker(docker_path)
    filters = [
        "--filter",
        "name=cayu-coding-",
        "--filter",
        f"label={DOCKER_PROCESS_LOCAL_OWNER_LABEL}",
    ]
    if label is not None:
        filters += ["--filter", f"label={require_durable_clean_nonblank(label, 'label')}"]
    listed = await _run_docker(
        docker,
        [
            "ps",
            "-a",
            "--no-trunc",
            *filters,
            "--format",
            "{{.ID}}\t{{.Names}}\t{{.Label " + f'"{DOCKER_PROCESS_LOCAL_OWNER_LABEL}"' + "}}",
        ],
        timeout_s=_ORPHAN_REAP_DOCKER_TIMEOUT_S,
    )
    if listed.exit_code != 0 or listed.timed_out:
        raise RuntimeError("Docker could not list Docker coding containers.")
    orphans: list[str] = []
    for line in listed.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) != 3:
            continue
        container_id, name, owner = fields
        if (
            _CONTAINER_ID.fullmatch(container_id)
            and name.startswith("cayu-coding-")
            and not name.startswith(_SPARE_NAME_PREFIX)
            and process_local_owner_exited(owner)
        ):
            orphans.append(container_id)
    removed: list[str] = []
    for container_id in orphans:
        result = await _run_docker(
            docker,
            ["rm", "-f", container_id],
            timeout_s=_ORPHAN_REAP_DOCKER_TIMEOUT_S,
        )
        if result.exit_code == 0 and not result.timed_out:
            removed.append(container_id)
    return tuple(removed)


def docker_coding_backend(context: Any) -> Any:
    """Build the ``docker`` coding backend from a ``CodingBackendContext``."""

    from cayu.environments.coding_backends import (
        DOCKER_CODING_BACKEND,
        CodingBackend,
        CodingBackendContext,
    )

    if type(context) is not CodingBackendContext:
        raise TypeError("context must be a CodingBackendContext.")
    options = context.options
    if type(options) is not DockerCodingBackendOptions:
        raise ValueError(
            "The docker coding backend needs DockerCodingBackendOptions(image_identity=...) "
            "under options['docker']."
        )
    profile = context.toolchain_profile
    # Validate the combination once, before any workspace is registered.
    docker_profile = DockerCodingToolchainProfile.from_toolchain(
        profile,
        image_identity=options.image_identity,
        platform_architecture=options.platform_architecture,
        restrictions=options.restrictions,
        extra_admission_probes=options.extra_admission_probes,
    )
    docker_path = (
        verify_local_docker_image(options.image_identity, docker_path=options.docker_path)
        if options.verify_local_image
        else options.docker_path
    )

    def build_factory(
        source_workspace: LocalWorkspace,
        *,
        artifact_store: ArtifactStore | None = None,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope: KnowledgeAccessScope | None = None,
    ) -> DockerCodingEnvironmentFactory:
        return DockerCodingEnvironmentFactory(
            source_workspace=source_workspace,
            toolchain_profile=profile,
            image_identity=options.image_identity,
            platform_architecture=options.platform_architecture,
            restrictions=options.restrictions,
            extra_admission_probes=options.extra_admission_probes,
            artifact_store=artifact_store,
            knowledge_store=knowledge_store,
            knowledge_access_scope=knowledge_access_scope,
            transfer_limits=options.transfer_limits,
            docker_path=docker_path,
            cancel_timeout_s=options.cancel_timeout_s,
            staging_capacity=options.staging_capacity,
        )

    return CodingBackend(
        name=DOCKER_CODING_BACKEND,
        candidate="docker",
        toolchain_profile=profile,
        build_factory=build_factory,
        metadata={
            "execution_kind": "trusted_repository_docker",
            "image_fingerprint": options.image_identity.fingerprint,
            "toolchain_image_content_digest": options.image_identity.content_digest,
            "toolchain_platform": f"linux/{docker_profile.platform_architecture}",
        },
    )
