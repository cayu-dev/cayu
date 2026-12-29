"""Runtime wiring for virtual egress credentials.

See ``cayu guide untrusted-code`` for setup and examples.

Turns the egress library into a first-class, session-lifecycle-managed mode: a
``VirtualEgressEnvironmentFactory`` mints per-session grants, stands up the
broker + an adapter-enforced runner, and emits audit events; teardown (revoke +
remove runtime network resources + stop proxy) runs from the workspace binding's
``finalize`` hook that the runtime already calls at session end.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import itertools
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, TypeVar

from cayu._exception_groups import (
    add_exception_note_safely,
    exception_group_children,
    exception_tree_contains,
    set_exception_cause,
)
from cayu._task_wait import (
    ShieldedTaskOutcome,
    await_shielded_task_outcome,
    consume_pending_task_cancellation,
    restore_task_cancellation_requests,
    unexpected_child_cancellation_error,
)
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_metadata,
    copy_json_value,
    require_clean_nonblank,
)
from cayu._work_areas import WorkArea
from cayu._workspace_mutation import detached_workspace_mutation_process_signal
from cayu.artifacts import ArtifactStore
from cayu.egress import (
    ApprovedEgressDestination,
    CredentialKind,
    CredentialMode,
    EgressAdapterRegistry,
    EgressAuthorityBindingIdentity,
    EgressAuthorityCutoverNeedsAttention,
    EgressAuthorityCutoverRequest,
    EgressAuthorityCutoverResult,
    EgressAuthorityCutoverStrategy,
    EgressAuthorityIdentity,
    EgressAuthorityRenewalRequest,
    EgressAuthorityTransitionState,
    EgressBinding,
    EgressBindingLimitError,
    EgressCapabilityEvidence,
    EgressDecision,
    EgressError,
    EgressPolicy,
    EgressUpstream,
    InvalidEgressReconnectMetadataError,
    RunnerFinalizationResult,
    SandboxEgressAdapter,
    TransparentEgressBroker,
    UnsupportedEgressAdapter,
    UnsupportedEgressError,
    UnsupportedEgressReconnectError,
    VirtualCredentialGrant,
    VirtualCredentialRegistry,
    VirtualEgressRunnerRequest,
    build_egress_authority_identity,
)
from cayu.egress.adapter import (
    DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS,
    DEFAULT_SETUP_COMMAND_TIMEOUT_SECONDS,
    VirtualEgressAllocationPreparation,
    VirtualEgressAllocationReap,
    _await_bounded_cleanup_task,
)
from cayu.egress.authority import (
    EGRESS_AUTHORITY_MAX_BINDINGS,
    _copy_egress_authority_identity,
)
from cayu.egress.aws import AWS_PLACEHOLDER_SECRET, is_aws_credential_variable
from cayu.egress.broker import (
    DEFAULT_EGRESS_BROWSER_MAX_RESPONSE_BYTES,
    DEFAULT_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS,
    DEFAULT_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES,
    DEFAULT_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S,
    EgressResponseBufferBudget,
    _bounded_response_bytes,
    _bounded_timeout,
    _bounded_upstream_operations,
)
from cayu.egress.credential_kinds import (
    uses_virtual_credential_namespace,
    validate_credential_kind,
)
from cayu.egress.destinations import validate_approved_destinations
from cayu.egress.grants import _normalize_credential_destinations
from cayu.egress.transitions import (
    _EGRESS_AUTHORITY_PARKED_OUTCOMES,
    EgressAuthorityAdoptionHandler,
    EgressAuthorityAdoptionResult,
    EgressAuthorityTransitionConflict,
    EgressAuthorityTransitionCoordinator,
    EgressAuthorityTransitionRecord,
    _cutover_cancellation_requests,
    _egress_transition_fatal_signal,
    _parked_egress_authority_allocation_held,
    _runtime_egress_authority_adoption_result,
    egress_authority_owner_fingerprint,
)
from cayu.environments._cleanup_handoff import keep_cleanup_owners
from cayu.environments._setup_commands import validate_setup_command_timeout
from cayu.environments._setup_files import setup_files_sha256, validate_setup_files
from cayu.environments.admission import (
    _REQUIRED_LIVE_OBSERVATIONS,
    ExecutionAdmissionCandidate,
    ExecutionCapabilityEvidence,
    ExecutionEnvironmentAuthority,
    ExecutionToolRequirementEvidence,
    _copy_execution_admission_candidate,
)
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import (
    BoundWorkspace,
    NativeBinding,
    NoWorkspaceBinding,
    WorkspaceBinding,
    WorkspaceSnapshot,
    _binding_copies_back,
    _EnvironmentLifecycleBindAttempt,
    copy_workspace_snapshot,
)
from cayu.environments.factory import (
    EnvironmentAllocationContext,
    EnvironmentAllocationScope,
    EnvironmentAllocationState,
    EnvironmentAllocationUnsupportedError,
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    attach_environment_factory_cleanup_settlement_task,
    combine_environment_factory_cleanup_settlement_tasks,
    environment_factory_cleanup_settlement_task,
    environment_factory_cleanup_settlement_tasks,
)
from cayu.environments.shared_allocations import SharedSessionParts
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    event_with_execution_profile_fingerprint_authority,
)
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.runners._secrets import validate_runner_env_file_environment
from cayu.runners._subprocess import (
    copy_runner_env,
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
    Runner,
    RunnerBinaryStreamCapability,
    RunnerExecutionAdmissionObserver,
    RunnerInteractiveProcess,
    RunnerInteractiveProcessCapability,
    RunnerLifecycleState,
    RunnerWorkloadAuthority,
    RunnerWorkspaceCapabilityT,
    _clean_runner_preflight,
    _clear_preflight_traceback_frames,
    copy_exec_command,
    runner_pending_command_settlement_cancellation_safe,
    runner_workspace_mutation_settlement,
)
from cayu.runners.workloads import (
    BROWSER_FETCH_WORKLOAD_NAME,
    BROWSER_SESSION_WORKLOAD_NAME,
    PINNED_BROWSER_FETCH_WORKLOAD,
    PINNED_BROWSER_SESSION_WORKLOAD,
)
from cayu.runtime._binding_cleanup import (
    BindingFinalizeFailure,
    binding_finalize_explicit_cancellation,
    binding_finalize_fatal_signal,
    binding_finalize_workspace_output_committed,
    record_binding_finalize_failures,
)
from cayu.runtime.execution_identity import (
    ExecutionProfileBehaviorIdentity,
    copy_execution_profile_behavior_identity,
)
from cayu.sessions._invocation_scope import _current_session_interaction_id
from cayu.tools.base import ToolRunnerCapabilityRequirement
from cayu.vaults import SecretRedactor, SecretRef, SecretResolver
from cayu.workspaces import LocalWorkspace, RunnerBoundWorkspace, Workspace
from cayu.workspaces.revisions import (
    WorkspaceIdentity,
    WorkspaceRevisionObservation,
    WorkspaceRevisionObservationLimits,
    WorkspaceWriterIsolationEvidence,
    copy_bounded_workspace_revision_observation,
)

if TYPE_CHECKING:
    from cayu.sandbox_broker.client import SandboxRecord

EventEmitter = Callable[[Event], Awaitable[Event]]
VirtualEgressWorkspaceFactory = Callable[[Runner], Workspace | Awaitable[Workspace]]
VirtualEgressHostWorkspacePathFactory = Callable[[EnvironmentFactoryRequest], str]
VirtualEgressKnowledgeAccessScopeFactory = Callable[
    [EnvironmentFactoryRequest], KnowledgeAccessScope
]
_RollbackResultT = TypeVar("_RollbackResultT")

DEFAULT_SANDBOX_IMAGE = "python:3.12-slim"
VIRTUAL_EGRESS_RECONNECT_VERSION = 1
_FACTORY_CLEANUP_RETRY_INITIAL_BACKOFF_SECONDS = 0.05
_FACTORY_CLEANUP_RETRY_MAX_BACKOFF_SECONDS = 1.0
# The session CA certificate is public; a guest under another UID must read it.
_GUEST_CA_FILE_MODE = 0o644
_CREDENTIALLESS_EGRESS_AUTHORITY_FINGERPRINT = sha256(
    b"cayu.egress-credential-authority.v1\0credentialless"
).hexdigest()
# Optional per-request fields of ``EgressDecision``, carried in the event only when set.
_EGRESS_REQUEST_RECORD_FIELDS = (
    "credential",
    "aws_service",
    "aws_region",
    "aws_operation",
    "request_bytes",
    "response_bytes",
)
VIRTUAL_EGRESS_EVENT_TYPES = (
    EventType.CREDENTIAL_MODE_SELECTED,
    EventType.EGRESS_GRANT_MINTED,
    EventType.EGRESS_REQUEST_AUTHORIZED,
    EventType.EGRESS_REQUEST_DENIED,
    EventType.EGRESS_GRANT_REVOKED,
)


def _egress_credential_authority_fingerprint(ref: SecretRef) -> str:
    """Commit a secret reference identity without publishing any of its fields."""

    if type(ref) is not SecretRef:
        raise TypeError("Egress credential authority requires a SecretRef.")
    return sha256(
        b"cayu.egress-credential-authority.v1\0"
        + canonical_durable_json_bytes(
            ref.model_dump(mode="json"),
            "egress_credential_authority",
        )
    ).hexdigest()


@dataclass(frozen=True)
class VirtualCredentialSpec:
    """Declares one virtual credential the runner workload should present."""

    env_name: str
    secret: SecretRef
    # The exact hosts the credential may be presented to: normalized, deduplicated
    # and sorted. No suffix or wildcard: a provider's shared domain can include
    # hosts that other customers of the provider control.
    destinations: tuple[str, ...]
    policy_name: str
    credential_kind: CredentialKind = "stripe_bearer"
    ttl_seconds: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "destinations",
            tuple(
                sorted(
                    _normalize_credential_destinations(self.destinations, field_name="destinations")
                )
            ),
        )
        object.__setattr__(self, "credential_kind", validate_credential_kind(self.credential_kind))


_RECONNECT_COMMON_FIELDS = {
    "version",
    "runner_kind",
    "session_id",
    "environment_name",
    "capability",
}
_RECONNECT_OPTIONAL_FIELDS = {
    "allocation_fingerprint",
    "public_web_authority_fingerprint",
    "setup_files_sha256",
}
_SUPPORTED_RECONNECT_FIELDS = _RECONNECT_COMMON_FIELDS | _RECONNECT_OPTIONAL_FIELDS | {"identity"}
_UNSUPPORTED_RECONNECT_FIELDS = _RECONNECT_COMMON_FIELDS | _RECONNECT_OPTIONAL_FIELDS | {"reason"}
_REPLAYABLE_AUTHORITY_KEY_PARTS = {
    "auth",
    "authorization",
    "bearer",
    "cookie",
    "credential",
    "credentials",
    "passwd",
    "password",
    "secret",
    "secrets",
    "token",
    "tokens",
}
_REPLAYABLE_AUTHORITY_COMPACT_KEYS = {
    "accesstoken",
    "apikey",
    "caprivatekey",
    "presentedvalue",
    "privatekey",
    "proxyauthorization",
}


def _parse_reconnect_metadata(
    request: EnvironmentFactoryRequest,
    *,
    runner_kind: str,
    require_allocation_fingerprint: bool,
) -> dict[str, Any] | None:
    if type(require_allocation_fingerprint) is not bool:
        raise TypeError("require_allocation_fingerprint must be a bool.")
    metadata = request.reconnect_metadata
    if request.operation is EnvironmentFactoryOperation.RECONNECT and not metadata:
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress reconnect requires durable reconnect metadata; refusing to "
            "create a replacement environment during recovery."
        )
    if request.operation is EnvironmentFactoryOperation.CREATE and not metadata:
        return None
    fields = set(metadata)
    capability = metadata.get("capability")
    if capability == "supported":
        expected_fields = _SUPPORTED_RECONNECT_FIELDS
    elif capability == "unsupported":
        expected_fields = _UNSUPPORTED_RECONNECT_FIELDS
    else:
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress reconnect metadata capability must be supported or unsupported."
        )
    missing = (expected_fields - _RECONNECT_OPTIONAL_FIELDS) - fields
    unexpected = fields - expected_fields
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing {', '.join(sorted(missing))}")
        if unexpected:
            details.append(f"unexpected {', '.join(sorted(unexpected))}")
        raise InvalidEgressReconnectMetadataError(
            f"Virtual-egress reconnect metadata has an invalid schema ({'; '.join(details)})."
        )
    version = metadata["version"]
    if type(version) is not int or version != VIRTUAL_EGRESS_RECONNECT_VERSION:
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress reconnect metadata version is unsupported; "
            "the application must explicitly rebuild the environment."
        )
    if metadata["runner_kind"] != runner_kind:
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress reconnect metadata belongs to a different runner kind."
        )
    if metadata["environment_name"] != request.environment_name:
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress reconnect metadata belongs to a different environment."
        )
    if (
        request.operation is EnvironmentFactoryOperation.RECONNECT
        and capability == "supported"
        and require_allocation_fingerprint
        and "allocation_fingerprint" not in metadata
    ):
        raise InvalidEgressReconnectMetadataError(
            "Fresh-path virtual-egress reconnect metadata requires an allocation fingerprint."
        )
    if "allocation_fingerprint" in metadata:
        try:
            _validate_environment_fingerprint(metadata["allocation_fingerprint"])
        except (TypeError, ValueError) as exc:
            raise InvalidEgressReconnectMetadataError(
                "Virtual-egress reconnect metadata has an invalid allocation fingerprint."
            ) from exc
    if "setup_files_sha256" in metadata:
        try:
            _validate_environment_fingerprint(metadata["setup_files_sha256"])
        except (TypeError, ValueError) as exc:
            raise InvalidEgressReconnectMetadataError(
                "Virtual-egress reconnect metadata has an invalid setup_files_sha256."
            ) from exc
    identity: dict[str, Any] | None = None
    if capability == "supported":
        candidate_identity = metadata["identity"]
        if not isinstance(candidate_identity, dict) or not candidate_identity:
            raise InvalidEgressReconnectMetadataError(
                "Virtual-egress reconnect metadata identity must be a non-empty object."
            )
        _reject_replayable_authority(candidate_identity)
        identity = candidate_identity
    else:
        candidate_reason = metadata["reason"]
        if not isinstance(candidate_reason, str) or not candidate_reason.strip():
            raise InvalidEgressReconnectMetadataError(
                "Virtual-egress unsupported reconnect metadata requires a nonblank reason."
            )
    owner_session_id = metadata["session_id"]
    if request.operation is EnvironmentFactoryOperation.CREATE:
        if request.parent_session_id is not None and owner_session_id == request.parent_session_id:
            return None
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress create operations cannot attach reconnect metadata; use an "
            "explicit reconnect operation."
        )
    if owner_session_id != request.session_id:
        raise InvalidEgressReconnectMetadataError(
            "Virtual-egress reconnect metadata belongs to a different session."
        )
    if capability == "unsupported":
        raise UnsupportedEgressReconnectError(
            f"Runner {runner_kind!r} does not support virtual-egress reconnect. "
            "The application must explicitly rebuild the environment."
        )
    assert identity is not None
    return copy_durable_metadata(identity, "reconnect_metadata.identity")


def _build_reconnect_metadata(
    request: EnvironmentFactoryRequest,
    *,
    runner_kind: str,
    identity: dict[str, Any],
    supported: bool,
    allocation_fingerprint: str | None,
) -> dict[str, Any]:
    if not isinstance(identity, dict):
        raise TypeError("Egress adapter reconnect metadata must be a dictionary.")
    common: dict[str, Any] = {
        "version": VIRTUAL_EGRESS_RECONNECT_VERSION,
        "runner_kind": runner_kind,
        "session_id": request.session_id,
        "environment_name": request.environment_name,
    }
    if allocation_fingerprint is not None:
        common["allocation_fingerprint"] = _validate_environment_fingerprint(allocation_fingerprint)
    if not supported:
        return {
            **common,
            "capability": "unsupported",
            "reason": (
                f"Runner {runner_kind!r} does not support virtual-egress reconnect. "
                "The application must explicitly rebuild the environment."
            ),
        }
    if not identity:
        raise InvalidEgressReconnectMetadataError(
            f"Runner {runner_kind!r} declared reconnect support without durable identity."
        )
    copied_identity = copy_durable_metadata(identity, "adapter reconnect metadata")
    _reject_replayable_authority(copied_identity)
    return {
        **common,
        "capability": "supported",
        "identity": copied_identity,
    }


def _replacement_predecessor_identity(
    request: EnvironmentFactoryRequest,
    adapter: SandboxEgressAdapter,
) -> dict[str, Any] | None:
    predecessor = request.replacement_predecessor
    if not predecessor:
        return None
    if (
        predecessor.get("runner_kind") != adapter.runner_kind
        or predecessor.get("session_id") != request.session_id
        or predecessor.get("environment_name") != request.environment_name
    ):
        raise InvalidEgressReconnectMetadataError(
            "Replacement predecessor belongs to another runner, session, or environment."
        )
    if predecessor.get("capability") != "supported":
        return None
    identity = predecessor.get("identity")
    if not isinstance(identity, Mapping):
        raise InvalidEgressReconnectMetadataError("Replacement predecessor has no identity.")
    return adapter.validate_reconnect_metadata(identity)


def _copy_adapter_allocation_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    copied = copy_durable_metadata(dict(metadata), "adapter allocation metadata")
    try:
        _reject_replayable_authority(copied, path="adapter")
    except InvalidEgressReconnectMetadataError as exc:
        raise ValueError(
            "Egress adapter allocation metadata cannot contain replayable authority."
        ) from exc
    return copied


def _adapter_allocation_metadata(provider_metadata: Mapping[str, Any]) -> dict[str, Any]:
    metadata = provider_metadata.get("adapter", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("Virtual-egress allocation intent has malformed adapter metadata.")
    return _copy_adapter_allocation_metadata(metadata)


def _validate_environment_fingerprint(value: object) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("allocation_fingerprint must be a lowercase SHA-256 digest.")
    return value


def _reject_replayable_authority(value: Any, *, path: str = "identity") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key.strip())
            parts = tuple(part for part in re.split(r"[^A-Za-z0-9]+", separated.lower()) if part)
            compact = "".join(parts)
            if any(part in _REPLAYABLE_AUTHORITY_KEY_PARTS for part in parts) or any(
                marker in compact for marker in _REPLAYABLE_AUTHORITY_COMPACT_KEYS
            ):
                raise InvalidEgressReconnectMetadataError(
                    f"Virtual-egress reconnect metadata cannot contain replayable authority at "
                    f"{path}.{key}."
                )
            _reject_replayable_authority(item, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_replayable_authority(item, path=f"{path}[{index}]")


def _execution_profile_identity_with_setup_files(
    identity: ExecutionProfileBehaviorIdentity | None,
    setup_files_digest: str | None,
) -> ExecutionProfileBehaviorIdentity | None:
    """Fold staged setup-file digests into an explicit factory profile identity."""

    if identity is None or setup_files_digest is None:
        return identity
    combined = sha256(
        f"{identity.implementation_version}\0setup_files\0{setup_files_digest}".encode()
    ).hexdigest()
    return ExecutionProfileBehaviorIdentity(
        name=identity.name,
        behavior_version=identity.behavior_version,
        implementation_version=f"sha256:{combined}",
    )


def _virtual_egress_environment_authority(
    identity: ExecutionProfileBehaviorIdentity | None,
) -> ExecutionEnvironmentAuthority:
    """Bind one factory instance, or its explicit restart-stable declaration."""

    profile_identity = None
    if identity is not None:
        digest = sha256(
            "\0".join(
                (
                    identity.name,
                    identity.behavior_version,
                    identity.implementation_version,
                )
            ).encode("utf-8")
        ).hexdigest()
        profile_identity = f"profile_{digest}"
    return ExecutionEnvironmentAuthority(
        identity=f"process_{secrets.token_hex(24)}",
        profile_identity=profile_identity,
    )


class VirtualEgressEnvironmentFactory(EnvironmentFactory):
    """Per-session environment factory that enforces virtual egress.

    See ``cayu guide untrusted-code`` for setup and examples.

    ``create`` mints grants, builds a broker (wired to emit audit events),
    prepares the explicitly selected egress adapter, and returns an
    ``Environment`` whose runner is on the enforced network and whose binding
    tears everything down at session end. Omitted and unsupported selections
    fail at construction before per-session resources exist.

    Scope: virtual egress governs the **runner process** credential — the value
    the executed app can read. It does not govern MCP servers: ``McpServerSpec``
    ``secret_env``/``secret_headers`` are resolved *host-side* (into the MCP
    server subprocess or the host HTTP client), never injected into the runner,
    so they sit at the ``trusted_tool`` boundary and are outside this factory.

    Each session's broker takes these limits. ``max_active_upstream_operations``
    (default 64, at most 512) bounds its concurrent upstream requests; one more
    is answered with 503 ``upstream_capacity_exhausted``.
    ``upstream_max_response_bytes`` (default 256 MiB, at most 2 GiB) bounds one
    buffered response, which the broker holds in memory to scrub credentials, so
    ``response_buffer_budget`` must hold at least one. ``upstream_total_timeout_s``
    (default 3,600 s, at most 3,600 s) bounds one upstream request including its
    response body.

    Each of ``setup_commands`` may run for ``setup_command_timeout_s`` (default
    300 s); a failure names the command's exit code or timeout and ends with
    a masked tail of its output.

    ``setup_files`` stages host files or raw bytes at paths relative to the
    sandbox's working directory before the first setup command runs, as the
    user the sandbox runs as. They remain in the sandbox afterwards, and the
    egress policy does not change. Absolute or escaping paths, missing host
    files, combining ``setup_files`` with ``host_workspace_path`` or
    ``host_workspace_path_factory``, and adapters whose ``supports_setup_files``
    attribute is not true are refused at construction.

    ``environment`` sets fixed, non-secret variables in every sandbox: a region,
    a placeholder an SDK requires, a switch that turns a lookup off. They are
    added after the adapter's own variables and before the credentials'. A name
    that is also a credential's ``env_name``, or a value in the virtual
    credential namespace, is refused at construction; a name the adapter's
    binding also sets is refused when the sandbox is prepared.
    """

    def __init__(
        self,
        *,
        policies: Mapping[str, EgressPolicy],
        credentials: Sequence[VirtualCredentialSpec] = (),
        approved_destinations: Sequence[ApprovedEgressDestination] = (),
        public_web_policy: str | None = None,
        open_internet_policy: str | None = None,
        resolver: SecretResolver | None = None,
        image: str = DEFAULT_SANDBOX_IMAGE,
        setup_commands: Sequence[str] = (),
        setup_command_timeout_s: int = DEFAULT_SETUP_COMMAND_TIMEOUT_SECONDS,
        setup_files: Mapping[str, bytes | Path] | None = None,
        environment: Mapping[str, str] = MappingProxyType({}),
        adapter: SandboxEgressAdapter | None = None,
        adapter_registry: EgressAdapterRegistry | None = None,
        runner_kind: str | None = None,
        inner_binding: WorkspaceBinding | None = None,
        workspace_factory: VirtualEgressWorkspaceFactory | None = None,
        host_workspace_path: str | None = None,
        host_workspace_path_factory: VirtualEgressHostWorkspacePathFactory | None = None,
        artifact_store: ArtifactStore | None = None,
        knowledge_store: KnowledgeStore | None = None,
        knowledge_access_scope_factory: VirtualEgressKnowledgeAccessScopeFactory | None = None,
        event_emitter: EventEmitter | None = None,
        upstream: EgressUpstream | None = None,
        require_test_mode_credentials: bool = True,
        browser_max_response_bytes: int | None = None,
        response_buffer_budget: EgressResponseBufferBudget | None = None,
        max_active_upstream_operations: int = DEFAULT_EGRESS_MAX_ACTIVE_UPSTREAM_OPERATIONS,
        upstream_max_response_bytes: int = DEFAULT_EGRESS_UPSTREAM_MAX_RESPONSE_BYTES,
        upstream_total_timeout_s: float = DEFAULT_EGRESS_UPSTREAM_TOTAL_TIMEOUT_S,
        execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None,
        egress_authority_generation: int = 1,
        egress_authority_source: str | None = None,
        egress_authority_scope: str = "session",
        egress_policy_version: str | None = None,
    ) -> None:
        from cayu.egress.policy import OpenInternetEgressPolicy, PublicWebEgressPolicy

        if public_web_policy is not None and open_internet_policy is not None:
            raise ValueError("Pass either public_web_policy or open_internet_policy, not both.")
        self._public_web_policy = public_web_policy
        self._open_internet_policy = open_internet_policy
        # Public research and open internet egress both admit any public hostname
        # through one credentialless policy and share its durable reconnect rules.
        self._any_public_host_policy = public_web_policy or open_internet_policy
        if public_web_policy is not None:
            if type(policies.get(public_web_policy)) is not PublicWebEgressPolicy:
                raise ValueError("public_web_policy must name a PublicWebEgressPolicy.")
        elif any(type(policy) is PublicWebEgressPolicy for policy in policies.values()):
            raise ValueError("PublicWebEgressPolicy requires explicit public_web_policy admission.")
        if open_internet_policy is not None:
            if type(policies.get(open_internet_policy)) is not OpenInternetEgressPolicy:
                raise ValueError("open_internet_policy must name an OpenInternetEgressPolicy.")
        elif any(type(policy) is OpenInternetEgressPolicy for policy in policies.values()):
            raise ValueError(
                "OpenInternetEgressPolicy requires explicit open_internet_policy admission."
            )
        if self._any_public_host_policy is not None:
            mode = "Public research" if public_web_policy is not None else "Open internet egress"
            if credentials or resolver is not None or approved_destinations or len(policies) != 1:
                raise ValueError(f"{mode} requires a separate credentialless environment.")
            if upstream is not None:
                from cayu.egress.broker import HttpxUpstream

                if (
                    type(upstream) is not HttpxUpstream
                    or upstream._routes
                    or upstream._transport is not None
                ):
                    raise ValueError(f"{mode} cannot override upstream routing or transport.")
        if not credentials and not approved_destinations and self._any_public_host_policy is None:
            raise ValueError(
                "VirtualEgressEnvironmentFactory requires at least one credential or "
                "approved destination, or a public_web_policy or open_internet_policy."
            )
        if credentials and resolver is None:
            raise ValueError("Virtual-egress credentials require a secret resolver.")
        if adapter is not None and adapter_registry is not None:
            raise ValueError("Pass either adapter or adapter_registry, not both.")
        if adapter is not None:
            if isinstance(adapter, UnsupportedEgressAdapter):
                raise UnsupportedEgressError(
                    f"Runner {adapter.runner_kind!r} has no enforcing egress adapter."
                )
            if runner_kind is not None and adapter.runner_kind != runner_kind:
                raise ValueError(
                    f"Explicit adapter runner kind {adapter.runner_kind!r} does not match "
                    f"runner_kind {runner_kind!r}."
                )
            selected_runner_kind = adapter.runner_kind
        else:
            if runner_kind is None:
                raise ValueError(
                    "VirtualEgressEnvironmentFactory requires an explicit adapter or runner_kind."
                )
            selected_runner_kind = runner_kind
            if adapter_registry is None and selected_runner_kind != "docker":
                raise UnsupportedEgressError(
                    f"Runner {selected_runner_kind!r} has no built-in enforcing egress "
                    "adapter; pass an explicit adapter or adapter_registry."
                )
            if adapter_registry is not None:
                selected_adapter = adapter_registry.resolve(selected_runner_kind)
                if isinstance(selected_adapter, UnsupportedEgressAdapter):
                    raise UnsupportedEgressError(
                        f"Runner {selected_runner_kind!r} has no registered enforcing "
                        "egress adapter; refusing to fall back to Docker."
                    )
        duplicate_env_names = _duplicate_env_names(credentials)
        if duplicate_env_names:
            raise ValueError(
                "Virtual credential env_name values must be unique: "
                + ", ".join(duplicate_env_names)
            )
        self._resolver = resolver
        self._policies = dict(policies)
        self._credentials = tuple(credentials)
        self._approved_destinations = validate_approved_destinations(
            approved_destinations,
        )
        self._image = image
        self._setup_commands = tuple(setup_commands)
        self._setup_command_timeout_s = validate_setup_command_timeout(setup_command_timeout_s)
        self._setup_files = validate_setup_files(setup_files)
        self._setup_files_sha256 = setup_files_sha256(self._setup_files)
        self._environment = _validate_fixed_environment(environment, credentials)
        if selected_runner_kind == "docker":
            # Docker passes the overlay through an env file, which has no line breaks.
            validate_runner_env_file_environment(self._environment)
        self._adapter = adapter
        self._adapter_registry = adapter_registry
        self._runner_kind = selected_runner_kind
        if workspace_factory is not None and not callable(workspace_factory):
            raise TypeError("workspace_factory must be callable or None.")
        selected_workspace_modes = sum(
            value is not None
            for value in (workspace_factory, host_workspace_path, host_workspace_path_factory)
        )
        if selected_workspace_modes > 1:
            raise ValueError(
                "Pass only one of workspace_factory, host_workspace_path, or "
                "host_workspace_path_factory."
            )
        if host_workspace_path_factory is not None and not callable(host_workspace_path_factory):
            raise TypeError("host_workspace_path_factory must be callable or None.")
        if host_workspace_path is not None:
            if selected_runner_kind != "docker":
                raise UnsupportedEgressError(
                    "host_workspace_path is supported only by the Docker egress adapter."
                )
            if "\0" in host_workspace_path or not os.path.isabs(host_workspace_path):
                raise ValueError("host_workspace_path must be an absolute path.")
            host_workspace_path = os.path.realpath(host_workspace_path)
            if not os.path.isdir(host_workspace_path):
                raise ValueError("host_workspace_path must name an existing directory.")
        if host_workspace_path_factory is not None and selected_runner_kind != "docker":
            raise UnsupportedEgressError(
                "host_workspace_path_factory is supported only by the Docker egress adapter."
            )
        if self._setup_files and (
            host_workspace_path is not None or host_workspace_path_factory is not None
        ):
            raise ValueError(
                "setup_files cannot be combined with host_workspace_path or "
                "host_workspace_path_factory; place the files in the host directory directly."
            )
        self._workspace_factory = workspace_factory
        self._host_workspace_path = host_workspace_path
        self._host_workspace_path_factory = host_workspace_path_factory
        self._inner_binding = inner_binding or (
            NativeBinding()
            if workspace_factory is not None
            else (
                NativeBinding(default_path=host_workspace_path)
                if host_workspace_path is not None or host_workspace_path_factory is not None
                else NoWorkspaceBinding()
            )
        )
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore.")
        self._artifact_store = artifact_store
        if (knowledge_store is None) != (knowledge_access_scope_factory is None):
            raise ValueError(
                "knowledge_store and knowledge_access_scope_factory must be configured together."
            )
        if knowledge_access_scope_factory is not None and not callable(
            knowledge_access_scope_factory
        ):
            raise TypeError("knowledge_access_scope_factory must be callable or None.")
        self._knowledge_store = knowledge_store
        self._knowledge_access_scope_factory = knowledge_access_scope_factory
        self._emitter = event_emitter
        self._upstream = upstream
        self._require_test_mode = require_test_mode_credentials
        self._browser_max_response_bytes = (
            None
            if browser_max_response_bytes is None
            else _bounded_response_bytes(browser_max_response_bytes)
        )
        self._max_active_upstream_operations = _bounded_upstream_operations(
            max_active_upstream_operations
        )
        self._upstream_max_response_bytes = _bounded_response_bytes(upstream_max_response_bytes)
        self._upstream_total_timeout_s = _bounded_timeout(upstream_total_timeout_s)
        # Every broker this factory creates (one per session authority) draws on
        # one budget, so concurrent sandboxes share a single memory bound.
        if response_buffer_budget is None:
            response_buffer_budget = EgressResponseBufferBudget()
        elif not isinstance(response_buffer_budget, EgressResponseBufferBudget):
            raise TypeError("response_buffer_budget must be an EgressResponseBufferBudget.")
        largest_response = max(
            self._upstream_max_response_bytes,
            DEFAULT_EGRESS_BROWSER_MAX_RESPONSE_BYTES
            if self._browser_max_response_bytes is None
            else self._browser_max_response_bytes,
        )
        if response_buffer_budget.limit_bytes < largest_response:
            raise ValueError(
                "response_buffer_budget must hold at least one largest response "
                f"({largest_response} bytes)."
            )
        self._response_buffer_budget = response_buffer_budget
        adapter_for_authority = self._adapter or self._resolve_adapter(None)
        if self._setup_files and adapter_for_authority.supports_setup_files is not True:
            raise UnsupportedEgressError(
                f"Runner {self._runner_kind!r} egress adapter does not support staging setup_files."
            )
        self._execution_profile_identity = _execution_profile_identity_with_setup_files(
            copy_execution_profile_behavior_identity(execution_profile_identity),
            self._setup_files_sha256,
        )
        self._execution_environment_authority = _virtual_egress_environment_authority(
            self._execution_profile_identity
        )
        # One binding per host, so a single-host credential keeps the binding, and the
        # fingerprint, it always had. Credentials that differ only in their variable's
        # name are one authority, so the set is what the limit counts.
        credential_bindings = {
            EgressAuthorityBindingIdentity(
                destination=destination,
                policy_name=spec.policy_name,
                credential_kind=spec.credential_kind,
                credential_authority_fingerprint=(
                    _egress_credential_authority_fingerprint(spec.secret)
                ),
            )
            for spec in self._credentials
            for destination in spec.destinations
        }
        approved_bindings = {
            EgressAuthorityBindingIdentity(
                destination=destination.destination,
                policy_name=destination.policy_name,
                credential_kind="credentialless",
                credential_authority_fingerprint=_CREDENTIALLESS_EGRESS_AUTHORITY_FINGERPRINT,
            )
            for destination in self._approved_destinations
        }
        if len(credential_bindings) + len(approved_bindings) > EGRESS_AUTHORITY_MAX_BINDINGS:
            raise EgressBindingLimitError(
                credential_bindings=len(credential_bindings),
                approved_destination_bindings=len(approved_bindings),
                limit=EGRESS_AUTHORITY_MAX_BINDINGS,
            )
        authority_source = egress_authority_source
        policy_version = egress_policy_version
        if self._execution_profile_identity is not None:
            authority_source = authority_source or self._execution_profile_identity.name
            policy_version = policy_version or ":".join(
                (
                    self._execution_profile_identity.behavior_version,
                    self._execution_profile_identity.implementation_version,
                )
            )
        self._egress_authority_identity = build_egress_authority_identity(
            policies=self._policies,
            bindings=(*credential_bindings, *approved_bindings),
            generation=egress_authority_generation,
            authority_source=authority_source or "cayu:virtual-egress-factory:v1",
            authority_scope=egress_authority_scope,
            policy_version=policy_version or "cayu:virtual-egress-policy:v1",
            runner_kind=self._runner_kind,
            cutover_strategy=adapter_for_authority.egress_authority_cutover_strategy,
        )

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return the application declaration for this configured egress factory."""

        return self._execution_profile_identity

    @property
    def egress_authority_identity(self) -> EgressAuthorityIdentity:
        """Return the secret-free authority proposed for the next invocation."""

        return _copy_egress_authority_identity(self._egress_authority_identity)

    @property
    def egress_authority_follows_allocation(self) -> bool:
        """Every grant comes from this factory's fixed credentials, policies and destinations.

        One broker and one grant set serve each allocation, and the resolver is
        asked by grant, never by session, so a session sharing the allocation
        holds the authority its own ``create()`` would have minted. Audit and
        grant events go to ``request.event_session``.
        """

        return True

    async def adopt_authority(
        self,
        *,
        factory_result: EnvironmentFactoryResult,
        authorized: EgressAuthorityTransitionRecord,
        coordinator: EgressAuthorityTransitionCoordinator,
        owner_token: str,
        agent_name: str = "agent",
        execution_profile_fingerprint: str | None = None,
    ) -> EgressAuthorityAdoptionResult:
        """Install this factory's target authority on one parked live environment.

        The caller supplies the trusted profile decision converted to ``authorized``
        and a coordinator backed by the logical session's durable ``SessionStore``.
        This method owns target credentials, fences all new runner work, rotates the
        backend path, transfers cleanup ownership, and reopens work only after the
        exact active receipt is durable.
        """

        if type(factory_result) is not EnvironmentFactoryResult:
            raise TypeError("Egress authority adoption requires an owned EnvironmentFactoryResult.")
        environment = factory_result.environment
        if type(authorized) is not EgressAuthorityTransitionRecord:
            raise TypeError("authorized must be EgressAuthorityTransitionRecord.")
        if not isinstance(coordinator, EgressAuthorityTransitionCoordinator):
            raise TypeError("coordinator must be EgressAuthorityTransitionCoordinator.")
        managed_runner = environment.runner
        if not isinstance(managed_runner, _EgressManagedRunner):
            raise TypeError("Egress authority adoption requires a live Cayu-managed runner.")
        if authorized.target_authority != self._egress_authority_identity:
            raise ValueError("Target factory does not match the authorized egress generation.")
        owner_fingerprint = egress_authority_owner_fingerprint(owner_token)
        if authorized.owner_fingerprint != owner_fingerprint:
            raise ValueError("Egress authority adoption owner does not match authorization.")
        if managed_runner._adapter.runner_kind != self._runner_kind:
            raise ValueError("Egress authority adoption cannot change the live runner kind.")
        if (
            managed_runner._session_id != authorized.session_id
            or managed_runner._environment_name != authorized.environment_name
        ):
            raise ValueError("Egress authority adoption belongs to another session or environment.")
        reconnect_fingerprint = factory_result.reconnect_metadata.get("allocation_fingerprint")
        if (
            reconnect_fingerprint != authorized.source_environment_fingerprint
            or managed_runner._environment_fingerprint != authorized.source_environment_fingerprint
        ):
            raise EgressAuthorityTransitionConflict(
                "Egress authority adoption cannot substitute a fresh backend allocation."
            )
        _require_no_binding_environment_collision(
            managed_runner._egress_binding.env, self._environment
        )

        persisted = await coordinator.authorize(authorized)
        if persisted.state is EgressAuthorityTransitionState.REFUSED:
            raise EgressAuthorityTransitionConflict(
                "A refused egress transition cannot transfer an invocation environment."
            )
        if persisted.state in {
            EgressAuthorityTransitionState.INSTALLING,
            EgressAuthorityTransitionState.AMBIGUOUS,
            EgressAuthorityTransitionState.ACTIVE,
        }:
            active = await managed_runner._reconcile_egress_authority(
                coordinator=coordinator,
                authorized=persisted,
                owner_token=owner_token,
                target_authority=self._egress_authority_identity,
            )
            result = _runtime_egress_authority_adoption_result(
                transition=active,
                factory_result=factory_result,
                coordinator=coordinator,
            )
            # The sealed handoff proves the exact active target before the
            # retained runner acquires this factory's admission authority.
            self._bind_adopted_authority(factory_result, managed_runner)
            await self._emit_adopted_grant_events(
                factory_result=factory_result,
                grants=managed_runner._egress_grants,
                agent_name=agent_name,
                execution_profile_fingerprint=execution_profile_fingerprint,
            )
            return result
        registry = VirtualCredentialRegistry()
        grants = tuple(
            registry.mint(
                session_id=authorized.session_id,
                env_name=spec.env_name,
                secret=spec.secret,
                destinations=spec.destinations,
                credential_kind=spec.credential_kind,
                policy_name=spec.policy_name,
                ttl_seconds=spec.ttl_seconds,
            )
            for spec in self._credentials
        )
        audit = _EgressAuditBridge(
            loop=asyncio.get_running_loop(),
            emitter=self._emitter,
            session_id=managed_runner._audit._session_id
            if managed_runner._audit
            else authorized.session_id,
            interaction_id=_current_session_interaction_id(
                managed_runner._audit._session_id
                if managed_runner._audit
                else authorized.session_id
            ),
            agent_name=require_clean_nonblank(agent_name, "agent_name"),
            environment_name=authorized.environment_name,
            execution_profile_fingerprint=execution_profile_fingerprint,
        )
        broker = TransparentEgressBroker(
            registry=registry,
            resolver=self._resolver,
            policies=self._policies,
            approved_destinations=self._approved_destinations,
            public_web_policy=self._public_web_policy,
            open_internet_policy=self._open_internet_policy,
            upstream=self._upstream,
            audit=audit,
            require_test_mode_credentials=self._require_test_mode,
            browser_max_response_bytes=self._browser_max_response_bytes,
            response_buffer_budget=self._response_buffer_budget,
            max_active_upstream_operations=self._max_active_upstream_operations,
            upstream_max_response_bytes=self._upstream_max_response_bytes,
            upstream_total_timeout_s=self._upstream_total_timeout_s,
        )
        revoker = _EgressAuthorityRevoker(grants=grants, broker=broker)
        target_credential_env = _guest_environment(self._environment, grants)
        target_egress_destinations = _ordered_destinations(
            grants,
            self._approved_destinations,
            self._any_public_host_policy,
        )
        target_redactor = SecretRedactor(tuple(grant.presented_value for grant in grants))
        if persisted.state is not EgressAuthorityTransitionState.AUTHORIZED:
            raise EgressAuthorityTransitionConflict(
                "Egress authority adoption has an unsupported durable state."
            )
        active = await managed_runner._adopt_egress_authority(
            coordinator=coordinator,
            authorized=persisted,
            owner_token=owner_token,
            target_authority=self._egress_authority_identity,
            target_broker=broker,
            target_grants=grants,
            target_credential_env=target_credential_env,
            target_egress_destinations=target_egress_destinations,
            target_revoker=revoker,
            target_redactor=target_redactor,
            target_audit=audit,
        )
        result = _runtime_egress_authority_adoption_result(
            transition=active,
            factory_result=factory_result,
            coordinator=coordinator,
        )
        # Preserve the allocation while rebinding its verified target owner.
        self._bind_adopted_authority(factory_result, managed_runner)
        await self._emit_adopted_grant_events(
            factory_result=factory_result,
            grants=grants,
            agent_name=agent_name,
            execution_profile_fingerprint=execution_profile_fingerprint,
        )
        return result

    async def _emit_adopted_grant_events(
        self,
        *,
        factory_result: EnvironmentFactoryResult,
        grants: Sequence[VirtualCredentialGrant],
        agent_name: str,
        execution_profile_fingerprint: str | None,
    ) -> None:
        binding = factory_result.environment.binding
        if not isinstance(binding, _EgressTeardownBinding):
            raise EgressAuthorityTransitionConflict(
                "Egress authority adoption requires its managed teardown binding."
            )
        await binding.emit_adopted_grant_events(
            grants=grants,
            runner_kind=self._runner_kind,
            agent_name=agent_name,
            execution_profile_fingerprint=execution_profile_fingerprint,
            approved_destination_count=len(self._approved_destinations),
        )

    def _bind_adopted_authority(
        self,
        factory_result: EnvironmentFactoryResult,
        managed_runner: _EgressManagedRunner,
    ) -> None:
        # Called only after sealing the adapter-verified active handoff. Retain
        # the exact result/allocation while advancing its reconnect authority.
        if self._any_public_host_policy is not None:
            factory_result.reconnect_metadata["public_web_authority_fingerprint"] = (
                self._egress_authority_identity.fingerprint
            )
        else:
            factory_result.reconnect_metadata.pop("public_web_authority_fingerprint", None)
        binding = factory_result.environment.binding
        if not isinstance(binding, _EgressTeardownBinding):
            raise EgressAuthorityTransitionConflict(
                "Egress authority adoption requires its managed teardown binding."
            )
        managed_runner._fixed_environment = self._environment
        binding.replace_authority_resources(
            grants=managed_runner._egress_grants,
            redactor=managed_runner._output_redactor,
            audit=managed_runner._audit,
            emitter=self._emitter,
            agent_name=binding._agent_name,
            execution_profile_fingerprint=binding._execution_profile_fingerprint,
        )
        managed_runner._execution_environment_authority = self._execution_environment_authority

    async def renew_parked_authority(
        self,
        *,
        factory_result: EnvironmentFactoryResult,
        expected_authority: EgressAuthorityIdentity,
        session_id: str,
        environment_name: str,
        agent_name: str,
        execution_profile_fingerprint: str | None,
    ) -> None:
        """Renew revoked grants and verify an unchanged parked authority in place."""

        if type(factory_result) is not EnvironmentFactoryResult:
            raise TypeError("Egress authority renewal requires an owned factory result.")
        if expected_authority != self._egress_authority_identity:
            raise EgressAuthorityTransitionConflict(
                "The registered factory cannot renew a different egress authority."
            )
        managed_runner = factory_result.environment.runner
        if not isinstance(managed_runner, _EgressManagedRunner):
            raise EgressAuthorityTransitionConflict(
                "Egress authority renewal requires a live Cayu-managed runner."
            )
        if (
            managed_runner._session_id != session_id
            or managed_runner._environment_name != environment_name
            or managed_runner._adapter.runner_kind != self._runner_kind
        ):
            raise EgressAuthorityTransitionConflict(
                "Egress authority renewal belongs to another session environment."
            )
        _require_no_binding_environment_collision(
            managed_runner._egress_binding.env, self._environment
        )
        registry = VirtualCredentialRegistry()
        grants = tuple(
            registry.mint(
                session_id=session_id,
                env_name=spec.env_name,
                secret=spec.secret,
                destinations=spec.destinations,
                credential_kind=spec.credential_kind,
                policy_name=spec.policy_name,
                ttl_seconds=spec.ttl_seconds,
            )
            for spec in self._credentials
        )
        audit = managed_runner._audit
        if audit is None:
            raise EgressAuthorityTransitionConflict(
                "Egress authority renewal requires its live audit bridge."
            )
        agent_name = require_clean_nonblank(agent_name, "agent_name")
        broker = managed_runner._authority_revoker._broker
        revoker = _EgressAuthorityRevoker(grants=grants, broker=broker)
        destinations = _ordered_destinations(
            grants, self._approved_destinations, self._any_public_host_policy
        )
        await managed_runner._renew_egress_authority(
            authority=expected_authority,
            target_grants=grants,
            target_credential_env=_guest_environment(self._environment, grants),
            target_egress_destinations=destinations,
            target_revoker=revoker,
            target_redactor=SecretRedactor(tuple(grant.presented_value for grant in grants)),
            target_audit=audit,
        )
        audit._emitter = self._emitter
        audit._interaction_id = _current_session_interaction_id(audit._session_id)
        audit._agent_name = agent_name
        audit._execution_profile_fingerprint = execution_profile_fingerprint
        self._bind_adopted_authority(factory_result, managed_runner)
        await self._emit_adopted_grant_events(
            factory_result=factory_result,
            grants=grants,
            agent_name=agent_name,
            execution_profile_fingerprint=execution_profile_fingerprint,
        )

    def execution_environment_authority(self) -> ExecutionEnvironmentAuthority:
        """Return the exact factory authority every managed runner preserves."""

        return self._execution_environment_authority

    def execution_admission_candidate(
        self,
        request: EnvironmentFactoryRequest,
    ) -> ExecutionAdmissionCandidate:
        """Publish adapter-owned declarations without creating provider resources."""

        adapter = self._adapter or self._resolve_adapter(asyncio.get_running_loop())
        return ExecutionAdmissionCandidate(
            candidate=adapter.runner_kind,
            evidence=adapter.execution_admission_evidence_for(request.execution_requirements),
        )

    def construction_admission_candidate(self) -> ExecutionAdmissionCandidate:
        """Declare the selected adapter's pre-create capabilities at app setup."""

        adapter = self._adapter or self._resolve_adapter(None)
        return ExecutionAdmissionCandidate(
            candidate=adapter.runner_kind,
            evidence=adapter.execution_capability_evidence(),
        )

    def workload_authority(self, name: str):
        """Bind the factory to the exact workload its runners are proven to carry.

        Docker binds by the exact selected image. Other runner kinds bind only
        when their adapter declares a workload that runner creation verifies.
        """

        if self._runner_kind != "docker":
            adapter = self._adapter or self._resolve_adapter(None)
            declare = getattr(adapter, "declared_workload_authority", None)
            if not callable(declare):
                return None
            authority = declare(name, image=self._image)
            return authority if type(authority) is RunnerWorkloadAuthority else None
        if (
            name == BROWSER_FETCH_WORKLOAD_NAME
            and self._image == PINNED_BROWSER_FETCH_WORKLOAD.image
        ):
            return PINNED_BROWSER_FETCH_WORKLOAD
        if (
            name == BROWSER_SESSION_WORKLOAD_NAME
            and self._image == PINNED_BROWSER_SESSION_WORKLOAD.image
        ):
            return PINNED_BROWSER_SESSION_WORKLOAD
        return None

    @property
    def configured_artifact_store(self) -> ArtifactStore | None:
        """Return the stable store copied into every materialized environment."""

        return self._artifact_store

    @property
    def attaches_session_parts(self) -> bool:
        """Sessions sharing an allocation each get their own knowledge scope."""

        return True

    async def attach_session_parts(
        self,
        request: EnvironmentFactoryRequest,
        shared: EnvironmentFactoryResult,
    ) -> SharedSessionParts:
        """Return this factory's stores with ``request``'s own knowledge scope.

        ``knowledge_access_scope_factory`` is asked with the attaching
        session's request, as ``create()`` would ask it, so a session sharing
        the sandbox never reads knowledge under another session's scope.
        """

        del shared
        return SharedSessionParts(
            artifact_store=self._artifact_store,
            knowledge_store=self._knowledge_store,
            knowledge_access_scope=(
                None
                if self._knowledge_access_scope_factory is None
                else self._knowledge_access_scope_factory(request)
            ),
        )

    def allocation_scope(
        self,
        request: EnvironmentFactoryRequest,
    ) -> EnvironmentAllocationScope | None:
        adapter = self._adapter or self._resolve_adapter(asyncio.get_running_loop())
        if request.operation is not EnvironmentFactoryOperation.CREATE:
            return None
        process_external_allocation = adapter.process_external_allocation
        if type(process_external_allocation) is not bool:
            raise EnvironmentAllocationUnsupportedError(
                f"Runner {adapter.runner_kind!r} must explicitly classify whether "
                "creation allocates a process-external provider resource."
            )
        if not process_external_allocation:
            return None
        provider = adapter.allocation_provider
        generation = adapter.allocation_adapter_generation
        if (
            type(provider) is not str
            or type(generation) is not str
            or type(adapter).create_or_recover_runner
            is SandboxEgressAdapter.create_or_recover_runner
        ):
            raise EnvironmentAllocationUnsupportedError(
                f"Runner {adapter.runner_kind!r} cannot allocate safely because its "
                "provider adapter does not support durable create-or-lookup recovery."
            )
        return EnvironmentAllocationScope(
            provider=provider,
            adapter_generation=generation,
        )

    @staticmethod
    def _require_remote_allocation_supported(
        request: EnvironmentFactoryRequest,
        adapter: SandboxEgressAdapter,
        *,
        allocation: EnvironmentAllocationContext | None,
    ) -> None:
        if request.operation is not EnvironmentFactoryOperation.CREATE:
            return
        process_external_allocation = adapter.process_external_allocation
        if type(process_external_allocation) is not bool:
            raise EnvironmentAllocationUnsupportedError(
                f"Runner {adapter.runner_kind!r} must explicitly classify whether "
                "creation allocates a process-external provider resource."
            )
        if process_external_allocation and allocation is None:
            raise EnvironmentAllocationUnsupportedError(
                f"Runner {adapter.runner_kind!r} cannot allocate safely because its "
                "provider adapter does not support durable create-or-lookup recovery "
                "outside the runtime allocation coordinator."
            )

    async def is_allocation_disposed(self, request: EnvironmentFactoryRequest) -> bool:
        adapter = self._adapter or self._resolve_adapter(asyncio.get_running_loop())
        if not adapter.supports_reconnect:
            return False
        identity = _parse_reconnect_metadata(
            request,
            runner_kind=adapter.runner_kind,
            require_allocation_fingerprint=(
                adapter.egress_authority_cutover_strategy
                is EgressAuthorityCutoverStrategy.FRESH_AUTHORITY_PATH
            ),
        )
        if identity is None:
            return False
        return await adapter.is_allocation_disposed(adapter.validate_reconnect_metadata(identity))

    def is_reconnect_error_retryable(
        self,
        request: EnvironmentFactoryRequest,
        error: BaseException,
    ) -> bool | None:
        del request
        adapter = self._adapter or self._resolve_adapter(None)
        return adapter.is_reconnect_error_retryable(error)

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        return await self._create(request, allocation=None)

    async def create_recoverable(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> EnvironmentFactoryResult:
        if not isinstance(allocation, EnvironmentAllocationContext):
            raise TypeError("Recoverable virtual egress requires an allocation context.")
        if allocation.state is EnvironmentAllocationState.UNPREPARED:
            adapter = self._adapter or self._resolve_adapter(asyncio.get_running_loop())
            provider_metadata: dict[str, Any] = {
                "runner_kind": self._runner_kind,
                "allocation_marker": allocation.intent.allocation_id,
            }
            adapter_metadata = await adapter.prepare_allocation_metadata(
                VirtualEgressAllocationPreparation(
                    allocation_id=allocation.intent.allocation_id,
                    session_id=request.session_id,
                    environment_name=request.environment_name,
                    image=self._image,
                    predecessor_identity=_replacement_predecessor_identity(request, adapter),
                )
            )
            if type(adapter_metadata) is not dict:
                raise TypeError("Egress adapter allocation metadata must be a dict.")
            if adapter_metadata:
                # Existing adapters keep their established two-key intent shape.
                provider_metadata["adapter"] = _copy_adapter_allocation_metadata(adapter_metadata)
            await allocation.prepare(provider_metadata)
        return await self._create(request, allocation=allocation)

    async def reap_allocation(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> None:
        if not isinstance(allocation, EnvironmentAllocationContext):
            raise TypeError("Virtual-egress cleanup requires an allocation context.")
        adapter = self._adapter or self._resolve_adapter(asyncio.get_running_loop())
        intent = allocation.intent
        if (
            request.operation is not EnvironmentFactoryOperation.CREATE
            or intent.session_id != request.session_id
            or intent.environment_name != request.environment_name
            or intent.scope != self.allocation_scope(request)
            or intent.provider_metadata.get("runner_kind") != adapter.runner_kind
            or intent.provider_metadata.get("allocation_marker") != intent.allocation_id
        ):
            raise ValueError("Virtual-egress cleanup allocation authority changed.")
        if allocation.state is EnvironmentAllocationState.REAPED:
            return
        if allocation.state is EnvironmentAllocationState.PREPARED:
            # Fencing a never-dispatched intent atomically precludes dispatch.
            await allocation.mark_reaping()
        if not allocation.dispatch_precluded:
            if allocation.state not in {
                EnvironmentAllocationState.DISPATCHED,
                EnvironmentAllocationState.ACKNOWLEDGED,
                EnvironmentAllocationState.REAPING,
            }:
                raise RuntimeError("Virtual-egress cleanup found an unreapable allocation state.")
            acknowledged = allocation.acknowledged_reconnect_metadata
            acknowledged_identity: dict[str, Any] | None = None
            if acknowledged is not None:
                if acknowledged.get("capability") == "supported":
                    acknowledged_identity = adapter.validate_reconnect_metadata(
                        acknowledged.get("identity", {})
                    )
                else:
                    acknowledged_identity = {}
            if not await allocation.mark_reaping():
                # Publication won the fence; the published owner disposes it.
                return
            await adapter.reap_allocation(
                VirtualEgressAllocationReap(
                    allocation_id=intent.allocation_id,
                    session_id=intent.session_id,
                    environment_name=intent.environment_name,
                    image=self._image,
                    allocation_metadata=_adapter_allocation_metadata(intent.provider_metadata),
                    acknowledged_identity=acknowledged_identity,
                )
            )
        await allocation.mark_reaped()

    async def _create(
        self,
        request: EnvironmentFactoryRequest,
        *,
        allocation: EnvironmentAllocationContext | None,
    ) -> EnvironmentFactoryResult:
        loop = asyncio.get_running_loop()
        adapter = self._adapter or self._resolve_adapter(loop)
        runner_kind = adapter.runner_kind
        if self._setup_files and adapter.supports_setup_files is not True:
            raise UnsupportedEgressError(
                f"Runner {runner_kind!r} egress adapter does not support staging setup_files."
            )
        self._require_remote_allocation_supported(
            request,
            adapter,
            allocation=allocation,
        )
        raw_configuration = adapter.configuration_metadata()
        if type(raw_configuration) is not dict:
            raise TypeError("Egress adapter configuration_metadata must return a dict.")
        configuration_metadata = copy_json_value(
            raw_configuration,
            "egress_configuration",
        )
        if request.operation is EnvironmentFactoryOperation.RECONNECT:
            stored_public_authority = request.reconnect_metadata.get(
                "public_web_authority_fingerprint"
            )
            expected_public_authority = (
                self._egress_authority_identity.fingerprint
                if self._any_public_host_policy is not None
                else None
            )
            if stored_public_authority != expected_public_authority:
                raise InvalidEgressReconnectMetadataError(
                    "Public-web reconnect authority fingerprint changed or is missing."
                )
            stored_setup_files = request.reconnect_metadata.get("setup_files_sha256")
            if stored_setup_files != self._setup_files_sha256:
                raise InvalidEgressReconnectMetadataError(
                    "Virtual-egress reconnect setup_files digest changed or is missing."
                )
        reconnect_identity = _parse_reconnect_metadata(
            request,
            runner_kind=runner_kind,
            require_allocation_fingerprint=(
                adapter.egress_authority_cutover_strategy
                is EgressAuthorityCutoverStrategy.FRESH_AUTHORITY_PATH
            ),
        )
        if reconnect_identity is not None:
            reconnect_identity = adapter.validate_reconnect_metadata(reconnect_identity)
        registry = VirtualCredentialRegistry()
        grants = [
            registry.mint(
                session_id=request.session_id,
                env_name=spec.env_name,
                secret=spec.secret,
                destinations=spec.destinations,
                credential_kind=spec.credential_kind,
                policy_name=spec.policy_name,
                ttl_seconds=spec.ttl_seconds,
            )
            for spec in self._credentials
        ]

        audit = _EgressAuditBridge(
            loop=loop,
            emitter=self._emitter,
            session_id=request.event_session,
            interaction_id=request.interaction_id,
            agent_name=request.agent_name,
            environment_name=request.environment_name,
            execution_profile_fingerprint=request.execution_profile_fingerprint,
        )
        broker = TransparentEgressBroker(
            registry=registry,
            resolver=self._resolver,
            policies=self._policies,
            approved_destinations=self._approved_destinations,
            public_web_policy=self._public_web_policy,
            open_internet_policy=self._open_internet_policy,
            upstream=self._upstream,
            audit=audit,
            require_test_mode_credentials=self._require_test_mode,
            browser_max_response_bytes=self._browser_max_response_bytes,
            response_buffer_budget=self._response_buffer_budget,
            max_active_upstream_operations=self._max_active_upstream_operations,
            upstream_max_response_bytes=self._upstream_max_response_bytes,
            upstream_total_timeout_s=self._upstream_total_timeout_s,
        )
        authority_revoker = _EgressAuthorityRevoker(
            grants=grants,
            broker=broker,
        )

        # From here on, adapter.prepare may return resources (proxy thread +
        # docker network + sidecar) before workspace binding/finalization is
        # guaranteed. Guard the whole handoff so the factory owns cleanup until
        # the returned Environment owns it.
        binding: EgressBinding | None = None
        ca_dir: str | None = None
        runner: Runner | None = None
        managed_runner: _EgressManagedRunner | None = None
        workspace: Workspace | None = None
        capability_metadata: dict[str, Any]
        host_workspace_path = self._resolve_host_workspace_path(request)
        try:
            if reconnect_identity is None:
                binding = await adapter.prepare(
                    session_id=request.session_id,
                    grants=grants,
                    broker=broker,
                )
            else:
                binding = await adapter.prepare_reconnect(
                    session_id=request.session_id,
                    environment_name=request.environment_name,
                    grants=grants,
                    broker=broker,
                    reconnect_metadata=reconnect_identity,
                )
            binding.bind_authority(self._egress_authority_identity)
            authority_revoker.teardown_timeout_s = binding.teardown_timeout_s
            ca_dir = tempfile.mkdtemp(prefix="cayu-egress-ca-")
            ca_host = os.path.join(ca_dir, "ca.pem")
            _write_guest_ca_file(ca_host, binding.ca_cert_pem or b"")

            _require_no_binding_environment_collision(binding.env, self._environment)
            env_overlay = {**binding.env, **_guest_environment(self._environment, grants)}
            guest_ca_path = _required_binding_field(binding, "guest_ca_path")
            runner_request = VirtualEgressRunnerRequest(
                name=f"cayu-egress-sandbox-{secrets.token_hex(4)}",
                runner_kind=runner_kind,
                image=self._image,
                binding=binding,
                env_overlay=env_overlay,
                env_overlay_secret_values_present=bool(grants),
                ca_cert_host_path=ca_host,
                guest_ca_path=guest_ca_path,
                setup_commands=self._setup_commands,
                setup_command_timeout_s=self._setup_command_timeout_s,
                setup_files=self._setup_files,
                egress_destinations=_ordered_destinations(
                    grants,
                    self._approved_destinations,
                    self._any_public_host_policy,
                ),
                session_id=request.session_id,
                environment_name=request.environment_name,
                parent_session_id=request.parent_session_id,
                reconnect_metadata=reconnect_identity or {},
                allocation_id=(None if allocation is None else allocation.intent.allocation_id),
                host_workspace_path=host_workspace_path,
                allocation_metadata=(
                    {}
                    if allocation is None
                    else _adapter_allocation_metadata(allocation.intent.provider_metadata)
                ),
                ownership_epoch=request.ownership_epoch,
            )
            if allocation is None:
                runner = await adapter.create_runner(runner_request)
            else:
                allow_create = allocation.state is EnvironmentAllocationState.PREPARED
                if allow_create:
                    await allocation.mark_dispatched()
                if allocation.state not in {
                    EnvironmentAllocationState.DISPATCHED,
                    EnvironmentAllocationState.ACKNOWLEDGED,
                }:
                    raise RuntimeError("Recoverable virtual-egress allocation is not dispatchable.")
                runner = await adapter.create_or_recover_runner(
                    runner_request,
                    allow_create=allow_create,
                )
            if adapter.supports_reconnect:
                adapter_reconnect_metadata = adapter.validate_reconnect_metadata(
                    adapter.reconnect_metadata(runner)
                )
            else:
                adapter_reconnect_metadata = {}
            evidence = adapter.capability_evidence(runner)
            if not isinstance(evidence, EgressCapabilityEvidence):
                raise TypeError(
                    "Egress adapter capability_evidence must return EgressCapabilityEvidence."
                )
            capability_metadata = evidence.to_metadata()
            if (
                adapter.egress_authority_cutover_strategy
                is EgressAuthorityCutoverStrategy.FRESH_AUTHORITY_PATH
                or adapter.supports_allocation_fingerprint
            ):
                environment_fingerprint = await adapter.egress_environment_fingerprint(runner)
                stable_environment_fingerprint: str | None = environment_fingerprint
            else:
                environment_fingerprint = sha256(
                    f"{request.session_id}\0{request.environment_name}\0{id(runner)}".encode()
                ).hexdigest()
                stable_environment_fingerprint = None
            reconnect_metadata = _build_reconnect_metadata(
                request,
                runner_kind=runner_kind,
                identity=adapter_reconnect_metadata,
                supported=adapter.supports_reconnect,
                allocation_fingerprint=stable_environment_fingerprint,
            )
            if self._any_public_host_policy is not None:
                reconnect_metadata["public_web_authority_fingerprint"] = (
                    self._egress_authority_identity.fingerprint
                )
            if self._setup_files_sha256 is not None:
                reconnect_metadata["setup_files_sha256"] = self._setup_files_sha256
            if allocation is not None:
                if allocation.state is EnvironmentAllocationState.DISPATCHED:
                    identity = adapter_reconnect_metadata or {}
                    allocation.name_resource(
                        resource_id=identity.get("container_id") or identity.get("microvm_id")
                    )
                    await allocation.acknowledge(reconnect_metadata)
                elif allocation.acknowledged_reconnect_metadata != reconnect_metadata:
                    raise RuntimeError(
                        "Recovered virtual-egress allocation changed its durable identity."
                    )
            if request.operation is EnvironmentFactoryOperation.RECONNECT:
                durable_allocation_fingerprint = request.reconnect_metadata.get(
                    "allocation_fingerprint"
                )
                if durable_allocation_fingerprint is not None and (
                    stable_environment_fingerprint != durable_allocation_fingerprint
                ):
                    raise InvalidEgressReconnectMetadataError(
                        "Virtual-egress reconnect resolved a different backend allocation."
                    )

            managed_runner = _EgressManagedRunner(
                runner=runner,
                adapter=adapter,
                execution_environment_authority=self._execution_environment_authority,
                egress_binding=binding,
                ca_dir=ca_dir,
                authority_revoker=authority_revoker,
                egress_grants=tuple(grants),
                fixed_environment=self._environment,
                egress_destinations=runner_request.egress_destinations,
                output_redactor=SecretRedactor(tuple(grant.presented_value for grant in grants)),
                audit=audit,
                session_id=request.session_id,
                environment_name=request.environment_name,
                environment_fingerprint=environment_fingerprint,
            )
            runner = None
            binding = None
            ca_dir = None
            workspace = await self._create_workspace(
                managed_runner,
                host_workspace_path=host_workspace_path,
            )
            teardown_binding = _EgressTeardownBinding(
                inner=self._inner_binding,
                runner=managed_runner,
                grants=grants,
                emitter=self._emitter,
                audit=audit,
                session_id=request.event_session,
                agent_name=request.agent_name,
                environment_name=request.environment_name,
                execution_profile_fingerprint=request.execution_profile_fingerprint,
            )
            managed_runner._teardown_binding = teardown_binding

            await self._emit_grant_events(request, grants, runner_kind=runner_kind)
            final_admission_candidate = managed_runner.execution_admission_candidate()
            if final_admission_candidate is None:
                raise RuntimeError("Managed egress runner omitted execution admission evidence.")
            if final_admission_candidate.candidate != runner_kind:
                raise RuntimeError("Managed egress runner changed its selected candidate.")
            execution_capability_metadata = final_admission_candidate.evidence.to_metadata()

            environment_metadata: dict[str, Any] = {
                "kind": runner_kind,
                "credential_mode": CredentialMode.VIRTUAL_EGRESS.value,
            }
            result_metadata: dict[str, Any] = {}
            environment_metadata["egress_capabilities"] = capability_metadata
            result_metadata["egress_capabilities"] = capability_metadata
            execution_requirements_metadata = request.execution_requirements.model_dump(mode="json")
            environment_metadata["execution_requirements"] = execution_requirements_metadata
            result_metadata["execution_requirements"] = execution_requirements_metadata
            environment_metadata["execution_capabilities"] = execution_capability_metadata
            result_metadata["execution_capabilities"] = execution_capability_metadata
            if configuration_metadata:
                environment_metadata["egress_configuration"] = configuration_metadata
                result_metadata["egress_configuration"] = configuration_metadata
            spec = EnvironmentSpec(name=request.environment_name, metadata=environment_metadata)
            environment = Environment(
                spec,
                workspace=workspace,
                artifact_store=self._artifact_store,
                runner=managed_runner,
                binding=teardown_binding,
                knowledge_store=self._knowledge_store,
                knowledge_access_scope=(
                    None
                    if self._knowledge_access_scope_factory is None
                    else self._knowledge_access_scope_factory(request)
                ),
            )

            async def release(action: EnvironmentFactoryReleaseAction) -> None:
                await teardown_binding.release_unbound(
                    outcome=(
                        "interrupted"
                        if action is EnvironmentFactoryReleaseAction.PRESERVE
                        else None
                    )
                )

            adapter.complete_runner_admission(managed_runner._runner)
            return EnvironmentFactoryResult(
                environment=environment,
                metadata=result_metadata,
                reconnect_metadata=reconnect_metadata,
                release=release,
                allocation_fingerprint=reconnect_metadata.get("allocation_fingerprint"),
            )
        except BaseException as original:
            factory_settlement_tasks: list[asyncio.Task[None]] = []
            if (
                factory_settlement_task := environment_factory_cleanup_settlement_task(original)
            ) is not None:
                factory_settlement_tasks.append(factory_settlement_task)
            cleanup_errors: list[tuple[str, BaseException]] = []
            original_cancellation = binding_finalize_explicit_cancellation(original)
            rollback_cancellation = original_cancellation
            deadline = asyncio.get_running_loop().time() + (
                binding.teardown_timeout_s
                if binding is not None
                else DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS
            )
            if managed_runner is not None:
                try:
                    await managed_runner.finalize(
                        outcome="interrupted" if reconnect_identity is not None else None
                    )
                except asyncio.CancelledError as cancellation:
                    rollback_cancellation = keep_cleanup_owners(
                        cancellation, into=factory_settlement_tasks
                    )
                except BaseException as cleanup_error:
                    if not managed_runner.closed:
                        factory_settlement_tasks.append(
                            managed_runner.defer_finalization_settlement(
                                outcome=("interrupted" if reconnect_identity is not None else None),
                                prerequisite_task=(
                                    environment_factory_cleanup_settlement_task(cleanup_error)
                                ),
                            )
                        )
                    else:
                        keep_cleanup_owners(cleanup_error, into=factory_settlement_tasks)
                    cleanup_errors.append(("managed runner", cleanup_error))
            else:
                revocation_complete = False
                try:
                    if await authority_revoker.revoke(
                        timeout_s=_remaining_before_deadline(
                            deadline,
                            "Virtual-egress rollback timed out before grant revocation.",
                        )
                    ):
                        rollback_cancellation = asyncio.CancelledError()
                    revocation_complete = True
                except asyncio.CancelledError as cancellation:
                    rollback_cancellation = cancellation
                    revocation_complete = True
                except BaseException as cleanup_error:
                    cleanup_errors.append(("grant revocation", cleanup_error))
                if runner is not None and revocation_complete:
                    try:
                        if await _await_rollback_phase(
                            lambda: adapter.finalize_runner(
                                runner,
                                outcome=(
                                    "interrupted" if reconnect_identity is not None else "failed"
                                ),
                            ),
                            deadline=deadline,
                            phase="runner",
                        ):
                            rollback_cancellation = asyncio.CancelledError()
                    except asyncio.CancelledError as cancellation:
                        rollback_cancellation = keep_cleanup_owners(
                            cancellation, into=factory_settlement_tasks
                        )
                    except BaseException as cleanup_error:
                        keep_cleanup_owners(cleanup_error, into=factory_settlement_tasks)
                        cleanup_errors.append(("runner", cleanup_error))
                if binding is not None and revocation_complete:
                    try:
                        if await _await_rollback_phase(
                            binding.close,
                            deadline=deadline,
                            phase="binding",
                        ):
                            rollback_cancellation = asyncio.CancelledError()
                    except asyncio.CancelledError as cancellation:
                        rollback_cancellation = keep_cleanup_owners(
                            cancellation, into=factory_settlement_tasks
                        )
                    except BaseException as cleanup_error:
                        keep_cleanup_owners(cleanup_error, into=factory_settlement_tasks)
                        cleanup_errors.append(("binding", cleanup_error))
            if ca_dir is not None:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    shutil.rmtree(ca_dir, ignore_errors=True)
            if cleanup_errors:
                details = "; ".join(
                    f"{phase}: {type(error).__name__}" for phase, error in cleanup_errors
                )
                add_exception_note_safely(
                    original,
                    f"Virtual-egress rollback incomplete: {details}.",
                )
                cleanup_cancellation = next(
                    (
                        cancellation
                        for _, cleanup_error in cleanup_errors
                        if (cancellation := binding_finalize_explicit_cancellation(cleanup_error))
                        is not None
                    ),
                    None,
                )
                rollback_cancellation = rollback_cancellation or cleanup_cancellation
            factory_settlement_task = _combine_environment_factory_settlement_tasks(
                factory_settlement_tasks
            )
            if factory_settlement_task is not None:
                attach_environment_factory_cleanup_settlement_task(
                    original,
                    factory_settlement_task,
                )
            if rollback_cancellation is not None and (
                cleanup_errors or original_cancellation is None
            ):
                failures = [original, *(error for _, error in cleanup_errors)]
                if (
                    binding_finalize_explicit_cancellation(
                        BaseExceptionGroup("Virtual-egress rollback failures.", failures)
                    )
                    is None
                ):
                    failures.append(rollback_cancellation)
                rollback_error = BaseExceptionGroup(
                    "Virtual-egress creation rollback failed after cancellation.",
                    failures,
                )
                if factory_settlement_task is not None:
                    attach_environment_factory_cleanup_settlement_task(
                        rollback_error,
                        factory_settlement_task,
                    )
                raise rollback_error from rollback_cancellation
            raise

    def _resolve_host_workspace_path(
        self,
        request: EnvironmentFactoryRequest,
    ) -> str | None:
        host_workspace_path = self._host_workspace_path
        if self._host_workspace_path_factory is not None:
            host_workspace_path = self._host_workspace_path_factory(request)
        if host_workspace_path is None:
            return None
        if type(host_workspace_path) is not str:
            raise TypeError("host_workspace_path_factory must return a string path.")
        if "\0" in host_workspace_path or not os.path.isabs(host_workspace_path):
            raise ValueError("host workspace paths must be absolute paths.")
        resolved = os.path.realpath(host_workspace_path)
        if not os.path.isdir(resolved):
            raise ValueError("host workspace paths must name existing directories.")
        return resolved

    async def _create_workspace(
        self,
        runner: Runner,
        *,
        host_workspace_path: str | None,
    ) -> Workspace | None:
        if host_workspace_path is not None:
            workspace = LocalWorkspace(
                host_workspace_path,
                workspace_id=f"virtual-egress-host-mount:{host_workspace_path}",
            )
            # The id is derived from a host path, not chosen by the application.
            workspace.workspace_id_explicit = False
            return workspace
        if self._workspace_factory is None:
            return None
        created = self._workspace_factory(runner)
        if inspect.isawaitable(created):
            created = await created
        if not isinstance(created, Workspace):
            raise TypeError("workspace_factory must return a Workspace.")
        if (
            isinstance(self._inner_binding, NativeBinding)
            and self._host_workspace_path is None
            and self._host_workspace_path_factory is None
        ):
            if not isinstance(created, RunnerBoundWorkspace):
                raise TypeError(
                    "A NativeBinding virtual-egress workspace must implement "
                    "RunnerBoundWorkspace. Use an explicit non-native inner_binding for an "
                    "external workspace."
                )
            if not created.is_bound_to_runner(runner):
                raise ValueError(
                    "A NativeBinding virtual-egress workspace must be bound to the managed "
                    "runner passed to workspace_factory."
                )
            runner_key = runner.resource_key
            workspace_runner_key = created.bound_runner_resource_key
            if runner_key is None or workspace_runner_key is None:
                raise ValueError(
                    "A NativeBinding virtual-egress runner and workspace must expose stable "
                    "resource identity."
                )
            if workspace_runner_key != runner_key:
                raise ValueError(
                    "A NativeBinding virtual-egress workspace targets a different runner "
                    "resource than the managed runner."
                )
        return created

    def _resolve_adapter(self, loop: asyncio.AbstractEventLoop | None):
        if self._adapter_registry is not None:
            return self._adapter_registry.resolve(self._runner_kind)

        # Lazy import so `import cayu` never requires the [egress] extra.
        from cayu.egress.docker_adapter import DockerEgressAdapter

        registry = EgressAdapterRegistry()
        registry.register(DockerEgressAdapter(loop=loop))
        return registry.resolve(self._runner_kind)

    async def _emit_grant_events(
        self,
        request: EnvironmentFactoryRequest,
        grants: Sequence[VirtualCredentialGrant],
        *,
        runner_kind: str,
    ) -> None:
        await self._emit_grant_events_for_identity(
            session_id=request.event_session,
            agent_name=request.agent_name,
            environment_name=request.environment_name,
            execution_profile_fingerprint=request.execution_profile_fingerprint,
            grants=grants,
            runner_kind=runner_kind,
        )

    async def _emit_grant_events_for_identity(
        self,
        *,
        session_id: str,
        agent_name: str,
        environment_name: str,
        execution_profile_fingerprint: str | None,
        grants: Sequence[VirtualCredentialGrant],
        runner_kind: str,
    ) -> None:
        if self._emitter is None:
            return
        with contextlib.suppress(Exception):
            await self._emitter(
                event_with_execution_profile_fingerprint_authority(
                    Event(
                        type=EventType.CREDENTIAL_MODE_SELECTED,
                        session_id=session_id,
                        agent_name=agent_name,
                        environment_name=environment_name,
                        payload={
                            "credential_mode": CredentialMode.VIRTUAL_EGRESS.value,
                            "runner_kind": runner_kind,
                            "grant_count": len(grants),
                            "approved_destination_count": len(self._approved_destinations),
                        },
                    ),
                    execution_profile_fingerprint,
                )
            )
            for grant in grants:
                await self._emitter(
                    event_with_execution_profile_fingerprint_authority(
                        Event(
                            type=EventType.EGRESS_GRANT_MINTED,
                            session_id=session_id,
                            agent_name=agent_name,
                            environment_name=environment_name,
                            payload=_grant_payload(grant),
                        ),
                        execution_profile_fingerprint,
                    )
                )


class _EgressAuthorityRevoker:
    """Disables a session's credentialed and credentialless egress authority."""

    def __init__(
        self,
        *,
        grants: Sequence[VirtualCredentialGrant],
        broker: TransparentEgressBroker,
    ) -> None:
        self._presented_values = tuple(grant.presented_value for grant in grants)
        self._broker = broker
        self._revoked = False
        self._drained = False
        self._task: asyncio.Task[None] | None = None
        self.teardown_timeout_s = DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS

    async def revoke(self, *, timeout_s: float | None = None) -> bool:
        if self._drained:
            return False
        if self._task is None:
            self._task = asyncio.create_task(self._revoke_and_wait())
        task = self._task
        effective_timeout_s = self.teardown_timeout_s if timeout_s is None else timeout_s
        try:
            cancelled = await _await_cleanup_task(
                task,
                timeout_s=effective_timeout_s,
                timeout_message=(
                    "Virtual-egress grant revocation did not complete within "
                    f"{effective_timeout_s:g} seconds."
                ),
            )
        except BaseException:
            if task.done() and self._task is task:
                self._task = None
            raise
        self._drained = True
        return cancelled

    async def _revoke_and_wait(self) -> None:
        if not self._revoked:
            await self._broker.revoke_authority_and_wait(self._presented_values)
            self._revoked = True


@dataclass(frozen=True)
class _RetainedEgressCutoverSettlement:
    """Exact target resources retained while an opaque cutover may still mutate."""

    task: asyncio.Task[Any]
    request: EgressAuthorityCutoverRequest
    target_revoker: _EgressAuthorityRevoker
    target_redactor: SecretRedactor
    target_audit: _EgressAuditBridge
    target_resources_transferred: bool


@dataclass(frozen=True)
class _HarvestedEgressCutoverSettlement:
    """Completed retained work plus every signal retry must still carry."""

    failure: BaseException | None = None
    cancellation: asyncio.CancelledError | None = None
    cancellation_requests_consumed: int = 0


async def _await_cleanup_task(
    task: asyncio.Task[None],
    *,
    timeout_s: float | None = None,
    timeout_message: str | None = None,
    cancellation: asyncio.CancelledError | None = None,
) -> bool:
    """Wait for cleanup to finish even if the awaiting task is cancelled."""
    if timeout_s is not None:
        return await _await_bounded_cleanup_task(
            task,
            timeout_s=timeout_s,
            timeout_message=timeout_message or "Cleanup timed out.",
            cancellation=cancellation,
        )
    task_outcome = await await_shielded_task_outcome(
        task,
        cancellation=cancellation,
    )
    _raise_cleanup_task_outcome(task_outcome)
    return task_outcome.cancellation is not None


def _raise_cleanup_task_outcome(task_outcome: ShieldedTaskOutcome[None]) -> None:
    """Raise one settled cleanup failure without discarding caller control."""

    if task_outcome.error is not None:
        if isinstance(task_outcome.error, asyncio.CancelledError):
            if task_outcome.cancellation is not None:
                raise task_outcome.cancellation from task_outcome.error
            raise task_outcome.error
        if task_outcome.cancellation is not None:
            raise BaseExceptionGroup(
                "Cleanup failed after caller cancellation.",
                [task_outcome.cancellation, task_outcome.error],
            ) from task_outcome.error
        raise task_outcome.error


async def _await_cleanup(awaitable: Awaitable[None]) -> bool:
    async def _run() -> None:
        await awaitable

    return await _await_cleanup_task(asyncio.create_task(_run()))


def _surviving_cancellation(
    cancellation: asyncio.CancelledError | None,
    phase_cancellation: asyncio.CancelledError | None,
) -> asyncio.CancelledError | None:
    """Keep the first cancellation, carrying any owners a later phase's one held."""

    if cancellation is None:
        return phase_cancellation
    if phase_cancellation is not None:
        keep_cleanup_owners(phase_cancellation, into=cancellation)
    return cancellation


def _split_cleanup_cancellation(
    error: BaseExceptionGroup,
) -> tuple[asyncio.CancelledError | None, Exception | None]:
    """Separate one explicit cancellation from ordinary cleanup failures."""

    cancellation = binding_finalize_explicit_cancellation(error)
    ordinary_failures: list[Exception] = []
    pending: list[BaseException] = [error]
    while pending:
        candidate = pending.pop()
        if isinstance(candidate, asyncio.CancelledError):
            continue
        if isinstance(candidate, BaseExceptionGroup):
            children = exception_group_children(candidate)
            if children is None:
                raise error
            pending.extend(reversed(children))
            continue
        if not isinstance(candidate, Exception):
            raise error
        ordinary_failures.append(candidate)
    if not ordinary_failures:
        if cancellation is not None:
            keep_cleanup_owners(error, into=cancellation)
        return cancellation, None
    failure = (
        ordinary_failures[0]
        if len(ordinary_failures) == 1
        else ExceptionGroup("Virtual-egress cleanup had concurrent failures.", ordinary_failures)
    )
    # Owners attached to the group itself, or to a cancellation, ride on what
    # is kept from it.
    keep_cleanup_owners(error, into=failure)
    return cancellation, failure


def _contains_timeout(error: BaseException) -> bool:
    """Return whether a cleanup error contains a timeout at any nesting level."""

    return exception_tree_contains(error, TimeoutError)


def _append_prior_cleanup_cancellation(
    error: BaseException,
    cancellation: asyncio.CancelledError | None,
) -> BaseException:
    """Retain cancellation completed by an earlier cleanup phase."""

    if cancellation is None or binding_finalize_explicit_cancellation(error) is not None:
        return error
    return BaseExceptionGroup(
        "Virtual-egress cleanup timed out after caller cancellation.",
        [cancellation, error],
    )


def _remaining_before_deadline(deadline: float, timeout_message: str) -> float:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise TimeoutError(timeout_message)
    return remaining


async def _await_rollback_phase(
    close: Callable[[], Awaitable[_RollbackResultT]],
    *,
    deadline: float,
    phase: str,
) -> bool:
    timeout_message = f"Virtual-egress {phase} rollback timed out."
    remaining = _remaining_before_deadline(deadline, timeout_message)

    async def run_close() -> None:
        # Rollback owns completion and cancellation, not the provider-specific
        # success payload. Typed results are interpreted at their owning boundary.
        await close()

    task = asyncio.create_task(run_close())
    try:
        return await _await_bounded_cleanup_task(
            task,
            timeout_s=remaining,
            timeout_message=timeout_message,
        )
    except TimeoutError as error:
        if not task.done():
            attach_environment_factory_cleanup_settlement_task(error, task)
        raise


def _combine_environment_factory_settlement_tasks(
    tasks: Sequence[asyncio.Task[None]],
) -> asyncio.Task[None] | None:
    """Return one exact owner for every still-relevant factory cleanup task."""

    return combine_environment_factory_cleanup_settlement_tasks(
        tasks,
        task_name="cayu-virtual-egress-factory-cleanup-settlement",
        failure_message="Virtual-egress factory cleanup settlement failed.",
    )


def _environment_factory_settlement_tasks(
    errors: Sequence[BaseException],
) -> tuple[asyncio.Task[None], ...]:
    """Collect authenticated cleanup owners carried by phase failures."""

    return tuple(
        dict.fromkeys(
            task for error in errors for task in environment_factory_cleanup_settlement_tasks(error)
        )
    )


_EGRESS_WORKSPACE_SYNC_OWNER: ContextVar[tuple[int, str] | None] = ContextVar(
    "cayu_egress_workspace_sync_owner",
    default=None,
)


def _workspace_dispatch_settlement_kind(
    *,
    result: ExecResult | None,
    error: BaseException | None,
) -> Literal["complete", "runner_quiescent", "deferred", "uncertain"]:
    """Classify whether one returned command can still mutate its workspace."""
    return runner_workspace_mutation_settlement(result=result, error=error)


def _validated_runner_dispatch_kwargs(
    runner: Runner,
    cwd: str | None,
    env: dict[str, str] | None,
    env_remove: tuple[str, ...],
    timeout_s: int | None,
    stdin: str | None,
    output_limit_bytes: int | None,
) -> dict[str, Any]:
    """Own validated command inputs before managed dispatch admission."""

    validated_cwd = runner.resolve_cwd(cwd)
    validated_env = None if env is None else copy_runner_env(env, inherit_env=False)
    validated_env_remove = validate_runner_env_remove(env_remove)
    kwargs: dict[str, Any] = {
        "cwd": validated_cwd,
        "env": validated_env,
        "timeout_s": validate_timeout(timeout_s),
        "stdin": validate_stdin(stdin),
        "output_limit_bytes": validate_output_limit(output_limit_bytes),
    }
    if validated_env_remove:
        kwargs["env_remove"] = validated_env_remove
    return kwargs


@dataclass(frozen=True, repr=False)
class _EgressExecutionAdmissionObserver(RunnerExecutionAdmissionObserver):
    runner: _EgressManagedRunner
    inner: RunnerExecutionAdmissionObserver

    def _combine(self, supplied):
        base = self.runner.execution_admission_candidate()
        candidate = _copy_execution_admission_candidate(supplied)
        if candidate is None or candidate.evidence is None:
            return base
        if candidate.candidate != base.candidate:
            raise RuntimeError("Managed admission observer received a different runner candidate.")
        evidence = candidate.evidence
        if evidence.environment_fingerprint is None:
            return base
        fingerprint = (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(
                    {
                        "managed_environment": self.runner._environment_fingerprint,
                        "runner_environment": evidence.environment_fingerprint,
                    },
                    "managed_execution_identity",
                )
            ).hexdigest()
        )
        assert base.evidence is not None
        claims = {claim.capability: claim for claim in base.evidence.claims}
        native = {
            alternative.capability
            for owned in self.requirements.tool_requirements
            for alternative in owned.requirement.alternatives
            if isinstance(alternative, ToolRunnerCapabilityRequirement)
        }
        # Security evidence belongs to the adapter, including absent claims.
        # Naming security as a native tool alternative cannot transfer authority.
        for claim in evidence.claims:
            if claim.capability in native and claim.capability not in _REQUIRED_LIVE_OBSERVATIONS:
                claims.setdefault(claim.capability, claim)
        tool_evidence = evidence.tool_requirements
        combined = ExecutionCapabilityEvidence.model_validate(
            {
                **base.evidence.model_dump(mode="python", warnings=False),
                "claims": tuple(claims.values()),
                "unclaimed_reason_code": None if claims else base.evidence.unclaimed_reason_code,
                "environment_fingerprint": fingerprint,
                "image_fingerprint": evidence.image_fingerprint,
                "toolchain_profile_fingerprint": evidence.toolchain_profile_fingerprint,
                "tool_requirements": None
                if tool_evidence is None
                else ExecutionToolRequirementEvidence(
                    environment_fingerprint=fingerprint,
                    image_fingerprint=evidence.image_fingerprint,
                    executables=tool_evidence.executables,
                ),
            }
        )
        return ExecutionAdmissionCandidate(candidate=base.candidate, evidence=combined)

    def snapshot(self):
        return self._combine(self.inner.snapshot())

    async def collect(self):
        return self._combine(await self.inner.collect())

    async def refresh(self):
        await self.inner.refresh()


class _EgressManagedRunner(Runner):
    """Runner wrapper that also owns pre-bind egress resources.

    Workspace binding finalization remains the normal session-end cleanup path,
    but a caller that closes the runner before binding/finalization still tears
    down the egress proxy/network/grants and CA material.
    """

    pending_command_settlement_cancellation_safe = True

    @property
    def lifecycle_state(self) -> RunnerLifecycleState:
        """Include the underlying allocation's execution eligibility."""

        outer = super().lifecycle_state
        inner = self._runner.lifecycle_state
        for state in ("closed", "poisoned", "closing", "fenced"):
            if state == outer:
                return outer
            if state == inner:
                return inner
        return "reusable"

    @property
    def loss_reason(self) -> str | None:
        """Report the wrapper's own loss reason, else the underlying allocation's."""

        own = super().loss_reason
        return own if own is not None else self._runner.loss_reason

    def __init__(
        self,
        *,
        runner: Runner,
        adapter: SandboxEgressAdapter,
        execution_environment_authority: ExecutionEnvironmentAuthority,
        egress_binding: EgressBinding,
        ca_dir: str,
        authority_revoker: _EgressAuthorityRevoker,
        egress_grants: tuple[VirtualCredentialGrant, ...],
        egress_destinations: tuple[str, ...],
        output_redactor: SecretRedactor,
        session_id: str,
        environment_name: str,
        environment_fingerprint: str,
        audit: _EgressAuditBridge | None = None,
        fixed_environment: Mapping[str, str] = MappingProxyType({}),
    ) -> None:
        if not isinstance(output_redactor, SecretRedactor):
            raise TypeError("output_redactor must be a SecretRedactor.")
        if type(execution_environment_authority) is not ExecutionEnvironmentAuthority:
            raise TypeError(
                "execution_environment_authority must be an ExecutionEnvironmentAuthority."
            )
        self._runner = runner
        self._adapter = adapter
        self._execution_environment_authority = execution_environment_authority
        self._egress_binding = egress_binding
        self._ca_dir = ca_dir
        self._authority_revoker = authority_revoker
        self._egress_grants = tuple(egress_grants)
        self._fixed_environment = fixed_environment
        self._egress_destinations = tuple(egress_destinations)
        if not self._egress_destinations:
            raise ValueError("Managed egress runner requires at least one destination.")
        self._output_redactor = output_redactor
        self._audit = audit
        self._teardown_binding: _EgressTeardownBinding | None = None
        self._session_id = require_clean_nonblank(session_id, "session_id")
        self._environment_name = require_clean_nonblank(
            environment_name,
            "environment_name",
        )
        if len(environment_fingerprint) != 64 or any(
            character not in "0123456789abcdef" for character in environment_fingerprint
        ):
            raise ValueError("environment_fingerprint must be a lowercase SHA-256 digest.")
        self._environment_fingerprint = environment_fingerprint
        self._teardown_timeout_s = egress_binding.teardown_timeout_s
        self._runner_close_task: asyncio.Task[RunnerFinalizationResult] | None = None
        self._runner_close_action: str | None = None
        self._completed_runner_action: str | None = None
        self._completed_runner_result: RunnerFinalizationResult | None = None
        self._binding_close_task: asyncio.Task[None] | None = None
        self._audit_drain_task: asyncio.Task[None] | None = None
        self._factory_cleanup_settlement_task: asyncio.Task[None] | None = None
        self._factory_cleanup_prerequisite_tasks: set[asyncio.Task[None]] = set()
        self._settled_factory_cleanup_prerequisite_tasks: set[asyncio.Task[None]] = set()
        self._finalize_lock = asyncio.Lock()
        self._requested_runner_action: str | None = None
        self._requested_terminal_outcome: str | None = None
        self._require_workspace_mutations_quiescent = False
        self._binding_release_started = False
        self._finalization_started = False
        self._binding_admissions = 0
        self._binding_admissions_drained = asyncio.Event()
        self._binding_admissions_drained.set()
        self._workspace_binding_owners: set[str] = set()
        self._workspace_binding_owners_drained = asyncio.Event()
        self._workspace_binding_owners_drained.set()
        self._workspace_dispatch_gate_owner: str | None = None
        self._workspace_sync_access_owner: str | None = None
        self._next_workspace_dispatch_id = 0
        self._active_workspace_dispatches: set[int] = set()
        self._uncertain_workspace_dispatches: dict[int, BaseException] = {}
        self._workspace_dispatch_settlement_tasks: set[asyncio.Task[None]] = set()
        self._active_workspace_dispatches_drained = asyncio.Event()
        self._active_workspace_dispatches_drained.set()
        self._workspace_target_unavailable_after_dispatch = False
        self._authority_parking_task: asyncio.Task[RunnerFinalizationResult] | None = None
        self._parked_for_authority_adoption = False
        self._authority_parking_cancellation: asyncio.CancelledError | None = None
        self._authority_parking_cancellation_requests = 0
        self._egress_cutover_lock = asyncio.Lock()
        self._egress_cutover_active = False
        self._egress_cutover_needs_attention = False
        self._egress_cutover_settlement: _RetainedEgressCutoverSettlement | None = None
        self.isolation = runner.isolation
        self.default_cwd = runner.default_cwd
        self.system_execution_mode = runner.system_execution_mode

    @property
    def resource_key(self) -> tuple[object, ...] | None:
        return self._runner.resource_key

    def _work_areas(self) -> tuple[WorkArea, ...]:
        return self._runner._work_areas()

    @property
    def max_exec_output_bytes(self) -> int | None:  # type: ignore[override]
        """The wrapped runner's output cap, read each time so a deferred runner's later cap shows."""

        return self._runner.max_exec_output_bytes

    @property
    def max_exec_stdin_bytes(self) -> int | None:  # type: ignore[override]
        """The wrapped runner's stdin bound, read each time like the output cap."""

        return self._runner.max_exec_stdin_bytes

    @property
    def name(self) -> str:
        """Return the backend sandbox's name, such as the Docker container name."""

        name = getattr(self._runner, "name", None)
        if type(name) is not str:
            raise AttributeError(f"{type(self._runner).__name__} runners have no sandbox name.")
        return name

    @property
    def sandbox_id(self) -> str:
        """The backend's id for the sandbox, for a backend that gives it one."""

        sandbox_id = getattr(self._runner, "sandbox_id", None)
        if type(sandbox_id) is not str:
            raise AttributeError(f"{type(self._runner).__name__} runners have no sandbox id.")
        return sandbox_id

    @property
    def sandbox(self) -> SandboxRecord:
        """The broker's record of a brokered sandbox, as the runner last read it."""

        from cayu.sandbox_broker.client import SandboxRecord

        # Other backends keep their live provider handle under this name, which
        # must not leave the managed runner.
        record = getattr(self._runner, "sandbox", None)
        if type(record) is not SandboxRecord:
            raise AttributeError(f"{type(self._runner).__name__} runners have no sandbox record.")
        return record

    def observe_egress_requests(self) -> contextlib.AbstractContextManager[list[Event]] | None:
        """Collect the events of the egress requests that complete meanwhile."""

        return None if self._audit is None else self._audit.observe()

    async def egress_events_settled(self) -> None:
        """Wait until the events of the egress requests completed so far are emitted."""

        if self._audit is not None:
            await self._audit.settled()

    def execution_admission_candidate(self) -> ExecutionAdmissionCandidate:
        """Return the adapter's evidence for the exact managed runner."""

        return ExecutionAdmissionCandidate(
            candidate=self._adapter.runner_kind,
            evidence=self._adapter.execution_capability_evidence(self._runner),
        )

    def execution_admission_observer(self, requirements):
        if not requirements.tool_requirements and not requirements.required_executables:
            return super().execution_admission_observer(requirements)
        inner = self._runner.execution_admission_observer(requirements)
        if (
            not isinstance(inner, RunnerExecutionAdmissionObserver)
            or inner.runner is not self._runner
            or inner.requirements != requirements
        ):
            raise RuntimeError("Managed runner received a mismatched admission observer.")
        return _EgressExecutionAdmissionObserver(self, requirements, inner)

    def execution_environment_authority(self) -> ExecutionEnvironmentAuthority:
        """Return the factory boundary that owns this managed runner."""

        return self._execution_environment_authority

    def workload_authority(self, name: str):
        """Forward an exact workload declaration owned by the inner runner."""

        return self._runner.workload_authority(name)

    def _interactive_secret_values(self, values: Iterable[str]) -> tuple[str, ...]:
        """Secret values for an interactive process, without the fixed variables.

        Sidecar runners declare every overlay value secret. The factory's fixed
        variables are plain configuration, and a short one ("1", "true") would
        otherwise be redacted from every result and refused in tool arguments.
        """

        grant_values = {grant.presented_value for grant in self._egress_grants}
        fixed_values = set(self._fixed_environment.values()) - grant_values
        return tuple(value for value in dict.fromkeys(values) if value not in fixed_values)

    def output_secret_values_present(self) -> bool | None:
        """Combine virtual-egress grants with the inner runner's authority."""

        if self._output_redactor.has_values:
            return True
        return self._runner.output_secret_values_present()

    def browser_control_endpoint_reachable(self, endpoint: str) -> bool | None:
        """Forward the inner runner's guest control-path declaration."""

        return self._runner.browser_control_endpoint_reachable(endpoint)

    def browser_recording_supported(self) -> bool:
        """Forward the inner runner's recording declaration."""

        return self._runner.browser_recording_supported()

    @property
    def closed(self) -> bool:
        """Report whether managed finalization completed."""

        return self._closed

    @property
    def workspace_mutations_quiescent(self) -> bool:
        result = self._completed_runner_result
        return self._closed and result is not None and result.workspace_mutations_quiescent

    @property
    def is_parked_for_authority_adoption(self) -> bool:
        """Whether work is fenced while the exact allocation remains live."""

        return self._parked_for_authority_adoption

    @property
    def workspace_target_unavailable_after_dispatch(self) -> bool:
        """Whether command cleanup positively terminated the target sandbox."""

        return self._workspace_target_unavailable_after_dispatch

    async def await_pending_command_settlement(self) -> bool:
        """Join the wrapper-owned dispatch settlement without starting it twice."""

        await self._active_workspace_dispatches_drained.wait()
        process_signal = self._claim_workspace_dispatch_process_signal()
        if process_signal is not None:
            raise process_signal from None
        return not self._active_workspace_dispatches and not self._uncertain_workspace_dispatches

    def _claim_workspace_dispatch_process_signal(self) -> BaseException | None:
        """Claim sanitized deferred-settlement control evidence exactly once."""

        process_signals: list[BaseException] = []
        for dispatch_id, uncertainty in tuple(self._uncertain_workspace_dispatches.items()):
            process_signal = detached_workspace_mutation_process_signal(uncertainty)
            if process_signal is None:
                continue
            self._uncertain_workspace_dispatches[dispatch_id] = RuntimeError(
                "Managed runner deferred command settlement remains uncertain."
            )
            process_signals.append(process_signal)
        if len(process_signals) == 1:
            return process_signals[0]
        if process_signals:
            return BaseExceptionGroup(
                "Managed runner deferred command settlements carried process-control failures.",
                process_signals,
            )
        return None

    def workspace_capability(
        self,
        capability_type: type[RunnerWorkspaceCapabilityT],
    ) -> RunnerWorkspaceCapabilityT | None:
        """Delegate only the explicit, lifecycle-free workspace capability."""

        return self._runner.workspace_capability(capability_type)

    def interactive_process_capability(self) -> RunnerInteractiveProcessCapability | None:
        """Delegate interactive processes under this runner's dispatch fences.

        Each open process counts as one workspace dispatch until its close
        confirms the process tree stopped, and the session's virtual credentials
        are declared as secret values of its output.
        """

        inner = self._runner.interactive_process_capability()
        if inner is None:
            return None
        return _EgressInteractiveProcessCapability(self, inner)

    def binary_stream_capability(self) -> RunnerBinaryStreamCapability | None:
        """Expose the backend's binary streams under this runner's dispatch fences."""

        if self._runner.binary_stream_capability() is None:
            return None
        return _EgressBinaryStreamCapability(self)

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
        """Execute with binary stdin or stdout when the backend supports it.

        Each call counts as one workspace dispatch, like ``exec``.
        """

        self._ensure_exec_open()
        inner = self._runner.binary_stream_capability()
        if inner is None:
            raise RuntimeError("The managed runner's backend does not support binary streams.")
        try:
            stdin = validate_binary_input_stream(stdin)
            stdout = validate_binary_output_stream(stdout)
            if stdin is None and stdout is None:
                raise ValueError("Managed runner exec_stream requires binary stdin or stdout.")
            if stdout is None and stdout_limit_bytes is not None:
                raise ValueError("Managed runner stdout_limit_bytes requires binary stdout.")
            if stdout_limit_bytes is not None:
                validate_output_limit(stdout_limit_bytes)
            owned_command = copy_exec_command(command)
            kwargs = _validated_runner_dispatch_kwargs(
                self._runner,
                cwd,
                env,
                env_remove,
                timeout_s,
                None,
                output_limit_bytes,
            )
            self._runner.preflight_exec(owned_command, **kwargs)
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            owned_command = None
            kwargs = {}
            cwd = None
            env = None
            env_remove = ()
            raise
        finally:
            del command
        del kwargs["stdin"]
        dispatch_id = self._begin_workspace_dispatch()
        try:
            result = await inner.exec_stream(
                owned_command,
                **kwargs,
                stdin=stdin,
                stdout=stdout,
                stdout_limit_bytes=stdout_limit_bytes,
            )
        except BaseException as exc:
            self._finish_workspace_dispatch(dispatch_id=dispatch_id, error=exc)
            raise
        self._finish_workspace_dispatch(dispatch_id=dispatch_id, result=result)
        return result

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
        """Validate the selected backend before managed dispatch admission."""

        self._ensure_exec_open()
        try:
            owned_command = copy_exec_command(command)
            kwargs = _validated_runner_dispatch_kwargs(
                self._runner,
                cwd,
                env,
                env_remove,
                timeout_s,
                stdin,
                output_limit_bytes,
            )
            self._runner.preflight_exec(owned_command, **kwargs)
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            raise
        finally:
            del command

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
        self._ensure_exec_open()
        try:
            owned_command = copy_exec_command(command)
            kwargs = _validated_runner_dispatch_kwargs(
                self._runner,
                cwd,
                env,
                env_remove,
                timeout_s,
                stdin,
                output_limit_bytes,
            )
            self._runner.preflight_exec(owned_command, **kwargs)
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            owned_command = None
            kwargs = {}
            cwd = None
            env = None
            env_remove = ()
            stdin = None
            raise
        finally:
            del command
        dispatch_id = self._begin_workspace_dispatch()
        try:
            result = await self._runner.exec(owned_command, **kwargs)
        except BaseException as exc:
            self._finish_workspace_dispatch(dispatch_id=dispatch_id, error=exc)
            raise
        self._finish_workspace_dispatch(dispatch_id=dispatch_id, result=result)
        return result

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
        self._ensure_exec_open()
        try:
            owned_command = copy_exec_command(command)
            kwargs = _validated_runner_dispatch_kwargs(
                self._runner,
                cwd,
                env,
                env_remove,
                timeout_s,
                stdin,
                output_limit_bytes,
            )
            self._runner.preflight_exec(owned_command, **kwargs)
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            owned_command = None
            kwargs = {}
            cwd = None
            env = None
            env_remove = ()
            stdin = None
            del redactor
            raise
        finally:
            del command
        kwargs["redactor"] = self._output_redactor.merged_with(redactor)
        dispatch_id = self._begin_workspace_dispatch()
        try:
            result = await self._runner.exec_redacted(owned_command, **kwargs)
        except BaseException as exc:
            self._finish_workspace_dispatch(dispatch_id=dispatch_id, error=exc)
            raise
        self._finish_workspace_dispatch(dispatch_id=dispatch_id, result=result)
        return result

    async def exec_system(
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
        self._ensure_exec_open()
        try:
            owned_command = copy_exec_command(command)
            kwargs = _validated_runner_dispatch_kwargs(
                self._runner,
                cwd,
                env,
                env_remove,
                timeout_s,
                stdin,
                output_limit_bytes,
            )
            self._runner.preflight_exec(owned_command, **kwargs)
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            owned_command = None
            kwargs = {}
            cwd = None
            env = None
            env_remove = ()
            stdin = None
            raise
        finally:
            del command
        dispatch_id = self._begin_workspace_dispatch()
        try:
            result = await self._runner.exec_system(owned_command, **kwargs)
        except BaseException as exc:
            self._finish_workspace_dispatch(dispatch_id=dispatch_id, error=exc)
            raise
        self._finish_workspace_dispatch(dispatch_id=dispatch_id, result=result)
        return result

    def _begin_workspace_dispatch(self) -> int:
        """Admit one workload call or authenticate the retained sync owner."""

        self._ensure_exec_open()
        gate_owner = self._workspace_dispatch_gate_owner
        workspace_sync = (
            gate_owner is not None
            and self._workspace_sync_access_owner == gate_owner
            and _EGRESS_WORKSPACE_SYNC_OWNER.get() == (id(self), gate_owner)
        )
        if gate_owner is not None and not workspace_sync:
            raise RuntimeError(
                "Managed runner workspace dispatch is closed for binding finalization."
            )
        self._next_workspace_dispatch_id += 1
        dispatch_id = self._next_workspace_dispatch_id
        self._active_workspace_dispatches.add(dispatch_id)
        self._active_workspace_dispatches_drained.clear()
        return dispatch_id

    def _finish_workspace_dispatch(
        self,
        *,
        dispatch_id: int,
        result: ExecResult | None = None,
        error: BaseException | None = None,
    ) -> None:
        if dispatch_id not in self._active_workspace_dispatches:
            raise RuntimeError("Managed runner workspace dispatch owner is not active.")
        settlement = _workspace_dispatch_settlement_kind(result=result, error=error)
        if settlement in {"complete", "runner_quiescent"}:
            if settlement == "runner_quiescent":
                self._workspace_target_unavailable_after_dispatch = True
            self._retire_workspace_dispatch(dispatch_id)
            return
        if settlement == "uncertain":
            self._retire_workspace_dispatch(
                dispatch_id,
                error=RuntimeError(
                    "Managed runner command completion did not prove workspace mutation quiescence."
                ),
            )
            return

        if not runner_pending_command_settlement_cancellation_safe(self._runner):
            self._retire_workspace_dispatch(
                dispatch_id,
                error=RuntimeError(
                    "Managed runner deferred command settlement is not cancellation-safe."
                ),
            )
            return

        async def settle_deferred_dispatch() -> None:
            settlement_error: BaseException | None = None
            try:
                settled = await self._runner.await_pending_command_settlement()
                if type(settled) is not bool:
                    raise TypeError("Runner await_pending_command_settlement must return a bool.")
                if not settled:
                    settlement_error = RuntimeError(
                        "Managed runner deferred command cleanup did not prove "
                        "workspace mutation quiescence."
                    )
            except asyncio.CancelledError as cancellation:
                settlement_error = unexpected_child_cancellation_error(
                    cancellation,
                    operation="Managed runner deferred command settlement",
                )
            except BaseException as exc:
                settlement_error = detached_workspace_mutation_process_signal(exc) or RuntimeError(
                    "Managed runner deferred command settlement failed."
                )
                del exc
            self._retire_workspace_dispatch(
                dispatch_id,
                error=settlement_error,
            )

        settlement_task = asyncio.create_task(
            settle_deferred_dispatch(),
            name=f"cayu-egress-command-settlement-{dispatch_id}",
        )
        self._workspace_dispatch_settlement_tasks.add(settlement_task)
        settlement_task.add_done_callback(self._workspace_dispatch_settlement_tasks.discard)

    def _retire_workspace_dispatch(
        self,
        dispatch_id: int,
        *,
        error: BaseException | None = None,
    ) -> None:
        if dispatch_id not in self._active_workspace_dispatches:
            raise RuntimeError("Managed runner workspace dispatch owner is not active.")
        self._active_workspace_dispatches.remove(dispatch_id)
        if error is not None:
            self._uncertain_workspace_dispatches[dispatch_id] = error
        if not self._active_workspace_dispatches:
            self._active_workspace_dispatches_drained.set()

    def fence_workspace_dispatch(self, owner_key: str) -> None:
        """Close workload admission while retaining one binding's sync access."""

        owner = require_clean_nonblank(owner_key, "owner_key")
        if owner not in self._workspace_binding_owners:
            raise RuntimeError("Managed runner workspace sync owner is not active.")
        gate_owner = self._workspace_dispatch_gate_owner
        if gate_owner is None:
            self._workspace_dispatch_gate_owner = owner
        elif gate_owner != owner:
            raise RuntimeError("Managed runner workspace dispatch is fenced by another owner.")

    async def prepare_workspace_sync(
        self,
        owner_key: str,
    ) -> asyncio.CancelledError | None:
        """Drain calls admitted before ``owner_key`` performs its authoritative sync."""

        self.fence_workspace_dispatch(owner_key)
        drain_task = asyncio.create_task(
            self._active_workspace_dispatches_drained.wait(),
            name="cayu-egress-workspace-dispatch-drain",
        )
        drain_outcome = await await_shielded_task_outcome(
            drain_task,
            timeout_s=self._teardown_timeout_s,
        )
        if drain_outcome.timed_out:
            drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drain_task
            timeout_error = TimeoutError(
                "Managed runner workspace dispatch did not quiesce within "
                f"{self._teardown_timeout_s:g} seconds."
            )
            if drain_outcome.cancellation is not None:
                raise BaseExceptionGroup(
                    "Managed runner workspace dispatch drain timed out after caller cancellation.",
                    [drain_outcome.cancellation, timeout_error],
                ) from timeout_error
            raise timeout_error
        if drain_outcome.error is not None:
            if drain_outcome.cancellation is not None:
                raise BaseExceptionGroup(
                    "Managed runner workspace dispatch drain failed after caller cancellation.",
                    [drain_outcome.cancellation, drain_outcome.error],
                ) from drain_outcome.error
            raise drain_outcome.error
        process_signal = self._claim_workspace_dispatch_process_signal()
        if process_signal is not None:
            if drain_outcome.cancellation is not None:
                raise BaseExceptionGroup(
                    "Managed runner command settlement carried a process-control "
                    "failure after caller cancellation.",
                    [drain_outcome.cancellation, process_signal],
                ) from process_signal
            raise process_signal from None
        if self._uncertain_workspace_dispatches:
            uncertainties = tuple(self._uncertain_workspace_dispatches.values())
            if len(uncertainties) == 1:
                settlement_error = uncertainties[0]
            else:
                settlement_error = BaseExceptionGroup(
                    "Managed runner command settlements remain uncertain.",
                    list(uncertainties),
                )
            if drain_outcome.cancellation is not None:
                raise BaseExceptionGroup(
                    "Managed runner command settlement remained uncertain after "
                    "caller cancellation.",
                    [drain_outcome.cancellation, settlement_error],
                ) from settlement_error
            raise settlement_error
        return drain_outcome.cancellation

    @contextlib.contextmanager
    def workspace_sync_access(self, owner_key: str) -> Iterator[None]:
        """Allow only one authenticated binding to use the fenced runner."""

        owner = require_clean_nonblank(owner_key, "owner_key")
        if (
            owner not in self._workspace_binding_owners
            or self._workspace_dispatch_gate_owner != owner
            or not self._active_workspace_dispatches_drained.is_set()
        ):
            raise RuntimeError("Managed runner workspace sync access is not authorized.")
        if self._workspace_sync_access_owner is not None:
            raise RuntimeError("Managed runner workspace sync access is already active.")
        self._workspace_sync_access_owner = owner
        token = _EGRESS_WORKSPACE_SYNC_OWNER.set((id(self), owner))
        try:
            yield
        finally:
            _EGRESS_WORKSPACE_SYNC_OWNER.reset(token)
            self._workspace_sync_access_owner = None

    def reopen_exec(self) -> None:
        """Reopen both wrapper and inner execution after out-of-band verification."""

        if self._active_workspace_dispatches:
            raise RuntimeError(
                "Managed runner has active command settlements and cannot be reopened."
            )
        if self._closed:
            super().reopen_exec()
        self._runner.reopen_exec()
        self._uncertain_workspace_dispatches.clear()
        super().reopen_exec()

    async def close(self) -> None:
        await self.finalize(outcome=None)

    async def revoke_authority(self) -> bool:
        return await self._authority_revoker.revoke()

    def _egress_authority_cutover_request(
        self,
        *,
        authorized: EgressAuthorityTransitionRecord,
        owner_fingerprint: str,
        target_authority: EgressAuthorityIdentity,
        target_broker: TransparentEgressBroker,
        target_grants: tuple[VirtualCredentialGrant, ...],
        target_credential_env: Mapping[str, str],
        target_egress_destinations: tuple[str, ...],
    ) -> EgressAuthorityCutoverRequest:
        return EgressAuthorityCutoverRequest(
            session_id=authorized.session_id,
            environment_name=authorized.environment_name,
            owner_fingerprint=owner_fingerprint,
            environment_fingerprint=self._environment_fingerprint,
            runner=self._runner,
            current_binding=self._egress_binding,
            expected_authority=authorized.expected_authority,
            target_authority=target_authority,
            target_broker=target_broker,
            target_grants=target_grants,
            target_env_overlay=target_credential_env,
            target_egress_destinations=target_egress_destinations,
            revoke_current_authority=self._authority_revoker.revoke,
            ca_cert_host_path=os.path.join(self._ca_dir, "ca.pem"),
            guest_ca_path=_required_binding_field(
                self._egress_binding,
                "guest_ca_path",
            ),
            invocation_quiescent=True,
        )

    async def _reconcile_egress_authority(
        self,
        *,
        coordinator: EgressAuthorityTransitionCoordinator,
        authorized: EgressAuthorityTransitionRecord,
        owner_token: str,
        target_authority: EgressAuthorityIdentity,
    ) -> EgressAuthorityTransitionRecord:
        """Read back and authenticate one durable interrupted cutover."""

        async with self._egress_cutover_lock:
            owner_fingerprint = egress_authority_owner_fingerprint(owner_token)
            if (
                authorized.session_id != self._session_id
                or authorized.environment_name != self._environment_name
                or authorized.owner_fingerprint != owner_fingerprint
            ):
                raise EgressAuthorityTransitionConflict(
                    "Egress reconciliation does not own this session environment allocation."
                )
            harvested_settlement = self._harvest_completed_egress_cutover_settlement_for_retry()

            def redeliver_reconciliation_cancellation(
                cancellation: asyncio.CancelledError | None,
                cancellation_requests_consumed: int,
                *,
                failure: BaseException | None = None,
            ) -> None:
                carried = cancellation or harvested_settlement.cancellation
                if carried is None:
                    return
                secondary: list[BaseException] = []
                if (
                    cancellation is not None
                    and harvested_settlement.cancellation is not None
                    and harvested_settlement.cancellation is not cancellation
                ):
                    secondary.append(harvested_settlement.cancellation)
                if failure is not None:
                    secondary.append(failure)
                if (
                    harvested_settlement.failure is not None
                    and harvested_settlement.failure is not failure
                ):
                    secondary.append(harvested_settlement.failure)
                restore_task_cancellation_requests(
                    cancellation_requests_consumed
                    + harvested_settlement.cancellation_requests_consumed,
                    cancellation=carried,
                )
                if len(secondary) == 1:
                    raise carried from secondary[0]
                if secondary:
                    raise carried from BaseExceptionGroup(
                        "Egress reconciliation retained multiple prior signals.",
                        secondary,
                    )
                raise carried

            observed_environment_fingerprint = await self._adapter.egress_environment_fingerprint(
                self._runner
            )
            if observed_environment_fingerprint != self._environment_fingerprint:
                raise EgressAuthorityTransitionConflict(
                    "Egress reconciliation backend allocation identity changed."
                )
            if (
                self._egress_cutover_settlement is not None
                and not self._egress_cutover_settlement.task.done()
            ):
                raise EgressAuthorityTransitionConflict(
                    "A prior egress cutover mutation still requires local settlement."
                )
            if self._audit is None:
                raise EgressAuthorityTransitionConflict(
                    "Egress reconciliation requires the managed audit owner."
                )
            self._close_exec("egress authority reconciliation is in progress")
            self._egress_cutover_active = True
            target_is_bound = (
                self._egress_binding.authority_fingerprint == target_authority.fingerprint
                and self._egress_binding.authority_generation == target_authority.generation
            )
            activation_verified = False
            try:
                self._require_egress_cutover_quiescent(
                    allow_completed_cutover_settlement=True,
                )
                await self._audit.drain()
                request = self._egress_authority_cutover_request(
                    authorized=authorized,
                    owner_fingerprint=owner_fingerprint,
                    target_authority=target_authority,
                    target_broker=self._authority_revoker._broker,
                    target_grants=self._egress_grants,
                    target_credential_env=_guest_environment(
                        self._fixed_environment, self._egress_grants
                    ),
                    target_egress_destinations=self._egress_destinations,
                )
                reconciliation_task = asyncio.create_task(
                    coordinator.reconcile(
                        current=authorized,
                        adapter=self._adapter,
                        request=request,
                        owner_token=owner_token,
                    ),
                    name=(f"cayu-egress-authority-reconcile-{authorized.transition_id}"),
                )
                outcome = await await_shielded_task_outcome(
                    reconciliation_task,
                    timeout_s=DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS,
                    timeout_after_cancellation_s=(DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS),
                )
                if outcome.timed_out:
                    self._egress_cutover_settlement = _RetainedEgressCutoverSettlement(
                        task=reconciliation_task,
                        request=request,
                        target_revoker=self._authority_revoker,
                        target_redactor=self._output_redactor,
                        target_audit=self._audit,
                        target_resources_transferred=True,
                    )
                    attention = EgressAuthorityCutoverNeedsAttention(
                        "Egress authority readback did not settle within the bounded "
                        "ownership window.",
                        replacement_binding=(self._egress_binding if target_is_bound else None),
                        environment_fingerprint=self._environment_fingerprint,
                        target_authority_installed=target_is_bound,
                        settlement_task=reconciliation_task,
                        cancellation=outcome.cancellation,
                        cancellation_requests_consumed=(outcome.cancellation_requests_consumed),
                    )
                    self._egress_cutover_needs_attention = True
                    if outcome.cancellation is not None:
                        restore_task_cancellation_requests(
                            outcome.cancellation_requests_consumed,
                            cancellation=outcome.cancellation,
                        )
                        raise outcome.cancellation from attention
                    raise attention
                if outcome.error is not None:
                    reconciliation_fatal = _egress_transition_fatal_signal(outcome.error)
                    if reconciliation_fatal is None and outcome.error.__cause__ is not None:
                        reconciliation_fatal = _egress_transition_fatal_signal(
                            outcome.error.__cause__
                        )
                    if reconciliation_fatal is not None:
                        if (
                            outcome.cancellation is not None
                            or harvested_settlement.cancellation is not None
                        ):
                            reconciliation_fatal.add_note(
                                "Cancellation also arrived while egress reconciliation "
                                "was being durably fenced."
                            )
                        raise reconciliation_fatal from None
                    redeliver_reconciliation_cancellation(
                        outcome.cancellation,
                        outcome.cancellation_requests_consumed,
                        failure=outcome.error,
                    )
                    if isinstance(outcome.error, asyncio.CancelledError):
                        raise unexpected_child_cancellation_error(
                            outcome.error,
                            operation="Egress authority reconciliation",
                        ) from outcome.error
                    raise outcome.error
                active = outcome.result
                if (
                    type(active) is not EgressAuthorityTransitionRecord
                    or active.state is not EgressAuthorityTransitionState.ACTIVE
                    or not target_is_bound
                ):
                    attention = EgressAuthorityCutoverNeedsAttention(
                        "Backend readback did not prove the exact target authority; "
                        "the environment remains fenced.",
                        replacement_binding=(self._egress_binding if target_is_bound else None),
                        environment_fingerprint=self._environment_fingerprint,
                        target_authority_installed=target_is_bound,
                    )
                    redeliver_reconciliation_cancellation(
                        outcome.cancellation,
                        outcome.cancellation_requests_consumed,
                        failure=attention,
                    )
                    if harvested_settlement.failure is not None:
                        raise attention from harvested_settlement.failure
                    raise attention
                self._egress_cutover_settlement = None
                self._egress_cutover_needs_attention = False
                self._complete_parked_authority_adoption()
                self._open_exec()
                activation_verified = True
                redeliver_reconciliation_cancellation(
                    outcome.cancellation,
                    outcome.cancellation_requests_consumed,
                )
                return active
            except BaseException:
                if not activation_verified:
                    self._egress_cutover_needs_attention = True
                raise
            finally:
                self._egress_cutover_active = False

    async def _adopt_egress_authority(
        self,
        *,
        coordinator: EgressAuthorityTransitionCoordinator,
        authorized: EgressAuthorityTransitionRecord,
        owner_token: str,
        target_authority: EgressAuthorityIdentity,
        target_broker: TransparentEgressBroker,
        target_grants: tuple[VirtualCredentialGrant, ...],
        target_credential_env: Mapping[str, str],
        target_egress_destinations: tuple[str, ...],
        target_revoker: _EgressAuthorityRevoker,
        target_redactor: SecretRedactor,
        target_audit: _EgressAuditBridge,
    ) -> EgressAuthorityTransitionRecord:
        """Fence the wrapper, rotate its inner path, and transfer cleanup ownership."""

        async with self._egress_cutover_lock:
            owner_fingerprint = egress_authority_owner_fingerprint(owner_token)
            if (
                authorized.session_id != self._session_id
                or authorized.environment_name != self._environment_name
                or authorized.owner_fingerprint != owner_fingerprint
            ):
                raise EgressAuthorityTransitionConflict(
                    "Egress cutover does not own this session environment allocation."
                )
            try:
                observed_environment_fingerprint = (
                    await self._adapter.egress_environment_fingerprint(self._runner)
                )
                if observed_environment_fingerprint != self._environment_fingerprint:
                    raise EgressAuthorityTransitionConflict(
                        "Egress cutover backend allocation identity changed."
                    )
                if self._egress_cutover_needs_attention:
                    raise EgressAuthorityTransitionConflict(
                        "The live environment has an unresolved egress-authority cutover."
                    )
                self._close_exec("egress authority cutover is in progress")
                self._egress_cutover_active = True
                self._require_egress_cutover_quiescent()
                if self._audit is not None:
                    await self._audit.drain()
                request = self._egress_authority_cutover_request(
                    authorized=authorized,
                    owner_fingerprint=owner_fingerprint,
                    target_authority=target_authority,
                    target_broker=target_broker,
                    target_grants=target_grants,
                    target_credential_env=target_credential_env,
                    target_egress_destinations=target_egress_destinations,
                )
                active, result = await coordinator.install(
                    authorized=authorized,
                    adapter=self._adapter,
                    request=request,
                    owner_token=owner_token,
                )
            except EgressAuthorityCutoverNeedsAttention as exc:
                replacement = exc.replacement_binding
                fatal_cause = (
                    None
                    if exc.__cause__ is None
                    else _egress_transition_fatal_signal(exc.__cause__)
                )
                target_resources_transferred = False
                if exc.target_authority_installed and type(replacement) is EgressBinding:
                    self._replace_egress_authority_resources(
                        binding=replacement,
                        revoker=target_revoker,
                        grants=target_grants,
                        destinations=target_egress_destinations,
                        redactor=target_redactor,
                        audit=target_audit,
                    )
                    target_resources_transferred = True
                elif not exc.target_authority_installed:
                    cleanup_errors: list[BaseException] = []
                    try:
                        await target_revoker.revoke()
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                    try:
                        await target_audit.drain()
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                    if cleanup_errors:
                        self._egress_cutover_needs_attention = True
                        if fatal_cause is not None:
                            fatal_cause.add_note(
                                "Egress cutover ambiguity was durable, but staged target "
                                "cleanup also failed."
                            )
                            secondary_failures = [
                                *([] if exc.cancellation is None else [exc.cancellation]),
                                *cleanup_errors,
                            ]
                            raise fatal_cause from BaseExceptionGroup(
                                "Egress cutover staged target cleanup failed.",
                                secondary_failures,
                            )
                        if exc.cancellation is not None:
                            restore_task_cancellation_requests(
                                exc.cancellation_requests_consumed,
                                cancellation=exc.cancellation,
                            )
                            raise exc.cancellation from BaseExceptionGroup(
                                "Egress cutover ambiguity preceded staged target cleanup failure.",
                                [exc, *cleanup_errors],
                            )
                        raise BaseExceptionGroup(
                            "Egress cutover needs attention and staged target cleanup failed.",
                            [exc, *cleanup_errors],
                        ) from exc
                if isinstance(exc.settlement_task, asyncio.Task):
                    self._egress_cutover_settlement = _RetainedEgressCutoverSettlement(
                        task=exc.settlement_task,
                        request=request,
                        target_revoker=target_revoker,
                        target_redactor=target_redactor,
                        target_audit=target_audit,
                        target_resources_transferred=target_resources_transferred,
                    )
                self._egress_cutover_needs_attention = True
                if fatal_cause is not None:
                    if exc.cancellation is not None:
                        fatal_cause.add_note(
                            "Caller cancellation also arrived while the egress cutover "
                            "was being durably fenced."
                        )
                    raise fatal_cause from None
                if exc.cancellation is not None:
                    restore_task_cancellation_requests(
                        exc.cancellation_requests_consumed,
                        cancellation=exc.cancellation,
                    )
                    raise exc.cancellation from exc
                raise
            except EgressAuthorityTransitionConflict as original:
                cleanup_errors: list[BaseException] = []
                try:
                    await target_revoker.revoke()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                try:
                    await target_audit.drain()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                self._close_exec("egress authority cutover ownership is unresolved")
                self._egress_cutover_needs_attention = True
                if cleanup_errors:
                    raise BaseExceptionGroup(
                        "Egress transition ownership was lost and target cleanup failed.",
                        [original, *cleanup_errors],
                    ) from original
                raise
            except BaseException as original:
                cleanup_errors: list[BaseException] = []
                try:
                    await target_revoker.revoke()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                try:
                    await target_audit.drain()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                if not self._parked_for_authority_adoption:
                    self._open_exec()
                if cleanup_errors:
                    fatal_signal = _egress_transition_fatal_signal(original)
                    if fatal_signal is not None:
                        raise fatal_signal from BaseExceptionGroup(
                            "Egress cutover target cleanup failed after a fatal signal.",
                            cleanup_errors,
                        )
                    if isinstance(original, asyncio.CancelledError):
                        restore_task_cancellation_requests(
                            _cutover_cancellation_requests(original),
                            cancellation=original,
                        )
                        raise original from BaseExceptionGroup(
                            "Egress cutover target cleanup failed after cancellation.",
                            cleanup_errors,
                        )
                    raise BaseExceptionGroup(
                        "Egress cutover failed and target authority cleanup also failed.",
                        [original, *cleanup_errors],
                    ) from original
                if isinstance(original, asyncio.CancelledError):
                    restore_task_cancellation_requests(
                        _cutover_cancellation_requests(original),
                        cancellation=original,
                    )
                raise
            else:
                if result is None:
                    self._egress_cutover_needs_attention = True
                    raise RuntimeError("Active egress cutover omitted its live binding result.")
                self._replace_egress_authority_resources(
                    binding=result.binding,
                    revoker=target_revoker,
                    grants=target_grants,
                    destinations=target_egress_destinations,
                    redactor=target_redactor,
                    audit=target_audit,
                )
                self._complete_parked_authority_adoption()
                self._open_exec()
                if result.cancellation is not None:
                    restore_task_cancellation_requests(
                        result.cancellation_requests_consumed,
                        cancellation=result.cancellation,
                    )
                    raise result.cancellation
                return active
            finally:
                self._egress_cutover_active = False

    async def _renew_egress_authority(
        self,
        *,
        authority: EgressAuthorityIdentity,
        target_grants: tuple[VirtualCredentialGrant, ...],
        target_credential_env: Mapping[str, str],
        target_egress_destinations: tuple[str, ...],
        target_revoker: _EgressAuthorityRevoker,
        target_redactor: SecretRedactor,
        target_audit: _EgressAuditBridge,
    ) -> None:
        """Restore fresh grants on one exact parked allocation before reopening it."""

        async with self._egress_cutover_lock:
            if not self._parked_for_authority_adoption:
                raise EgressAuthorityTransitionConflict(
                    "Egress authority renewal requires the exact parked allocation."
                )
            if (
                self._egress_binding.authority_fingerprint != authority.fingerprint
                or self._egress_binding.authority_generation != authority.generation
                or self._adapter.runner_kind != authority.runner_kind
            ):
                raise EgressAuthorityTransitionConflict(
                    "Egress authority renewal cannot change the parked authority identity."
                )
            observed_environment_fingerprint = await self._adapter.egress_environment_fingerprint(
                self._runner
            )
            if observed_environment_fingerprint != self._environment_fingerprint:
                raise EgressAuthorityTransitionConflict(
                    "Egress authority renewal backend allocation identity changed."
                )
            self._close_exec("egress authority renewal is in progress")
            self._egress_cutover_active = True
            broker = self._authority_revoker._broker
            renewed = False
            try:
                self._require_egress_cutover_quiescent()
                broker.renew_authority(target_grants)
                renewed = True
                renewed_environment_fingerprint = await self._adapter.renew_authority(
                    EgressAuthorityRenewalRequest(
                        session_id=self._session_id,
                        environment_name=self._environment_name,
                        environment_fingerprint=self._environment_fingerprint,
                        runner=self._runner,
                        current_binding=self._egress_binding,
                        authority=authority,
                        renewed_grants=target_grants,
                        renewed_env_overlay=target_credential_env,
                        egress_destinations=target_egress_destinations,
                        ca_cert_host_path=os.path.join(self._ca_dir, "ca.pem"),
                        guest_ca_path=_required_binding_field(
                            self._egress_binding,
                            "guest_ca_path",
                        ),
                        invocation_quiescent=True,
                    )
                )
                if renewed_environment_fingerprint != self._environment_fingerprint:
                    raise EgressAuthorityTransitionConflict(
                        "Egress authority renewal verified a different backend allocation."
                    )
            except BaseException as original:
                cleanup_errors: list[BaseException] = []
                if renewed:
                    try:
                        await target_revoker.revoke()
                    except BaseException as cleanup_error:
                        cleanup_errors.append(cleanup_error)
                try:
                    await target_audit.drain()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                if cleanup_errors:
                    self._replace_egress_authority_resources(
                        binding=self._egress_binding,
                        revoker=target_revoker,
                        grants=target_grants,
                        destinations=target_egress_destinations,
                        redactor=target_redactor,
                        audit=target_audit,
                    )
                    self._egress_cutover_needs_attention = True
                    raise BaseExceptionGroup(
                        "Egress authority renewal failed and fresh authority cleanup also failed.",
                        [original, *cleanup_errors],
                    ) from original
                raise
            else:
                self._replace_egress_authority_resources(
                    binding=self._egress_binding,
                    revoker=target_revoker,
                    grants=target_grants,
                    destinations=target_egress_destinations,
                    redactor=target_redactor,
                    audit=target_audit,
                )
                self._complete_parked_authority_adoption()
                self._open_exec()
            finally:
                self._egress_cutover_active = False

    def _harvest_completed_egress_cutover_settlement_for_retry(
        self,
    ) -> _HarvestedEgressCutoverSettlement:
        """Adopt a quiescent late result before exact backend reconciliation."""

        owner = self._egress_cutover_settlement
        if owner is None or not owner.task.done():
            return _HarvestedEgressCutoverSettlement()
        settlement_result: Any = None
        settlement_error: BaseException | None = None
        try:
            settlement_result = owner.task.result()
        except BaseException as exc:
            settlement_error = exc
        fatal_signal = (
            None if settlement_error is None else _egress_transition_fatal_signal(settlement_error)
        )
        if (
            fatal_signal is None
            and settlement_error is not None
            and settlement_error.__cause__ is not None
        ):
            fatal_signal = _egress_transition_fatal_signal(settlement_error.__cause__)
        if fatal_signal is not None:
            raise fatal_signal from None
        if isinstance(settlement_error, asyncio.CancelledError):
            settlement_error = unexpected_child_cancellation_error(
                settlement_error,
                operation="Egress authority retained cutover settlement",
            )

        replacement: EgressBinding | None = None
        cancellation: asyncio.CancelledError | None = None
        cancellation_requests_consumed = 0
        if type(settlement_result) is EgressAuthorityCutoverResult:
            replacement = settlement_result.binding
            cancellation = settlement_result.cancellation
            cancellation_requests_consumed = settlement_result.cancellation_requests_consumed
        elif isinstance(settlement_error, EgressAuthorityCutoverNeedsAttention):
            candidate = settlement_error.replacement_binding
            if type(candidate) is EgressBinding:
                replacement = candidate
            cancellation = settlement_error.cancellation
            cancellation_requests_consumed = settlement_error.cancellation_requests_consumed
        if not owner.target_resources_transferred and replacement is not None:
            if (
                replacement.authority_fingerprint != owner.request.target_authority.fingerprint
                or replacement.authority_generation != owner.request.target_authority.generation
            ):
                raise EgressAuthorityTransitionConflict(
                    "Late egress cutover settlement returned a different target authority."
                ) from settlement_error
            self._replace_egress_authority_resources(
                binding=replacement,
                revoker=owner.target_revoker,
                grants=owner.request.target_grants,
                destinations=owner.request.target_egress_destinations,
                redactor=owner.target_redactor,
                audit=owner.target_audit,
            )
            self._egress_cutover_settlement = replace(
                owner,
                target_resources_transferred=True,
            )
        return _HarvestedEgressCutoverSettlement(
            failure=settlement_error,
            cancellation=cancellation,
            cancellation_requests_consumed=cancellation_requests_consumed,
        )

    def _require_egress_cutover_quiescent(
        self,
        *,
        allow_completed_cutover_settlement: bool = False,
    ) -> None:
        if self._closed or self._finalization_started or self._binding_release_started:
            raise RuntimeError("Managed runner finalization overlaps egress cutover.")
        if self._binding_admissions or self._workspace_sync_access_owner is not None:
            raise RuntimeError("Workspace binding activity overlaps egress cutover.")
        if self._active_workspace_dispatches or self._workspace_dispatch_settlement_tasks:
            raise RuntimeError("Runner work remains active at the egress cutover boundary.")
        if self._uncertain_workspace_dispatches:
            raise RuntimeError("Runner work settlement is ambiguous at egress cutover.")
        if self._runner_close_task is not None or self._binding_close_task is not None:
            raise RuntimeError("Environment cleanup overlaps egress cutover.")
        if self._authority_parking_task is not None and not self._authority_parking_task.done():
            raise RuntimeError("Environment parking remains in flight during egress cutover.")
        if self._egress_cutover_settlement is not None:
            if not self._egress_cutover_settlement.task.done():
                raise RuntimeError("A prior egress cutover mutation remains in flight.")
            if not allow_completed_cutover_settlement:
                raise RuntimeError("A prior egress cutover settlement requires reconciliation.")
        if (
            self._egress_binding.authority_fingerprint is None
            or self._egress_binding.authority_generation is None
        ):
            raise RuntimeError("Live egress binding has no immutable authority identity.")

    def _replace_egress_authority_resources(
        self,
        *,
        binding: EgressBinding,
        revoker: _EgressAuthorityRevoker,
        grants: tuple[VirtualCredentialGrant, ...],
        destinations: tuple[str, ...],
        redactor: SecretRedactor,
        audit: _EgressAuditBridge,
    ) -> None:
        self._egress_binding = binding
        revoker.teardown_timeout_s = binding.teardown_timeout_s
        self._authority_revoker = revoker
        self._egress_grants = grants
        self._egress_destinations = destinations
        self._output_redactor = self._output_redactor.merged_with(redactor)
        self._audit = audit
        if self._teardown_binding is not None:
            self._teardown_binding.replace_authority_resources(
                grants=grants,
                redactor=redactor,
                audit=audit,
                emitter=self._teardown_binding._emitter,
                agent_name=self._teardown_binding._agent_name,
                execution_profile_fingerprint=(
                    self._teardown_binding._execution_profile_fingerprint
                ),
            )
        self._teardown_timeout_s = binding.teardown_timeout_s

    async def _settle_retained_egress_cutover_for_finalization(
        self,
        *,
        deadline: float,
    ) -> BaseException | None:
        """Own a late provider mutation before any environment cleanup can overlap it."""

        owner = self._egress_cutover_settlement
        if owner is None:
            return None
        outcome = await await_shielded_task_outcome(
            owner.task,
            timeout_s=self._remaining_teardown_time(deadline),
        )
        if outcome.timed_out:
            attention = EgressAuthorityCutoverNeedsAttention(
                "Egress cutover still has an unsettled provider mutation; "
                "environment cleanup remains fenced.",
                replacement_binding=None,
                environment_fingerprint=owner.request.environment_fingerprint,
                settlement_task=owner.task,
                cancellation=outcome.cancellation,
                cancellation_requests_consumed=outcome.cancellation_requests_consumed,
            )
            if outcome.cancellation is not None:
                restore_task_cancellation_requests(
                    outcome.cancellation_requests_consumed,
                    cancellation=outcome.cancellation,
                )
                raise outcome.cancellation from attention
            raise attention

        settlement_error = outcome.error
        if isinstance(settlement_error, asyncio.CancelledError):
            settlement_error = unexpected_child_cancellation_error(
                settlement_error,
                operation="Egress authority cutover settlement",
            )
        if not owner.target_resources_transferred:
            replacement: EgressBinding | None = None
            if type(outcome.result) is EgressAuthorityCutoverResult:
                replacement = outcome.result.binding
            elif isinstance(outcome.error, EgressAuthorityCutoverNeedsAttention):
                candidate = outcome.error.replacement_binding
                if type(candidate) is EgressBinding:
                    replacement = candidate

            if replacement is not None and (
                replacement.authority_fingerprint == owner.request.target_authority.fingerprint
                and replacement.authority_generation == owner.request.target_authority.generation
            ):
                self._replace_egress_authority_resources(
                    binding=replacement,
                    revoker=owner.target_revoker,
                    grants=owner.request.target_grants,
                    destinations=owner.request.target_egress_destinations,
                    redactor=owner.target_redactor,
                    audit=owner.target_audit,
                )
            else:
                cleanup_errors: list[BaseException] = []
                try:
                    await owner.target_revoker.revoke(
                        timeout_s=self._remaining_teardown_time(deadline)
                    )
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                try:
                    async with asyncio.timeout(self._remaining_teardown_time(deadline)):
                        await owner.target_audit.drain()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
                if cleanup_errors:
                    raise BaseExceptionGroup(
                        "Egress cutover settlement and staged target cleanup failed.",
                        [
                            *([] if settlement_error is None else [settlement_error]),
                            *cleanup_errors,
                        ],
                    )

        self._egress_cutover_settlement = None
        self._egress_cutover_needs_attention = False
        if outcome.cancellation is not None:
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed,
                cancellation=outcome.cancellation,
            )
            if settlement_error is not None:
                raise outcome.cancellation from settlement_error
            raise outcome.cancellation
        return settlement_error

    async def finalize(self, *, outcome: str | None) -> None:
        await self._finalize(
            outcome=outcome,
            require_workspace_mutations_quiescent=False,
        )

    def defer_finalization_settlement(
        self,
        *,
        outcome: str | None,
        prerequisite_task: asyncio.Task[None] | None = None,
    ) -> asyncio.Task[None]:
        """Own incomplete finalization until every retained phase settles."""

        if prerequisite_task is not None:
            if not isinstance(prerequisite_task, asyncio.Task):
                raise TypeError("Factory cleanup prerequisite must be an asyncio Task.")
            if prerequisite_task is self._factory_cleanup_settlement_task:
                raise ValueError("Factory cleanup settlement cannot depend on itself.")
            if prerequisite_task not in self._settled_factory_cleanup_prerequisite_tasks:
                self._factory_cleanup_prerequisite_tasks.add(prerequisite_task)
        self._register_runner_action(
            "detach" if outcome == "interrupted" else "remove",
            outcome=outcome,
        )
        current = self._factory_cleanup_settlement_task
        if current is not None:
            if not current.done():
                return current
            # A later release can escalate a completed detach into terminal
            # removal. Its cleanup needs a new owner rather than the successful
            # task for the earlier action.
            with contextlib.suppress(BaseException):
                current.result()
            self._factory_cleanup_settlement_task = None

        async def settle() -> None:
            retry_delay = _FACTORY_CLEANUP_RETRY_INITIAL_BACKOFF_SECONDS
            while True:

                async def run_finalization_attempt() -> BaseException | None:
                    try:
                        await self.finalize(outcome=outcome)
                    except BaseException as attempt_error:
                        # Complete the child task normally so a provider's
                        # child-only CancelledError cannot be mistaken for
                        # cancellation of this settlement owner.
                        return attempt_error
                    return None

                finalization_task = asyncio.create_task(
                    run_finalization_attempt(),
                    name="cayu-virtual-egress-factory-finalization-attempt",
                )
                finalization = await await_shielded_task_outcome(finalization_task)
                error = (
                    finalization.error if finalization.error is not None else finalization.result
                )
                if error is not None:
                    self._factory_cleanup_prerequisite_tasks.update(
                        prerequisite
                        for prerequisite in _environment_factory_settlement_tasks((error,))
                        if prerequisite not in self._settled_factory_cleanup_prerequisite_tasks
                    )
                if finalization.cancellation is not None:
                    if error is None:
                        raise finalization.cancellation
                    fatal_signal = binding_finalize_fatal_signal(error)
                    if fatal_signal is not None:
                        raise BaseExceptionGroup(
                            "Virtual-egress cleanup encountered a fatal signal "
                            "after settlement cancellation.",
                            [finalization.cancellation, error],
                        ) from error
                    raise finalization.cancellation from error
                if error is None:
                    if (
                        self._finalization_request_completed()
                        and not self._factory_cleanup_prerequisite_tasks
                    ):
                        return
                    continue
                if (
                    self._finalization_request_completed()
                    and not self._factory_cleanup_prerequisite_tasks
                ):
                    return
                fatal_signal = binding_finalize_fatal_signal(error)
                if fatal_signal is not None:
                    raise fatal_signal from error
                # Resume the exact retained phase tasks after every
                # recoverable provider failure, including child-only
                # cancellation. The bounded exponential delay prevents an
                # immediate failure from busy-looping while preserving the
                # same ownership fence.
                await asyncio.sleep(retry_delay)
                retry_delay = min(
                    retry_delay * 2,
                    _FACTORY_CLEANUP_RETRY_MAX_BACKOFF_SECONDS,
                )

        current = asyncio.create_task(
            settle(),
            name="cayu-virtual-egress-factory-finalization-settlement",
        )
        self._factory_cleanup_settlement_task = current
        return current

    async def _drain_factory_cleanup_prerequisites(self, *, deadline: float) -> None:
        """Reach terminal predecessor ownership before another finalization."""

        while self._factory_cleanup_prerequisite_tasks:
            prerequisite = next(iter(self._factory_cleanup_prerequisite_tasks))
            remaining = deadline - asyncio.get_running_loop().time()
            prerequisite_outcome = (
                ShieldedTaskOutcome[None](timed_out=True)
                if remaining <= 0
                else await await_shielded_task_outcome(
                    prerequisite,
                    timeout_s=remaining,
                )
            )
            if prerequisite_outcome.timed_out:
                timeout_error = TimeoutError(
                    "Virtual-egress predecessor cleanup did not complete within "
                    f"{self._teardown_timeout_s:g} seconds."
                )
                attach_environment_factory_cleanup_settlement_task(
                    timeout_error,
                    prerequisite,
                )
                if prerequisite_outcome.cancellation is not None:
                    cancellation_group = BaseExceptionGroup(
                        "Virtual-egress predecessor cleanup timed out after caller cancellation.",
                        [prerequisite_outcome.cancellation, timeout_error],
                    )
                    attach_environment_factory_cleanup_settlement_task(
                        cancellation_group,
                        prerequisite,
                    )
                    raise cancellation_group from timeout_error
                raise timeout_error
            prerequisite_error = prerequisite_outcome.error
            nested_prerequisites = (
                ()
                if prerequisite_error is None
                else _environment_factory_settlement_tasks((prerequisite_error,))
            )
            self._factory_cleanup_prerequisite_tasks.discard(prerequisite)
            self._settled_factory_cleanup_prerequisite_tasks.add(prerequisite)
            self._factory_cleanup_prerequisite_tasks.update(
                nested
                for nested in nested_prerequisites
                if nested not in self._settled_factory_cleanup_prerequisite_tasks
            )
            if prerequisite_outcome.cancellation is not None:
                if prerequisite_error is None:
                    raise prerequisite_outcome.cancellation
                fatal_signal = binding_finalize_fatal_signal(prerequisite_error)
                if fatal_signal is not None:
                    raise BaseExceptionGroup(
                        "Virtual-egress predecessor cleanup encountered a fatal "
                        "signal after caller cancellation.",
                        [prerequisite_outcome.cancellation, prerequisite_error],
                    ) from prerequisite_error
                raise prerequisite_outcome.cancellation from prerequisite_error
            if prerequisite_error is None:
                continue
            fatal_signal = binding_finalize_fatal_signal(prerequisite_error)
            if fatal_signal is not None:
                raise fatal_signal from prerequisite_error

    def _finalization_request_completed(self) -> bool:
        return (
            self._closed
            and self._completed_runner_action == self._requested_runner_action
            and (
                not self._require_workspace_mutations_quiescent
                or self.workspace_mutations_quiescent
            )
        )

    async def finalize_for_binding(
        self,
        *,
        outcome: str | None,
        require_workspace_mutations_quiescent: bool,
        workspace_owner_key: str | None = None,
    ) -> None:
        if type(require_workspace_mutations_quiescent) is not bool:
            raise TypeError("Managed runner quiescence requirement must be a bool.")
        if outcome in _EGRESS_AUTHORITY_PARKED_OUTCOMES:
            if not require_workspace_mutations_quiescent:
                raise RuntimeError(
                    "Egress authority parking requires workspace mutation quiescence."
                )
            if workspace_owner_key is not None:
                self._retire_workspace_binding_owner(workspace_owner_key)
            elif self._workspace_binding_owners:
                raise RuntimeError("Egress authority parking requires its exact workspace owner.")
            await self._park_for_authority_adoption()
            return
        if require_workspace_mutations_quiescent:
            if workspace_owner_key is None:
                if self._workspace_binding_owners:
                    raise ValueError(
                        "Managed runner binding finalization requires its active owner key."
                    )
            else:
                self._retire_workspace_binding_owner(workspace_owner_key)
        elif workspace_owner_key is not None:
            raise ValueError(
                "Managed runner binding finalization owner requires mutation quiescence."
            )
        if (
            require_workspace_mutations_quiescent
            and not self._require_workspace_mutations_quiescent
        ):
            self.arm_workspace_mutation_quiescence()
        # Preserve the ordinary dispatch seam for wrappers and diagnostics.
        # The quiescence requirement is already monotonic before this await.
        await self.finalize(outcome=outcome)

    async def _park_for_authority_adoption(self) -> None:
        """Fence workload execution without destroying the exact allocation."""

        if self._closed or self._finalization_started or self._binding_release_started:
            raise RuntimeError("Managed runner finalization overlaps egress parking.")
        if self._egress_cutover_active or self._egress_cutover_needs_attention:
            raise RuntimeError("Egress cutover state overlaps allocation parking.")
        if self._binding_admissions or self._workspace_binding_owners:
            raise RuntimeError("Workspace binding ownership overlaps allocation parking.")
        self._close_exec("egress allocation is parked for governed adoption")
        await self._active_workspace_dispatches_drained.wait()
        process_signal = self._claim_workspace_dispatch_process_signal()
        if process_signal is not None:
            raise process_signal from None
        if self._uncertain_workspace_dispatches:
            raise RuntimeError("Runner work settlement is ambiguous at the parking boundary.")
        if self._parked_for_authority_adoption:
            return
        task = self._authority_parking_task
        if task is None:
            task = asyncio.create_task(
                self._adapter.park_runner_for_authority_adoption(self._runner),
                name=f"cayu-egress-authority-park-{self._session_id}",
            )
            self._authority_parking_task = task
        parking = await await_shielded_task_outcome(
            task,
            timeout_s=self._teardown_timeout_s,
        )
        if parking.timed_out:
            raise TimeoutError(
                "Egress allocation parking did not settle within the bounded ownership window."
            )
        if parking.error is not None:
            if parking.cancellation is not None:
                restore_task_cancellation_requests(
                    parking.cancellation_requests_consumed,
                    cancellation=parking.cancellation,
                )
                raise parking.cancellation from parking.error
            raise parking.error
        result = parking.result
        if (
            type(result) is not RunnerFinalizationResult
            or not result.workspace_mutations_quiescent
            or not result.allocation_preserved
        ):
            raise RuntimeError(
                "Egress adapter did not prove quiescence and exact allocation preservation."
            )
        self._parked_for_authority_adoption = True
        if parking.cancellation is not None:
            self._authority_parking_cancellation = parking.cancellation
            self._authority_parking_cancellation_requests = parking.cancellation_requests_consumed

    def _complete_parked_authority_adoption(self) -> None:
        """Reopen binding admission only after verified target activation."""

        if not self._parked_for_authority_adoption:
            return
        if self._workspace_binding_owners or self._active_workspace_dispatches:
            raise RuntimeError("Parked allocation retained invocation-owned work.")
        self._workspace_dispatch_gate_owner = None
        self._parked_for_authority_adoption = False
        self._authority_parking_task = None

    def _take_authority_parking_cancellation(
        self,
    ) -> tuple[asyncio.CancelledError | None, int]:
        cancellation = self._authority_parking_cancellation
        requests = self._authority_parking_cancellation_requests
        self._authority_parking_cancellation = None
        self._authority_parking_cancellation_requests = 0
        return cancellation, requests

    def _retain_authority_parking_cancellation(
        self,
        cancellation: asyncio.CancelledError,
        cancellation_requests_consumed: int,
    ) -> None:
        """Transfer caller cancellation to the exact parked-allocation owner."""

        if not self._parked_for_authority_adoption:
            raise RuntimeError("Caller cancellation cannot outlive an unparked allocation.")
        if not isinstance(cancellation, asyncio.CancelledError):
            raise TypeError("Egress parking cancellation must be CancelledError.")
        if type(cancellation_requests_consumed) is not int or cancellation_requests_consumed < 0:
            raise ValueError("Egress parking cancellation count must be nonnegative.")
        if self._authority_parking_cancellation is None:
            self._authority_parking_cancellation = cancellation
        self._authority_parking_cancellation_requests += cancellation_requests_consumed

    def arm_workspace_mutation_quiescence(self) -> None:
        """Monotonically require quiescence before managed claim release."""

        if self._binding_release_started:
            raise RuntimeError(
                "Managed runner claim release started before workspace ownership "
                "could require mutation quiescence."
            )
        self._require_workspace_mutations_quiescent = True

    def begin_workspace_binding(self) -> None:
        """Fence runner finalization before a binding can mutate its workspace."""

        if self._egress_cutover_active or self._egress_cutover_needs_attention:
            raise RuntimeError("Managed runner egress-authority cutover blocks workspace binding.")
        if self._finalization_started or self._binding_release_started:
            raise RuntimeError(
                "Managed runner finalization started before workspace binding admission."
            )
        if self._binding_admissions:
            raise RuntimeError(
                "Managed runner already has a workspace binding admission in progress."
            )
        if self._workspace_binding_owners:
            raise RuntimeError("Managed runner already has an active stateful workspace binding.")
        self._binding_admissions += 1
        self._binding_admissions_drained.clear()

    def finish_workspace_binding(
        self,
        *,
        require_mutation_quiescence: bool,
        workspace_owner_key: str | None = None,
    ) -> None:
        """Publish a binding's quiescence requirement and retire its admission."""

        if type(require_mutation_quiescence) is not bool:
            raise TypeError("Managed runner binding quiescence requirement must be a bool.")
        if self._binding_admissions <= 0:
            raise RuntimeError("Managed runner workspace binding admission is not active.")
        if require_mutation_quiescence:
            if workspace_owner_key is None:
                raise ValueError("Managed runner workspace binding requires its owner key.")
            owner = require_clean_nonblank(workspace_owner_key, "workspace_owner_key")
            if owner in self._workspace_binding_owners:
                raise RuntimeError("Managed runner received a duplicate workspace owner.")
            self._workspace_binding_owners.add(owner)
            self._workspace_binding_owners_drained.clear()
            self._require_workspace_mutations_quiescent = True
            if self._requested_runner_action == "detach":
                self._requested_runner_action = "quiesce"
        elif workspace_owner_key is not None:
            raise ValueError("Managed runner workspace owner requires mutation quiescence.")
        self._binding_admissions -= 1
        if self._binding_admissions == 0:
            self._binding_admissions_drained.set()

    def _retire_workspace_binding_owner(self, owner_key: str) -> None:
        owner = require_clean_nonblank(owner_key, "workspace_owner_key")
        if owner not in self._workspace_binding_owners:
            raise RuntimeError("Managed runner workspace binding owner is not active.")
        self._workspace_binding_owners.remove(owner)
        if not self._workspace_binding_owners:
            self._workspace_binding_owners_drained.set()

    def owns_workspace_binding(self, owner_key: str) -> bool:
        owner = require_clean_nonblank(owner_key, "workspace_owner_key")
        return owner in self._workspace_binding_owners

    def _close_workspace_dispatch_gate(self) -> None:
        if self._workspace_dispatch_gate_owner is not None:
            return
        if len(self._workspace_binding_owners) > 1:
            raise RuntimeError("Managed runner has multiple active workspace owners.")
        self._workspace_dispatch_gate_owner = next(
            iter(self._workspace_binding_owners),
            "runner-finalization",
        )

    async def _finalize(
        self,
        *,
        outcome: str | None,
        require_workspace_mutations_quiescent: bool,
    ) -> None:
        if type(require_workspace_mutations_quiescent) is not bool:
            raise TypeError("Managed runner quiescence requirement must be a bool.")
        if self._egress_cutover_active:
            raise RuntimeError("Managed runner finalization overlaps egress-authority cutover.")
        self._finalization_started = True
        deadline = asyncio.get_running_loop().time() + self._teardown_timeout_s
        retained_cutover_failure = await self._settle_retained_egress_cutover_for_finalization(
            deadline=deadline
        )
        require_quiescence = (
            self._require_workspace_mutations_quiescent or require_workspace_mutations_quiescent
        )
        requested_action = (
            "quiesce"
            if outcome == "interrupted" and require_quiescence
            else ("detach" if outcome == "interrupted" else "remove")
        )
        # Register an escalation before the first await so an in-flight detach
        # coordinator sees it before releasing the ownership claim.
        if not self._binding_release_started:
            self._register_runner_action(requested_action, outcome=outcome)
            if require_workspace_mutations_quiescent:
                self._require_workspace_mutations_quiescent = True
        try:
            async with asyncio.timeout_at(deadline):
                await self._binding_admissions_drained.wait()
                # A bind admitted before finalization may still need the
                # runner and publishes its exact owner when this event drains.
                # Close dispatch immediately afterward, before the next await.
                self._close_workspace_dispatch_gate()
                await self._active_workspace_dispatches_drained.wait()
                await self._workspace_binding_owners_drained.wait()
                await self._finalize_lock.acquire()
        except TimeoutError as exc:
            raise TimeoutError(
                "Virtual-egress runner finalization did not acquire its binding "
                f"lifecycle boundary within {self._teardown_timeout_s:g} seconds."
            ) from exc
        try:
            require_quiescence = (
                self._require_workspace_mutations_quiescent or require_workspace_mutations_quiescent
            )
            requested_action = (
                "quiesce"
                if outcome == "interrupted" and require_quiescence
                else ("detach" if outcome == "interrupted" else "remove")
            )
            self._register_runner_action(requested_action, outcome=outcome)
            if require_workspace_mutations_quiescent:
                self._require_workspace_mutations_quiescent = True
            # Every entry point shares this lock, so an authenticated owner
            # published by a prior failed finalization is terminal before any
            # later provider lifecycle call begins.
            await self._drain_factory_cleanup_prerequisites(deadline=deadline)
            if self._finalization_request_completed():
                return
            if self._closed:
                self._closed = False
            try:
                await self._finalize_serialized(
                    deadline=deadline,
                    retained_cutover_failure=retained_cutover_failure,
                )
            except BaseException as error:
                # Publish predecessor ownership before releasing the lock.
                # This closes the gap in which another direct finalizer could
                # otherwise enter before the background settlement sees it.
                self._factory_cleanup_prerequisite_tasks.update(
                    prerequisite
                    for prerequisite in _environment_factory_settlement_tasks((error,))
                    if prerequisite not in self._settled_factory_cleanup_prerequisite_tasks
                )
                raise
        finally:
            self._finalize_lock.release()

    async def _finalize_serialized(
        self,
        *,
        deadline: float,
        retained_cutover_failure: BaseException | None = None,
    ) -> None:
        cancellation = (
            asyncio.CancelledError()
            if await self._authority_revoker.revoke(
                timeout_s=self._remaining_teardown_time(deadline)
            )
            else None
        )
        # Do not release enforcement resources unless revocation completed.
        # A revocation error leaves this runner open for a truthful retry.
        errors: list[tuple[str, BaseException]] = []
        if retained_cutover_failure is not None:
            errors.append(("egress authority cutover settlement", retained_cutover_failure))

        def record_timeout(phase: str, failure: BaseException) -> None:
            nonlocal cancellation
            if not isinstance(failure, BaseExceptionGroup):
                errors.append((phase, failure))
                return
            phase_cancellation, timeout_error = _split_cleanup_cancellation(failure)
            cancellation = _surviving_cancellation(cancellation, phase_cancellation)
            if (
                phase_cancellation is not None
                and isinstance(timeout_error, TimeoutError)
                and len(exception_group_children(failure) or ()) == 2
            ):
                errors.append((phase, failure))
                return
            errors.append((phase, timeout_error or failure))

        try:
            runner_outcome = (
                "interrupted"
                if self._requested_runner_action in {"detach", "quiesce"}
                else self._requested_terminal_outcome
            )
            runner_cancelled, runner_result = await self._await_runner_close(
                outcome=runner_outcome,
                deadline=deadline,
            )
            if runner_cancelled:
                cancellation = cancellation or asyncio.CancelledError()
            self._completed_runner_action = self._runner_close_action
            self._completed_runner_result = runner_result
            # A terminal caller may have registered while a preserving action
            # was pending.
            if (
                self._completed_runner_action in {"detach", "quiesce"}
                and self._requested_runner_action == "remove"
            ):
                runner_cancelled, runner_result = await self._await_runner_close(
                    outcome=self._requested_terminal_outcome,
                    deadline=deadline,
                )
                if runner_cancelled:
                    cancellation = cancellation or asyncio.CancelledError()
                self._completed_runner_action = self._runner_close_action
                self._completed_runner_result = runner_result
            if (
                self._require_workspace_mutations_quiescent
                and not runner_result.workspace_mutations_quiescent
            ):
                errors.append(
                    (
                        "runner",
                        RuntimeError(
                            "Managed runner cleanup did not prove workspace mutation quiescence."
                        ),
                    )
                )
        except TimeoutError as exc:
            timeout_failure = _append_prior_cleanup_cancellation(exc, cancellation)
            record_timeout("runner", timeout_failure)
        except BaseExceptionGroup as exc:
            fatal_signal = binding_finalize_fatal_signal(exc)
            if fatal_signal is not None:
                raise
            if exception_tree_contains(exc, TimeoutError):
                timeout_failure = _append_prior_cleanup_cancellation(exc, cancellation)
                record_timeout("runner", timeout_failure)
            else:
                phase_cancellation, cleanup_error = _split_cleanup_cancellation(exc)
                cancellation = _surviving_cancellation(cancellation, phase_cancellation)
                if cleanup_error is not None:
                    errors.append(("runner", cleanup_error))
        except Exception as exc:
            errors.append(("runner", exc))
        # The binding owns the provider ownership claim. Never release it while
        # runner finalization is incomplete: another process could otherwise
        # attach to a sandbox that is still executable under this owner.
        if not errors:
            self._binding_release_started = True
            try:
                if await self._await_close_phase(
                    "_binding_close_task",
                    self._egress_binding.close,
                    deadline=deadline,
                    phase="binding",
                ):
                    cancellation = cancellation or asyncio.CancelledError()
            except TimeoutError as exc:
                timeout_failure = _append_prior_cleanup_cancellation(exc, cancellation)
                record_timeout("binding", timeout_failure)
            except BaseExceptionGroup as exc:
                fatal_signal = binding_finalize_fatal_signal(exc)
                if fatal_signal is not None:
                    raise
                if exception_tree_contains(exc, TimeoutError):
                    timeout_failure = _append_prior_cleanup_cancellation(exc, cancellation)
                    record_timeout("binding", timeout_failure)
                else:
                    phase_cancellation, cleanup_error = _split_cleanup_cancellation(exc)
                    cancellation = _surviving_cancellation(cancellation, phase_cancellation)
                    if cleanup_error is not None:
                        errors.append(("binding", cleanup_error))
            except Exception as exc:
                errors.append(("binding", exc))
        if self._audit is not None and not any(_contains_timeout(error) for _, error in errors):
            try:
                if await self._await_close_phase(
                    "_audit_drain_task",
                    self._audit.drain,
                    deadline=deadline,
                    phase="audit",
                ):
                    cancellation = cancellation or asyncio.CancelledError()
            except TimeoutError as exc:
                timeout_failure = _append_prior_cleanup_cancellation(exc, cancellation)
                record_timeout("audit", timeout_failure)
            except BaseExceptionGroup as exc:
                fatal_signal = binding_finalize_fatal_signal(exc)
                if fatal_signal is not None:
                    raise
                if exception_tree_contains(exc, TimeoutError):
                    timeout_failure = _append_prior_cleanup_cancellation(exc, cancellation)
                    record_timeout("audit", timeout_failure)
                else:
                    phase_cancellation, cleanup_error = _split_cleanup_cancellation(exc)
                    cancellation = _surviving_cancellation(cancellation, phase_cancellation)
                    if cleanup_error is not None:
                        errors.append(("audit", cleanup_error))
            except Exception as exc:
                errors.append(("audit", exc))
        if errors:
            factory_settlement_task = _combine_environment_factory_settlement_tasks(
                _environment_factory_settlement_tasks(tuple(error for _, error in errors))
            )
            if len(errors) == 1 and cancellation is None:
                only_error = errors[0][1]
                details = "; ".join(
                    f"{phase}: {type(error).__name__}: {error}" for phase, error in errors
                )
                if isinstance(only_error, TimeoutError):
                    raise only_error
                cleanup_error = RuntimeError(
                    f"Virtual-egress resource cleanup incomplete: {details}"
                )
                if factory_settlement_task is not None:
                    attach_environment_factory_cleanup_settlement_task(
                        cleanup_error,
                        factory_settlement_task,
                    )
                raise cleanup_error from only_error
            if (
                len(errors) == 1
                and cancellation is not None
                and isinstance(errors[0][1], BaseExceptionGroup)
                and binding_finalize_explicit_cancellation(errors[0][1]) is not None
            ):
                if factory_settlement_task is not None:
                    attach_environment_factory_cleanup_settlement_task(
                        errors[0][1],
                        factory_settlement_task,
                    )
                raise errors[0][1]
            if (
                cancellation is not None
                and len(errors) == 1
                and isinstance(errors[0][1], TimeoutError)
            ):
                cleanup_group = BaseExceptionGroup(
                    "Virtual-egress cleanup failed after caller cancellation.",
                    [cancellation, errors[0][1]],
                )
                if factory_settlement_task is not None:
                    attach_environment_factory_cleanup_settlement_task(
                        cleanup_group,
                        factory_settlement_task,
                    )
                raise cleanup_group from errors[0][1]
            failures = [error for _, error in errors]
            failure_tree = BaseExceptionGroup(
                "Virtual-egress resource cleanup phases failed.",
                failures,
            )
            details = "; ".join(
                f"{phase}: {type(error).__name__}: {error}" for phase, error in errors
            )
            cleanup_error = RuntimeError(f"Virtual-egress resource cleanup incomplete: {details}")
            set_exception_cause(cleanup_error, failure_tree)
            if factory_settlement_task is not None:
                attach_environment_factory_cleanup_settlement_task(
                    cleanup_error,
                    factory_settlement_task,
                )
            if cancellation is not None:
                cleanup_group = BaseExceptionGroup(
                    "Virtual-egress cleanup failed after caller cancellation.",
                    [cancellation, cleanup_error],
                )
                if factory_settlement_task is not None:
                    attach_environment_factory_cleanup_settlement_task(
                        cleanup_group,
                        factory_settlement_task,
                    )
                raise cleanup_group from cleanup_error
            raise cleanup_error from failure_tree
        with contextlib.suppress(Exception):
            shutil.rmtree(self._ca_dir, ignore_errors=True)
        self._closed = True
        if cancellation is not None:
            raise cancellation

    def _register_runner_action(self, action: str, *, outcome: str | None) -> None:
        if action == "remove":
            self._requested_runner_action = "remove"
            self._requested_terminal_outcome = outcome
        elif action == "quiesce" and self._requested_runner_action != "remove":
            self._requested_runner_action = "quiesce"
        elif self._requested_runner_action is None:
            self._requested_runner_action = "detach"

    async def _await_runner_close(
        self,
        *,
        outcome: str | None,
        deadline: float,
    ) -> tuple[bool, RunnerFinalizationResult]:
        action = self._requested_runner_action or (
            "detach" if outcome == "interrupted" else "remove"
        )
        if action not in {"detach", "quiesce", "remove"}:
            raise AssertionError(f"Unsupported managed runner action: {action}")
        cancelled = False
        current = self._runner_close_task
        if current is not None and self._runner_close_action != action:
            # Never overlap provider lifecycle calls. Finish the in-flight
            # action before escalating detach -> remove, and never downgrade a
            # completed terminal removal back to detach.
            if self._runner_close_action == "remove":
                action = "remove"
            else:
                try:
                    cancelled = await _await_bounded_cleanup_task(
                        current,
                        timeout_s=self._remaining_teardown_time(deadline),
                        timeout_message=(
                            "Virtual-egress runner cleanup did not complete within "
                            f"{self._teardown_timeout_s:g} seconds."
                        ),
                    )
                except BaseException:
                    if current.done() and self._runner_close_task is current:
                        self._runner_close_task = None
                        self._runner_close_action = None
                    raise
                self._runner_close_task = None
                self._runner_close_action = None
        if self._runner_close_task is None:

            async def close_runner() -> RunnerFinalizationResult:
                effective_outcome = "interrupted" if action in {"detach", "quiesce"} else outcome
                if action == "quiesce":
                    result = await self._adapter.finalize_runner_for_binding(
                        self._runner,
                        outcome=effective_outcome,
                    )
                else:
                    result = await self._adapter.finalize_runner(
                        self._runner,
                        outcome=effective_outcome,
                    )
                if result is None:
                    return RunnerFinalizationResult(workspace_mutations_quiescent=False)
                if type(result) is not RunnerFinalizationResult:
                    raise TypeError(
                        "SandboxEgressAdapter.finalize_runner must return RunnerFinalizationResult."
                    )
                if (
                    action == "quiesce"
                    and self._adapter.supports_reconnect
                    and not result.allocation_preserved
                ):
                    raise RuntimeError(
                        "Reconnectable egress adapter quiesced an interrupted runner "
                        "without preserving its allocation."
                    )
                return result

            self._runner_close_task = asyncio.create_task(close_runner())
            self._runner_close_action = action
        task = self._runner_close_task
        try:
            task_cancelled = await _await_bounded_cleanup_task(
                task,
                timeout_s=self._remaining_teardown_time(deadline),
                timeout_message=(
                    "Virtual-egress runner cleanup did not complete within "
                    f"{self._teardown_timeout_s:g} seconds."
                ),
            )
            return task_cancelled or cancelled, task.result()
        except BaseException:
            if task.done() and self._runner_close_task is task:
                self._runner_close_task = None
                self._runner_close_action = None
            raise

    def _remaining_teardown_time(self, deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError(
                "Virtual-egress teardown did not complete within "
                f"{self._teardown_timeout_s:g} seconds."
            )
        return remaining

    async def _await_close_phase(
        self,
        task_field: str,
        close: Callable[[], Awaitable[None]],
        *,
        deadline: float,
        phase: str,
    ) -> bool:
        task = getattr(self, task_field)
        if task is None:

            async def run_close() -> None:
                await close()

            task = asyncio.create_task(run_close())
            setattr(self, task_field, task)
        try:
            return await _await_bounded_cleanup_task(
                task,
                timeout_s=self._remaining_teardown_time(deadline),
                timeout_message=(
                    f"Virtual-egress {phase} cleanup did not complete within "
                    f"{self._teardown_timeout_s:g} seconds."
                ),
            )
        except BaseException:
            if task.done() and getattr(self, task_field) is task:
                setattr(self, task_field, None)
            raise

    def resolve_cwd(self, cwd: str | None = None) -> str:
        return self._runner.resolve_cwd(cwd)


class _EgressBinaryStreamCapability(RunnerBinaryStreamCapability):
    def __init__(self, runner: _EgressManagedRunner) -> None:
        self._runner = runner

    async def exec_stream(self, command: ExecCommand, **kwargs: Any) -> ExecResult:
        return await self._runner.exec_stream(command, **kwargs)


class _EgressInteractiveProcessCapability(RunnerInteractiveProcessCapability):
    def __init__(
        self, runner: _EgressManagedRunner, inner: RunnerInteractiveProcessCapability
    ) -> None:
        self._runner = runner
        self._inner = inner

    @property
    def secret_values(self) -> tuple[str, ...]:
        return self._runner._interactive_secret_values(
            (
                *(grant.presented_value for grant in self._runner._egress_grants),
                *self._inner.secret_values,
            )
        )

    @property
    def environment_in_arguments(self) -> bool:
        return self._inner.environment_in_arguments

    async def open_interactive_process(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
    ) -> RunnerInteractiveProcess:
        dispatch_id = self._runner._begin_workspace_dispatch()
        try:
            process = await self._inner.open_interactive_process(
                command, cwd=cwd, env=env, timeout_s=timeout_s
            )
        except BaseException as error:
            pending = self.failed_start_process(error)
            if pending is None:
                self._runner._finish_workspace_dispatch(dispatch_id=dispatch_id, error=error)
            else:
                self.retain_failed_start(
                    error,
                    _EgressInteractiveProcess(
                        self._runner, pending, dispatch_id, self.secret_values
                    ),
                )
            raise
        return _EgressInteractiveProcess(self._runner, process, dispatch_id, self.secret_values)


class _EgressInteractiveProcess(RunnerInteractiveProcess):
    def __init__(
        self,
        runner: _EgressManagedRunner,
        process: RunnerInteractiveProcess,
        dispatch_id: int,
        secret_values: tuple[str, ...],
    ) -> None:
        self._runner = runner
        self._process = process
        self._dispatch_id: int | None = dispatch_id
        self._secret_values = runner._interactive_secret_values(
            (*secret_values, *process.secret_values)
        )

    @property
    def secret_values(self) -> tuple[str, ...]:
        return self._secret_values

    async def write(self, data: bytes) -> None:
        await self._process.write(data)

    async def close_stdin(self) -> None:
        await self._process.close_stdin()

    async def read(self) -> bytes:
        return await self._process.read()

    async def wait(self) -> int:
        return await self._process.wait()

    @property
    def interrupted(self) -> str | None:
        return self._process.interrupted

    async def close(self) -> None:
        try:
            await self._process.close()
        except BaseException as error:
            # An unconfirmed stop leaves workspace quiescence uncertain, which
            # binding finalization treats as such. Retrying close still retries
            # the inner stop.
            self._finish_dispatch(error=error)
            raise
        self._finish_dispatch(result=ExecResult(exit_code=0))

    def _finish_dispatch(
        self, *, result: ExecResult | None = None, error: BaseException | None = None
    ) -> None:
        dispatch_id, self._dispatch_id = self._dispatch_id, None
        if dispatch_id is not None:
            self._runner._finish_workspace_dispatch(
                dispatch_id=dispatch_id, result=result, error=error
            )


async def require_active_egress_transition_environment(
    *,
    environment: Environment,
    transition: EgressAuthorityTransitionRecord,
) -> None:
    """Bind durable activation proof to the environment used by the invocation."""

    if type(environment) is not Environment:
        raise TypeError("Active egress verification requires an Environment.")
    if type(transition) is not EgressAuthorityTransitionRecord:
        raise TypeError("transition must be an EgressAuthorityTransitionRecord.")
    receipt = transition.receipt
    if transition.state is not EgressAuthorityTransitionState.ACTIVE or receipt is None:
        raise EgressAuthorityTransitionConflict(
            "The invocation environment has no durable active egress receipt."
        )
    managed = environment.runner
    if not isinstance(managed, _EgressManagedRunner):
        raise EgressAuthorityTransitionConflict(
            "The activated egress profile resolved a non-managed invocation environment."
        )
    if (
        managed._session_id != transition.session_id
        or managed._environment_name != transition.environment_name
        or managed._environment_fingerprint != receipt.environment_fingerprint
        or managed._adapter.runner_kind != transition.target_authority.runner_kind
        or managed._egress_binding.authority_fingerprint != transition.target_authority.fingerprint
        or managed._egress_binding.authority_generation != transition.target_authority.generation
    ):
        raise EgressAuthorityTransitionConflict(
            "The invocation environment does not match the durable active egress receipt."
        )
    observed_environment_fingerprint = await managed._adapter.egress_environment_fingerprint(
        managed._runner
    )
    if observed_environment_fingerprint != receipt.environment_fingerprint:
        raise EgressAuthorityTransitionConflict(
            "The invocation backend allocation does not match the durable active egress receipt."
        )


async def reactivate_parked_egress_environment(
    *,
    factory_result: EnvironmentFactoryResult,
    factory: EnvironmentFactory,
    expected_authority: EgressAuthorityIdentity,
    session_id: str,
    environment_name: str,
    agent_name: str,
    execution_profile_fingerprint: str | None,
) -> None:
    """Renew and reopen an exact parked allocation without changing its identity."""

    if type(factory_result) is not EnvironmentFactoryResult:
        raise TypeError("Parked egress reuse requires an EnvironmentFactoryResult.")
    if type(expected_authority) is not EgressAuthorityIdentity:
        raise TypeError("Parked egress reuse requires an EgressAuthorityIdentity.")
    if not isinstance(factory, VirtualEgressEnvironmentFactory):
        raise EgressAuthorityTransitionConflict(
            "Parked egress reuse requires its registered virtual-egress factory."
        )
    managed = factory_result.environment.runner
    if not isinstance(managed, _EgressManagedRunner):
        raise EgressAuthorityTransitionConflict(
            "The parked invocation environment is not a Cayu-managed runner."
        )
    if not managed.is_parked_for_authority_adoption:
        raise EgressAuthorityTransitionConflict(
            "The retained invocation environment is no longer parked."
        )
    if (
        managed._adapter.runner_kind != expected_authority.runner_kind
        or managed._egress_binding.authority_fingerprint != expected_authority.fingerprint
        or managed._egress_binding.authority_generation != expected_authority.generation
    ):
        raise EgressAuthorityTransitionConflict(
            "The parked invocation environment has a different egress authority."
        )
    await factory.renew_parked_authority(
        factory_result=factory_result,
        expected_authority=expected_authority,
        session_id=session_id,
        environment_name=environment_name,
        agent_name=agent_name,
        execution_profile_fingerprint=execution_profile_fingerprint,
    )


async def repark_unclaimed_egress_environment_handoff(
    handoff: EgressAuthorityAdoptionResult,
) -> None:
    """Fence an activated allocation again when its invocation never claimed it.

    Cutover reopens the exact runner while the parked registry still owns its
    factory result. An invocation that ends before claiming the handoff must
    park the runner again, so the registry entry stays a usable parked
    allocation that a later resume can renew and reopen.
    """

    if type(handoff) is not EgressAuthorityAdoptionResult:
        raise TypeError("handoff must be EgressAuthorityAdoptionResult.")
    if handoff._claimed:
        return
    managed = handoff.environment.runner
    if not isinstance(managed, _EgressManagedRunner):
        raise EgressAuthorityTransitionConflict(
            "The activated invocation environment is not a Cayu-managed runner."
        )
    if managed.is_parked_for_authority_adoption:
        return
    # Match binding finalization: guest authority is revoked before parking,
    # and a later resume renews it while reopening the allocation.
    revoke_cancelled = await managed.revoke_authority()
    await managed._park_for_authority_adoption()
    cancellation, cancellation_requests = managed._take_authority_parking_cancellation()
    if cancellation is not None:
        restore_task_cancellation_requests(
            cancellation_requests,
            cancellation=cancellation,
        )
        raise cancellation
    if revoke_cancelled:
        raise asyncio.CancelledError()


def unclaimed_egress_handoff_retired(
    handler: EgressAuthorityAdoptionHandler,
    handoff: EgressAuthorityAdoptionResult,
) -> bool:
    """Whether the parked registry no longer holds an unclaimed handoff's allocation."""

    if type(handoff) is not EgressAuthorityAdoptionResult:
        raise TypeError("handoff must be EgressAuthorityAdoptionResult.")
    return not _parked_egress_authority_allocation_held(
        handler,
        session_id=handoff.transition.session_id,
        environment_name=handoff.transition.environment_name,
        factory_result=handoff._factory_result,
    )


def _emission_failed(future: concurrent.futures.Future[Event]) -> bool:
    return future.cancelled() or future.exception() is not None


class _EgressAuditBridge:
    """Turns secret-free ``EgressDecision`` records into runtime events.

    Called synchronously from inside ``broker.handle_request`` (which runs on the
    app loop), so it schedules the async emit onto that loop without blocking.
    """

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        emitter: EventEmitter | None,
        session_id: str,
        interaction_id: str | None,
        agent_name: str,
        environment_name: str,
        execution_profile_fingerprint: str | None,
    ) -> None:
        self._loop = loop
        self._emitter = emitter
        self._session_id = session_id
        self._interaction_id = interaction_id
        self._agent_name = agent_name
        self._environment_name = environment_name
        self._execution_profile_fingerprint = execution_profile_fingerprint
        # Each event on its way, by its number in the order requests completed.
        self._pending: dict[concurrent.futures.Future[Event], int] = {}
        self._scheduled = itertools.count()
        # The numbers of events that could not be emitted, until ``settled`` reports them.
        self._lost: set[int] = set()
        # Open observations, by identity: lists of requests compare equal.
        self._observers: dict[int, list[Event]] = {}

    @contextlib.contextmanager
    def observe(self) -> Iterator[list[Event]]:
        observed: list[Event] = []
        self._observers[id(observed)] = observed
        try:
            yield observed
        finally:
            del self._observers[id(observed)]

    def __call__(self, decision: EgressDecision) -> None:
        if self._emitter is None and not self._observers:
            return
        event = event_with_execution_profile_fingerprint_authority(
            Event(
                type=EventType.EGRESS_REQUEST_AUTHORIZED
                if decision.allowed
                else EventType.EGRESS_REQUEST_DENIED,
                session_id=self._session_id,
                interaction_id=self._interaction_id,
                agent_name=self._agent_name,
                environment_name=self._environment_name,
                payload={
                    "allowed": decision.allowed,
                    "status_code": decision.status_code,
                    "destination": decision.destination,
                    "method": decision.method,
                    "path": decision.path,
                    "grant_id": decision.grant_id,
                    "policy_name": decision.policy_name,
                    "reason": decision.reason,
                    "authorization_kind": decision.authorization_kind,
                    **({"error_code": decision.error_code} if decision.error_code else {}),
                    **{
                        name: value
                        for name in _EGRESS_REQUEST_RECORD_FIELDS
                        if (value := getattr(decision, name)) is not None
                    },
                },
            ),
            self._execution_profile_fingerprint,
        )
        for observed in tuple(self._observers.values()):
            observed.append(event)
        emitter = self._emitter
        if emitter is None:
            return

        async def _emit() -> Event:
            return await emitter(event)

        coro = _emit()
        try:
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        except RuntimeError:
            # Loop stopped (e.g. a late request during teardown): close the
            # coroutine so it isn't left un-awaited.
            coro.close()
            return
        self._pending[future] = next(self._scheduled)
        future.add_done_callback(self._emitted)

    def _emitted(self, future: concurrent.futures.Future[Event]) -> None:
        if _emission_failed(future):
            self._lost.add(self._pending[future])
        del self._pending[future]

    async def settled(self) -> None:
        """Wait for the events scheduled so far, and say so if any was lost.

        Later requests' events are neither waited for nor reported, so a sandbox
        process that keeps sending requests can't hold this up, and a later loss is
        left for the wait that covers it. Waits that overlap each report a loss they
        both cover.
        """

        # In this order: an event that fails in between is in one or the other.
        scheduled = tuple(self._pending.items())
        lost = set(self._lost)
        if scheduled:
            # Unlike ``gather``, a cancelled ``wait`` leaves the emissions running.
            emitted, _ = await asyncio.wait(
                [asyncio.wrap_future(future) for future, _ in scheduled]
            )
            for wrapped in emitted:
                if not wrapped.cancelled():
                    wrapped.exception()  # Retrieved, so it isn't logged; read below.
            lost.update(number for future, number in scheduled if _emission_failed(future))
        self._lost -= lost
        if lost:
            raise EgressError(
                f"{len(lost)} egress request event(s) could not be emitted, so the session's "
                "events don't list every request."
            )

    async def drain(self) -> None:
        while self._pending:
            await asyncio.gather(
                *(asyncio.wrap_future(future) for future in tuple(self._pending)),
                return_exceptions=True,
            )


@dataclass
class _EgressBoundFinalizationState:
    snapshot: WorkspaceSnapshot | None = None
    authority_revoked: bool = False
    workspace_pass_succeeded: bool = False
    workspace_frozen: bool = False
    cleanup_quiescent: bool = False
    diagnostics_completed: bool = False
    inner_retired: bool = False
    terminal_workspace_error: BaseException | None = None


class _EgressTeardownBinding(WorkspaceBinding):
    """Wraps an inner binding and runs egress teardown at session end."""

    def __init__(
        self,
        *,
        inner: WorkspaceBinding,
        runner: _EgressManagedRunner,
        grants: Sequence[VirtualCredentialGrant],
        emitter: EventEmitter | None,
        audit: _EgressAuditBridge | None,
        session_id: str,
        agent_name: str,
        environment_name: str,
        execution_profile_fingerprint: str | None,
    ) -> None:
        self._inner = inner
        self._runner = runner
        self._grants = tuple(grants)
        self._finalize_redactor = SecretRedactor(
            tuple(grant.presented_value for grant in self._grants)
        )
        self._emitter = emitter
        self._audit = audit
        self._session_id = session_id
        self._agent_name = agent_name
        self._environment_name = environment_name
        self._execution_profile_fingerprint = execution_profile_fingerprint
        self._revocation_emit_lock = asyncio.Lock()
        self._unbound_release_settlement_task: asyncio.Task[None] | None = None
        self._unbound_release_managed_settlement_task: asyncio.Task[None] | None = None
        self._finalize_lock = asyncio.Lock()
        self._bound_finalization_states: dict[str, _EgressBoundFinalizationState] = {}
        self._pending_lifecycle_events: list[tuple[tuple[str, str], Event]] = []
        self._delivered_lifecycle_event_keys: set[tuple[str, str]] = set()
        # A composite owner may need this wrapper's inner binding to remain
        # reserved after our runner becomes quiescent. The parent later retires
        # that exact owner through ``abandon`` once its own runner is closed.
        self._defer_inner_release = False

    def replace_authority_resources(
        self,
        *,
        grants: Sequence[VirtualCredentialGrant],
        redactor: SecretRedactor,
        audit: _EgressAuditBridge | None,
        emitter: EventEmitter | None,
        agent_name: str,
        execution_profile_fingerprint: str | None,
    ) -> None:
        """Transfer teardown ownership to a replacement authority."""

        if not isinstance(redactor, SecretRedactor):
            raise TypeError("redactor must be a SecretRedactor.")
        replacement_grants = tuple(grants)
        replacement_ids = {grant.grant_id for grant in replacement_grants}
        for grant in self._grants:
            if grant.grant_id not in replacement_ids:
                self._queue_lifecycle_event(
                    (str(EventType.EGRESS_GRANT_REVOKED), grant.grant_id),
                    Event(
                        type=EventType.EGRESS_GRANT_REVOKED,
                        session_id=self._session_id,
                        agent_name=agent_name,
                        environment_name=self._environment_name,
                        payload=_grant_payload(grant),
                    ),
                    execution_profile_fingerprint,
                )
        self._grants = replacement_grants
        self._finalize_redactor = self._finalize_redactor.merged_with(redactor)
        self._emitter = emitter
        self._audit = audit
        self._agent_name = agent_name
        self._execution_profile_fingerprint = execution_profile_fingerprint

    async def emit_adopted_grant_events(
        self,
        *,
        grants: Sequence[VirtualCredentialGrant],
        runner_kind: str,
        agent_name: str,
        execution_profile_fingerprint: str | None,
        approved_destination_count: int,
    ) -> None:
        """Publish target grant lifecycle events at most once on a best-effort basis."""

        grant_ids = tuple(grant.grant_id for grant in grants)
        self._queue_lifecycle_event(
            (str(EventType.CREDENTIAL_MODE_SELECTED), ",".join(grant_ids)),
            Event(
                type=EventType.CREDENTIAL_MODE_SELECTED,
                session_id=self._session_id,
                agent_name=agent_name,
                environment_name=self._environment_name,
                payload={
                    "credential_mode": CredentialMode.VIRTUAL_EGRESS.value,
                    "runner_kind": runner_kind,
                    "grant_count": len(grants),
                    "approved_destination_count": approved_destination_count,
                },
            ),
            execution_profile_fingerprint,
        )
        for grant in grants:
            self._queue_lifecycle_event(
                (str(EventType.EGRESS_GRANT_MINTED), grant.grant_id),
                Event(
                    type=EventType.EGRESS_GRANT_MINTED,
                    session_id=self._session_id,
                    agent_name=agent_name,
                    environment_name=self._environment_name,
                    payload=_grant_payload(grant),
                ),
                execution_profile_fingerprint,
            )
        self._agent_name = agent_name
        self._execution_profile_fingerprint = execution_profile_fingerprint
        if self._emitter is None:
            return
        await self._drain_lifecycle_events()

    def _queue_lifecycle_event(
        self,
        key: tuple[str, str],
        event: Event,
        execution_profile_fingerprint: str | None,
    ) -> None:
        if key in self._delivered_lifecycle_event_keys or any(
            pending_key == key for pending_key, _ in self._pending_lifecycle_events
        ):
            return
        self._pending_lifecycle_events.append(
            (
                key,
                event_with_execution_profile_fingerprint_authority(
                    event,
                    execution_profile_fingerprint,
                ),
            )
        )

    async def _drain_lifecycle_events(self) -> None:
        while self._pending_lifecycle_events:
            key, event = self._pending_lifecycle_events.pop(0)
            # An emitter can persist an event and then raise, including during
            # cancellation. Record the attempt before awaiting so retries never
            # replay a possibly committed append or block subsequent diagnostics.
            self._delivered_lifecycle_event_keys.add(key)
            if self._emitter is not None:
                with contextlib.suppress(Exception):
                    await self._emitter(event)

    async def bind(
        self,
        workspace: Any,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BoundWorkspace:
        return await self._bind(
            workspace,
            runner,
            session_id=session_id,
            agent_name=agent_name,
            environment_name=environment_name,
            metadata=metadata,
        )

    def observe_writer_isolation(self, bound: BoundWorkspace) -> WorkspaceWriterIsolationEvidence:
        """Ask the adapter only when the workspace lives inside the managed sandbox.

        A pass-through inner binding owns no separate resource, so exclusivity
        is the sandbox adapter's to prove. Any other inner binding (for example
        a shared network filesystem) keeps authority over its own resource.
        """

        if type(bound) is not BoundWorkspace:
            raise TypeError("Workspace writer-isolation observation requires a BoundWorkspace.")
        workspace = bound.workspace
        if (
            type(self._inner) in {NativeBinding, NoWorkspaceBinding}
            and isinstance(workspace, RunnerBoundWorkspace)
            and workspace.is_bound_to_runner(self._runner)
        ):
            evidence = self._runner._adapter.observe_writer_isolation(self._runner._runner)
            if type(evidence) is not WorkspaceWriterIsolationEvidence:
                raise TypeError(
                    "Egress adapter writer isolation must be WorkspaceWriterIsolationEvidence."
                )
            return evidence
        return self._inner.observe_writer_isolation(bound)

    async def observe_revision(self, bound: BoundWorkspace) -> WorkspaceRevisionObservation:
        """Delegate observation while retaining this wrapper's public identity."""

        if type(bound) is not BoundWorkspace:
            raise TypeError("Workspace revision observation requires a BoundWorkspace.")
        workspace = bound.workspace or bound.source_workspace
        workspace_id = (
            "workspace-unavailable"
            if workspace is None
            else require_clean_nonblank(workspace.id, "workspace.id")
        )
        inner_identity = WorkspaceIdentity(
            workspace_id=workspace_id,
            observer=type(self._inner).__name__,
        )
        observed = copy_bounded_workspace_revision_observation(
            await self._inner.observe_revision(bound),
            expected_identity=inner_identity,
            limits=WorkspaceRevisionObservationLimits(),
        )
        return WorkspaceRevisionObservation.model_validate(
            {
                **observed.model_dump(mode="json"),
                "identity": {
                    "workspace_id": workspace_id,
                    "observer": type(self).__name__,
                },
            }
        )

    async def _bind_for_environment_lifecycle(
        self,
        workspace: Any,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        _attempt: _EnvironmentLifecycleBindAttempt | None = None,
    ) -> BoundWorkspace:
        outer_attempt = _attempt or _EnvironmentLifecycleBindAttempt()
        self._runner.begin_workspace_binding()
        admission_active = True
        inner_attempt = _EnvironmentLifecycleBindAttempt()
        try:
            bound = await self._inner._bind_for_environment_lifecycle(
                workspace,
                runner,
                session_id=session_id,
                agent_name=agent_name,
                environment_name=environment_name,
                metadata=metadata,
                _attempt=inner_attempt,
            )
            requires_mutation_quiescence = self._inner._requires_mutation_quiescence(bound)
            workspace_owner_key = bound.state_key or f"bound:{id(bound)}"
            self._runner.finish_workspace_binding(
                require_mutation_quiescence=requires_mutation_quiescence,
                workspace_owner_key=(workspace_owner_key if requires_mutation_quiescence else None),
            )
            admission_active = False
            outer_attempt.retain(
                inner_attempt.release_failed_reservations,
            )
            return bound
        except BaseException:
            outer_attempt.retain(
                inner_attempt.release_failed_reservations,
            )
            raise
        finally:
            if admission_active:
                self._runner.finish_workspace_binding(
                    require_mutation_quiescence=False,
                )

    async def _bind(
        self,
        workspace: Any,
        runner: Runner | None,
        *,
        session_id: str,
        agent_name: str | None,
        environment_name: str | None,
        metadata: dict[str, Any] | None,
    ) -> BoundWorkspace:
        # Until bind returns successfully, the EnvironmentFactoryResult remains
        # unadopted and its release callback owns factory-created resources. The
        # inner binding remains responsible only for rolling back state that it
        # created while attempting this bind.
        self._runner.begin_workspace_binding()
        admission_active = True
        try:
            bound = await self._inner.bind(
                workspace,
                runner,
                session_id=session_id,
                agent_name=agent_name,
                environment_name=environment_name,
                metadata=metadata,
            )
            requires_mutation_quiescence = self._inner._requires_mutation_quiescence(bound)
            # Publish the requirement before the bound workspace is exposed.
            # A concurrent finalizer waits for this admission to drain, so it
            # cannot detach/release the runner between inner bind success and
            # the quiescence decision.
            workspace_owner_key = bound.state_key or f"bound:{id(bound)}"
            self._runner.finish_workspace_binding(
                require_mutation_quiescence=requires_mutation_quiescence,
                workspace_owner_key=(workspace_owner_key if requires_mutation_quiescence else None),
            )
            admission_active = False
            return bound
        finally:
            if admission_active:
                self._runner.finish_workspace_binding(
                    require_mutation_quiescence=False,
                )

    async def release_unbound(self, *, outcome: str | None) -> None:
        """Release a pre-adoption environment with explicit preserve semantics."""

        cleanup_error: BaseException | None = None
        try:
            await self._close_resources(outcome=outcome)
        except Exception as initial_error:
            initial_prerequisites = _environment_factory_settlement_tasks((initial_error,))
            if initial_prerequisites:
                # The provider authenticated an exact owner for work that may
                # still be mutating resources. Retain it before retrying so a
                # second finalization cannot overlap the predecessor.
                cleanup_error = initial_error
            else:
                # Provider cleanup is designed to converge idempotently. Retry
                # one incomplete attempt inside the factory result's outer
                # timeout so an ordinary transient failure does not leak an
                # unadopted result.
                try:
                    await self._close_resources(outcome=outcome)
                except BaseException as retry_error:
                    add_exception_note_safely(
                        retry_error,
                        "Virtual-egress factory release retry followed "
                        f"{type(initial_error).__name__}.",
                    )
                    cleanup_error = retry_error
        except BaseException as exc:
            cleanup_error = exc
        await self._drain_audit()
        if cleanup_error is not None:
            if binding_finalize_fatal_signal(cleanup_error) is None:
                prerequisite_task = _combine_environment_factory_settlement_tasks(
                    _environment_factory_settlement_tasks((cleanup_error,))
                )
                settlement_task = self._defer_unbound_release_settlement(
                    outcome=outcome,
                    prerequisite_task=prerequisite_task,
                )
                # Keep the provider's original handoff intact. Replacing it on
                # a reused exception can make the managed settlement adopt its
                # own wrapper task and deadlock.
                release_error = BaseExceptionGroup(
                    "Virtual-egress unbound resource cleanup remains incomplete.",
                    [cleanup_error],
                )
                attach_environment_factory_cleanup_settlement_task(
                    release_error,
                    settlement_task,
                )
                raise release_error from cleanup_error
            raise cleanup_error
        await self._emit_revoked()

    def _defer_unbound_release_settlement(
        self,
        *,
        outcome: str | None,
        prerequisite_task: asyncio.Task[None] | None,
    ) -> asyncio.Task[None]:
        """Retain unadopted resources and evidence until cleanup converges."""

        managed_settlement = self._runner.defer_finalization_settlement(
            outcome=outcome,
            prerequisite_task=prerequisite_task,
        )
        current = self._unbound_release_settlement_task
        if current is not None:
            if (
                not current.done()
                and self._unbound_release_managed_settlement_task is managed_settlement
            ):
                return current
            if current.done():
                with contextlib.suppress(BaseException):
                    current.result()
                current = None
                self._unbound_release_settlement_task = None
                self._unbound_release_managed_settlement_task = None
        prerequisites = _combine_environment_factory_settlement_tasks(
            tuple(task for task in (current, managed_settlement) if task is not None)
        )
        if prerequisites is None:
            raise AssertionError("Unbound release settlement omitted its cleanup owner.")

        async def settle() -> None:
            await prerequisites
            await self._drain_audit()
            await self._emit_revoked()

        current = asyncio.create_task(
            settle(),
            name="cayu-virtual-egress-unbound-release-settlement",
        )
        self._unbound_release_settlement_task = current
        self._unbound_release_managed_settlement_task = managed_settlement
        return current

    async def finalize(
        self,
        bound: BoundWorkspace,
        *,
        outcome: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkspaceSnapshot | None:
        async with self._finalize_lock:
            return await self._finalize_locked(
                bound,
                outcome=outcome,
                metadata=metadata,
            )

    async def _finalize_locked(
        self,
        bound: BoundWorkspace,
        *,
        outcome: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WorkspaceSnapshot | None:
        state_key = bound.state_key or f"bound:{id(bound)}"
        finalization_state = self._bound_finalization_states.setdefault(
            state_key,
            _EgressBoundFinalizationState(),
        )
        snapshot: WorkspaceSnapshot | None = None
        inner_error: BaseException | None = None
        revoke_cancelled = False
        dispatch_cancellation: asyncio.CancelledError | None = None
        parking_requested = outcome in _EGRESS_AUTHORITY_PARKED_OUTCOMES
        requires_mutation_quiescence = self._inner._requires_mutation_quiescence(bound)
        runner_bound_target = isinstance(
            bound.workspace, RunnerBoundWorkspace
        ) and bound.workspace.is_bound_to_runner(self._runner)
        workspace_owner_active = (
            requires_mutation_quiescence and self._runner.owns_workspace_binding(state_key)
        )
        if (
            workspace_owner_active
            and not finalization_state.workspace_frozen
            and not finalization_state.inner_retired
        ):
            try:
                # Close workload admission before the first await. The exact
                # binding owner remains authorized to synchronize after calls
                # admitted before this boundary have drained.
                self._runner.fence_workspace_dispatch(state_key)
            except BaseException as exc:
                record_binding_finalize_failures(
                    exc,
                    (
                        BindingFinalizeFailure(
                            phase="managed_resource_cleanup",
                            error=exc,
                        ),
                    ),
                    supplemental_redactor=self._finalize_redactor,
                )
                raise
        # Disable guest-side authority before workspace commands run. If this
        # fails, leave both the workspace and ownership claim untouched so a
        # truthful retry can resume from the same safety boundary.
        if not finalization_state.authority_revoked:
            try:
                revoke_cancelled = await self._runner.revoke_authority()
                finalization_state.authority_revoked = True
            except BaseException as exc:
                record_binding_finalize_failures(
                    exc,
                    (
                        BindingFinalizeFailure(
                            phase="managed_resource_cleanup",
                            error=exc,
                        ),
                    ),
                    supplemental_redactor=self._finalize_redactor,
                )
                raise
        if (
            workspace_owner_active
            and not finalization_state.workspace_frozen
            and not finalization_state.inner_retired
        ):
            try:
                dispatch_cancellation = await self._runner.prepare_workspace_sync(state_key)
            except BaseException as exc:
                record_binding_finalize_failures(
                    exc,
                    (
                        BindingFinalizeFailure(
                            phase="managed_resource_cleanup",
                            error=exc,
                        ),
                    ),
                    supplemental_redactor=self._finalize_redactor,
                )
                raise
        if finalization_state.terminal_workspace_error is not None:
            inner_error = finalization_state.terminal_workspace_error
            snapshot = copy_workspace_snapshot(finalization_state.snapshot)
        elif finalization_state.workspace_frozen or finalization_state.inner_retired:
            snapshot = copy_workspace_snapshot(finalization_state.snapshot)
        else:
            try:
                # Workspace finalization precedes managed-runner teardown, but a
                # successful sync must not make a fixed target reusable while the
                # old guest can still execute. Stateful inner bindings retain
                # exact-owner retry state until this wrapper observes quiescence.
                self._inner._defer_finalize_release(bound)
                if requires_mutation_quiescence and runner_bound_target:
                    with self._runner.workspace_sync_access(state_key):
                        snapshot = await self._inner.finalize(
                            bound,
                            outcome=outcome,
                            metadata=metadata,
                        )
                else:
                    snapshot = await self._inner.finalize(
                        bound,
                        outcome=outcome,
                        metadata=metadata,
                    )
                finalization_state.snapshot = copy_workspace_snapshot(snapshot)
                finalization_state.workspace_pass_succeeded = True
                if requires_mutation_quiescence and runner_bound_target:
                    # No managed workload dispatch can enter after the gate,
                    # so a successful pass is authoritative for later cleanup
                    # and diagnostic retries even if the runner becomes closed.
                    finalization_state.workspace_frozen = True
            except BaseException as exc:
                finalization_state.workspace_pass_succeeded = False
                inner_error = exc
                if (
                    requires_mutation_quiescence
                    and runner_bound_target
                    and self._runner.workspace_target_unavailable_after_dispatch
                ):
                    # A command-level sandbox kill is positive quiescence but
                    # permanently removes the readable sync target. Preserve
                    # the authoritative sync failure while cleanup retires the
                    # now-unusable exact generation.
                    finalization_state.terminal_workspace_error = exc
                if binding_finalize_explicit_cancellation(exc) is not None:
                    # This boundary already owns the workspace-side cancellation.
                    # Normalize its task state before nested managed cleanup so the
                    # shared waiter cannot report the same request a second time.
                    consume_pending_task_cancellation()
        cleanup_error: BaseException | None = None
        if (
            inner_error is None
            or not requires_mutation_quiescence
            or finalization_state.terminal_workspace_error is not None
        ) and not finalization_state.cleanup_quiescent:
            try:
                # Workspace sync/unmount must finish before an interrupted MicroVM
                # is suspended or a terminal MicroVM is terminated.
                await self._close_resources(
                    outcome=outcome,
                    require_workspace_mutations_quiescent=(
                        requires_mutation_quiescence or parking_requested
                    ),
                    workspace_owner_key=(state_key if workspace_owner_active else None),
                )
                parked = parking_requested
                if not self._runner.is_closed and not (
                    parked and self._runner.is_parked_for_authority_adoption
                ):
                    raise RuntimeError(
                        "Managed runner remained open after successful finalization."
                    )
                if (
                    requires_mutation_quiescence
                    and not self._runner.workspace_mutations_quiescent
                    and not (parked and self._runner.is_parked_for_authority_adoption)
                ):
                    raise RuntimeError(
                        "Managed runner closed without proving workspace mutation quiescence."
                    )
                finalization_state.cleanup_quiescent = True
            except BaseException as exc:
                cleanup_error = exc
        if (
            finalization_state.terminal_workspace_error is not None
            and finalization_state.cleanup_quiescent
            and not finalization_state.inner_retired
        ):
            try:
                if self._inner.abandon(bound) is False:
                    raise RuntimeError(
                        "Inner workspace binding retained ownership after its "
                        "runner-backed target became unavailable."
                    )
                finalization_state.inner_retired = True
            except BaseException as exc:
                cleanup_error = (
                    exc
                    if cleanup_error is None
                    else BaseExceptionGroup(
                        "Virtual-egress cleanup and target retirement both failed.",
                        [cleanup_error, exc],
                    )
                )
        diagnostic_cancellation: asyncio.CancelledError | None = None
        diagnostic_fatal: BaseException | None = None
        if not finalization_state.diagnostics_completed:
            try:
                if parking_requested and self._runner.is_parked_for_authority_adoption:
                    await self._await_parking_cleanup(self._drain_audit())
                elif await _await_cleanup(self._drain_audit()):
                    diagnostic_cancellation = asyncio.CancelledError()
            except asyncio.CancelledError as cancellation:
                diagnostic_cancellation = cancellation
            except BaseExceptionGroup as diagnostic_group:
                fatal_signal = binding_finalize_fatal_signal(diagnostic_group)
                if fatal_signal is not None:
                    diagnostic_fatal = fatal_signal
                else:
                    diagnostic_cancellation = binding_finalize_explicit_cancellation(
                        diagnostic_group
                    )
            except (KeyboardInterrupt, SystemExit, GeneratorExit) as fatal_signal:
                diagnostic_fatal = fatal_signal
            if diagnostic_fatal is None:
                try:
                    if parking_requested and self._runner.is_parked_for_authority_adoption:
                        await self._await_parking_cleanup(self._emit_revoked())
                    elif (
                        await _await_cleanup(self._emit_revoked())
                        and diagnostic_cancellation is None
                    ):
                        diagnostic_cancellation = asyncio.CancelledError()
                except asyncio.CancelledError as cancellation:
                    if diagnostic_cancellation is None:
                        diagnostic_cancellation = cancellation
                except BaseExceptionGroup as diagnostic_group:
                    fatal_signal = binding_finalize_fatal_signal(diagnostic_group)
                    if fatal_signal is not None:
                        diagnostic_fatal = fatal_signal
                    elif diagnostic_cancellation is None:
                        diagnostic_cancellation = binding_finalize_explicit_cancellation(
                            diagnostic_group
                        )
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as fatal_signal:
                    diagnostic_fatal = fatal_signal
            if diagnostic_cancellation is None and diagnostic_fatal is None:
                finalization_state.diagnostics_completed = not self._pending_lifecycle_events
        if (
            inner_error is None
            and cleanup_error is None
            and not revoke_cancelled
            and dispatch_cancellation is None
            and diagnostic_cancellation is None
            and diagnostic_fatal is None
            and not self._defer_inner_release
            and not finalization_state.inner_retired
        ):
            try:
                await self._inner._clear_deferred_target_seal(bound)
                if self._inner.abandon(bound) is False:
                    raise RuntimeError(
                        "Inner workspace binding retained ownership after managed cleanup."
                    )
                finalization_state.inner_retired = True
            except BaseException as exc:
                cleanup_error = exc
        # Without an inner error the inner pass finished, now or in an earlier
        # attempt, so only teardown or diagnostics failed. Its output committed
        # only if that pass copied back for this outcome.
        workspace_output_committed = (
            _binding_copies_back(self._inner, outcome)
            if inner_error is None
            else binding_finalize_workspace_output_committed(inner_error)
        )
        failures: list[BindingFinalizeFailure] = []
        if revoke_cancelled:
            failures.append(
                BindingFinalizeFailure(
                    phase="cancellation",
                    error=asyncio.CancelledError(),
                )
            )
        if dispatch_cancellation is not None:
            failures.append(
                BindingFinalizeFailure(
                    phase="cancellation",
                    error=dispatch_cancellation,
                )
            )
        if inner_error is not None:
            failures.append(
                BindingFinalizeFailure(
                    phase="workspace_finalize",
                    error=inner_error,
                )
            )
        if cleanup_error is not None:
            failures.append(
                BindingFinalizeFailure(
                    phase="managed_resource_cleanup",
                    error=cleanup_error,
                )
            )
        if diagnostic_cancellation is not None:
            failures.append(
                BindingFinalizeFailure(
                    phase="cancellation",
                    error=diagnostic_cancellation,
                )
            )
        if diagnostic_fatal is not None:
            if not failures:
                raise diagnostic_fatal
            finalization_error = BaseExceptionGroup(
                "Virtual-egress finalization failed during diagnostics.",
                [*(failure.error for failure in failures), diagnostic_fatal],
            )
            record_binding_finalize_failures(
                finalization_error,
                tuple(failures),
                supplemental_redactor=self._finalize_redactor,
                workspace_output_committed=workspace_output_committed,
            )
            raise finalization_error from diagnostic_fatal
        if failures:
            if len(failures) == 1:
                finalization_error = failures[0].error
            else:
                finalization_error = BaseExceptionGroup(
                    "Virtual-egress finalization reported multiple failures.",
                    [failure.error for failure in failures],
                )
            record_binding_finalize_failures(
                finalization_error,
                tuple(failures),
                supplemental_redactor=self._finalize_redactor,
                workspace_output_committed=workspace_output_committed,
            )
            if len(failures) == 1:
                raise finalization_error
            raise finalization_error from failures[-1].error
        if finalization_state.inner_retired:
            self._bound_finalization_states.pop(state_key, None)
        return copy_workspace_snapshot(finalization_state.snapshot)

    def _defer_finalize_release(self, bound: BoundWorkspace) -> None:
        """Propagate a parent ownership fence through nested egress wrappers."""

        self._inner._defer_finalize_release(bound)
        self._defer_inner_release = True

    def _source_publisher(self) -> WorkspaceBinding:
        return self._inner._source_publisher()

    def _requires_mutation_quiescence(self, bound: BoundWorkspace) -> bool:
        return self._inner._requires_mutation_quiescence(bound)

    def _completion_requires_successful_finalization(self, bound: BoundWorkspace) -> bool:
        return self._inner._completion_requires_successful_finalization(bound)

    def _recovers_completion_finalization(self, bound: BoundWorkspace) -> bool:
        return (
            self._runner._adapter.supports_reconnect
            and self._inner._recovers_completion_finalization(bound)
        )

    def _completion_finalization_recovery_state(
        self,
        bound: BoundWorkspace,
    ) -> dict[str, Any] | None:
        return self._inner._completion_finalization_recovery_state(bound)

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
        self._runner.begin_workspace_binding()
        admission_active = True
        try:
            bound = await self._inner._recover_completion_finalization(
                workspace,
                runner,
                session_id=session_id,
                agent_name=agent_name,
                environment_name=environment_name,
                recovery_state=recovery_state,
            )
            requires_mutation_quiescence = self._inner._requires_mutation_quiescence(bound)
            workspace_owner_key = bound.state_key or f"bound:{id(bound)}"
            self._runner.finish_workspace_binding(
                require_mutation_quiescence=requires_mutation_quiescence,
                workspace_owner_key=(workspace_owner_key if requires_mutation_quiescence else None),
            )
            admission_active = False
            return bound
        finally:
            if admission_active:
                self._runner.finish_workspace_binding(
                    require_mutation_quiescence=False,
                )

    def abandon(self, bound: BoundWorkspace) -> bool:
        """Release inner retry ownership only after managed execution is quiescent."""

        # A revoke or managed-cleanup failure can leave the guest executable.
        # Releasing the workspace generation then would let that old guest race
        # a new owner. Keep the inner reservation fail-closed until runner
        # finalization positively reaches its terminal boundary.
        if not (self._runner.is_closed or self._runner.is_parked_for_authority_adoption):
            return False
        if (
            self._inner._requires_mutation_quiescence(bound)
            and not self._runner.workspace_mutations_quiescent
            and not self._runner.is_parked_for_authority_adoption
        ):
            return False
        state_key = bound.state_key or f"bound:{id(bound)}"
        finalization_state = self._bound_finalization_states.get(state_key)
        released = (
            True
            if finalization_state is not None and finalization_state.inner_retired
            else self._inner.abandon(bound)
        )
        if released is not False:
            self._defer_inner_release = False
            self._bound_finalization_states.pop(state_key, None)
        return released

    async def _close_resources(
        self,
        *,
        outcome: str | None = None,
        require_workspace_mutations_quiescent: bool = False,
        workspace_owner_key: str | None = None,
    ) -> None:
        async def finalize_runner() -> None:
            await self._runner.finalize_for_binding(
                outcome=outcome,
                require_workspace_mutations_quiescent=(require_workspace_mutations_quiescent),
                workspace_owner_key=workspace_owner_key,
            )

        if outcome in _EGRESS_AUTHORITY_PARKED_OUTCOMES:
            # Parking transfers the exact live allocation to the adoption
            # registry.  Keep caller cancellation owned while that transfer
            # crosses the nested runner-finalization task; re-raising it here
            # would erase the consumed-request provenance and make the outer
            # extension boundary classify it as child cancellation.
            await self._await_parking_cleanup(
                finalize_runner(),
                task_name=f"cayu-egress-binding-park-{self._session_id}",
            )
            return

        cancelled = await _await_cleanup(finalize_runner())
        if cancelled:
            raise asyncio.CancelledError()

    async def _await_parking_cleanup(
        self,
        awaitable: Awaitable[None],
        *,
        task_name: str = "cayu-egress-post-park-cleanup",
    ) -> None:
        """Settle one parking phase and retain caller cancellation as handoff data."""

        async def run() -> None:
            await awaitable

        outcome = await await_shielded_task_outcome(asyncio.create_task(run(), name=task_name))
        _raise_cleanup_task_outcome(outcome)
        if outcome.cancellation is not None:
            self._runner._retain_authority_parking_cancellation(
                outcome.cancellation,
                outcome.cancellation_requests_consumed,
            )

    async def _drain_audit(self) -> None:
        if self._audit is None:
            return
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await self._audit.drain()

    async def _emit_revoked(self) -> None:
        async with self._revocation_emit_lock:
            for grant in self._grants:
                self._queue_lifecycle_event(
                    (str(EventType.EGRESS_GRANT_REVOKED), grant.grant_id),
                    Event(
                        type=EventType.EGRESS_GRANT_REVOKED,
                        session_id=self._session_id,
                        agent_name=self._agent_name,
                        environment_name=self._environment_name,
                        payload=_grant_payload(grant),
                    ),
                    self._execution_profile_fingerprint,
                )
            await self._drain_lifecycle_events()


def _grant_payload(grant: VirtualCredentialGrant) -> dict[str, Any]:
    return {
        "grant_id": grant.grant_id,
        "destinations": sorted(grant.destinations),
        "credential_kind": grant.credential_kind,
        "policy_name": grant.policy_name,
        "env_name": grant.env_name,
    }


def _write_guest_ca_file(path: str, certificate: bytes) -> None:
    """Write the public session CA so a guest running as any UID can read it.

    Adapters bind-mount or copy this file into the guest, so its mode must not
    depend on the host process's umask. The parent is a private ``mkdtemp``
    directory, so setting the mode by path cannot be raced.
    """
    with open(path, "xb") as handle:
        handle.write(certificate)
    os.chmod(path, _GUEST_CA_FILE_MODE)


def _required_binding_field(binding: EgressBinding, field_name: str) -> str:
    value = getattr(binding, field_name)
    if not isinstance(value, str) or not value:
        raise UnsupportedEgressError(
            f"Egress adapter did not return {field_name}; refusing to start "
            "a virtual-egress runner with an incomplete adapter binding."
        )
    return value


def _validate_fixed_environment(
    environment: Mapping[str, str],
    credentials: Sequence[VirtualCredentialSpec],
) -> Mapping[str, str]:
    if not isinstance(environment, Mapping):
        raise TypeError("environment must be a mapping of variable names to values.")
    copied = copy_runner_env(dict(environment), inherit_env=False)
    credential_names = {credential.env_name for credential in credentials}
    colliding = sorted(name for name in copied if name in credential_names)
    if colliding:
        raise ValueError(
            "environment names must not repeat a virtual credential env_name: "
            + ", ".join(colliding)
        )
    # Only names are reported: a refused value may be a credential.
    virtual = sorted(
        name for name, value in copied.items() if uses_virtual_credential_namespace(value)
    )
    if virtual:
        raise ValueError(
            "environment values must not use the virtual credential namespace: "
            + ", ".join(virtual)
        )
    # A real AWS key, secret or token never enters a sandbox: the only AWS credential
    # variable a factory sets itself is the SDK's placeholder secret.
    aws_credentials = sorted(
        name
        for name, value in copied.items()
        if is_aws_credential_variable(name) and value != AWS_PLACEHOLDER_SECRET
    )
    if aws_credentials:
        raise ValueError(
            "environment must not hold AWS credentials; use an aws_sigv4 credential "
            "and AWS_SANDBOX_ENVIRONMENT's placeholder: " + ", ".join(aws_credentials)
        )
    return MappingProxyType(copied)


def _require_no_binding_environment_collision(
    binding_env: Mapping[str, str],
    environment: Mapping[str, str],
) -> None:
    colliding = sorted(name for name in environment if name in binding_env)
    if colliding:
        raise ValueError(
            "environment names must not repeat a variable the egress adapter sets: "
            + ", ".join(colliding)
        )


def _guest_environment(
    environment: Mapping[str, str],
    grants: Iterable[VirtualCredentialGrant],
) -> dict[str, str]:
    """The factory's fixed variables, then one variable per credential grant."""

    return {**environment, **{grant.env_name: grant.presented_value for grant in grants}}


def _duplicate_env_names(credentials: Sequence[VirtualCredentialSpec]) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for credential in credentials:
        if credential.env_name in seen:
            duplicates.add(credential.env_name)
        seen.add(credential.env_name)
    return tuple(sorted(duplicates))


def _ordered_destinations(
    grants: Sequence[VirtualCredentialGrant],
    approved_destinations: Sequence[ApprovedEgressDestination],
    any_public_host_policy: str | None = None,
) -> tuple[str, ...]:
    # This reserved name is only the adapter TLS/CONNECT probe. It is never
    # resolved or contacted upstream and does not represent the public-host scope.
    if any_public_host_policy is not None:
        return ("public-web-preflight.invalid",)
    return tuple(
        dict.fromkeys(
            [
                *(host for grant in grants for host in sorted(grant.destinations)),
                *(destination.destination for destination in approved_destinations),
            ]
        )
    )
