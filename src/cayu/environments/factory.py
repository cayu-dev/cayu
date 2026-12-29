from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

from cayu._exception_groups import iter_exception_tree
from cayu._exception_state import exception_state, set_exception_state
from cayu._task_wait import await_shielded_task_outcome
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_metadata,
    copy_label_map,
    require_clean_nonblank,
    require_durable_clean_nonblank,
)
from cayu.artifacts.base import ArtifactStore
from cayu.environments.admission import (
    ExecutionAdmissionCandidate,
    ExecutionEnvironmentAuthority,
    ExecutionRequirements,
)
from cayu.environments.base import Environment, copy_environment
from cayu.environments.process_ownership import is_process_local_owner_token
from cayu.runners.base import RunnerWorkloadAuthority
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity

if TYPE_CHECKING:
    from cayu.egress.authority import EgressAuthorityIdentity
    from cayu.environments.rebuild import EnvironmentRebuildRecord
    from cayu.environments.shared_allocations import SharedSessionParts
    from cayu.workspaces.local import LocalWorkspace

DEFAULT_ENVIRONMENT_FACTORY_RELEASE_TIMEOUT_SECONDS = 15.0
ENVIRONMENT_ALLOCATION_INTENT_SCHEMA_VERSION = 1
ENVIRONMENT_ALLOCATION_PROVIDER_METADATA_MAX_BYTES = 16 * 1024
ENVIRONMENT_ALLOCATION_ID_MAX_BYTES = 72
ENVIRONMENT_ALLOCATION_SCOPE_FIELD_MAX_BYTES = 128
ENVIRONMENT_ALLOCATION_OWNER_FIELD_MAX_BYTES = 2048
_ENVIRONMENT_ALLOCATION_ID_PATTERN = re.compile(r"ealloc_[0-9a-f]{32}\Z")
_ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_ATTRIBUTE = (
    "_cayu_environment_factory_cleanup_settlement_task"
)
_ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_TOKEN = object()


EnvironmentFactoryCleanupRetry = Callable[[], asyncio.Task[None]]


@dataclass(slots=True, eq=False)
class _EnvironmentFactoryCleanupOwner:
    task: asyncio.Task[None]
    retry: EnvironmentFactoryCleanupRetry | None
    token: object

    def retry_failed_task(self) -> asyncio.Task[None]:
        current = self.task
        if not current.done():
            return current
        try:
            current.result()
        except BaseException:
            pass
        else:
            return current
        if self.retry is None:
            return current
        replacement = self.retry()
        if not isinstance(replacement, asyncio.Task):
            raise TypeError("Factory cleanup retry must return an asyncio Task.")
        if replacement is current:
            raise RuntimeError("Factory cleanup retry must return a new task.")
        self.task = replacement
        _ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK.pop(current, None)
        _register_environment_factory_cleanup_owner_task(replacement, self)
        return replacement


_ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK: dict[
    asyncio.Task[None],
    _EnvironmentFactoryCleanupOwner,
] = {}


@dataclass(frozen=True, slots=True)
class _EnvironmentFactoryCleanupSettlementTaskHandoff:
    owner: _EnvironmentFactoryCleanupOwner
    token: object


def register_environment_factory_cleanup_retry(
    task: asyncio.Task[None],
    retry: EnvironmentFactoryCleanupRetry,
) -> None:
    """Authenticate a callable that retries the exact cleanup owned by ``task``."""

    if not isinstance(task, asyncio.Task):
        raise TypeError("Factory cleanup settlement requires an asyncio Task.")
    if not callable(retry):
        raise TypeError("Factory cleanup retry must be callable.")
    existing = _environment_factory_cleanup_owner_for_task(task)
    if existing is not None:
        if existing.retry is not None and existing.retry is not retry:
            raise RuntimeError("Factory cleanup task already has a different retry owner.")
        existing.retry = retry
        return
    owner = _EnvironmentFactoryCleanupOwner(
        task=task,
        retry=retry,
        token=_ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_TOKEN,
    )
    _register_environment_factory_cleanup_owner_task(task, owner)


def attach_environment_factory_cleanup_settlement_task(
    error: BaseException,
    task: asyncio.Task[None],
) -> None:
    """Carry an in-flight factory cleanup owner across a failed create boundary."""

    if not isinstance(error, BaseException):
        raise TypeError("Factory cleanup settlement requires an exception.")
    if not isinstance(task, asyncio.Task):
        raise TypeError("Factory cleanup settlement requires an asyncio Task.")
    owner = _environment_factory_cleanup_owner_for_task(task)
    if owner is None:
        owner = _EnvironmentFactoryCleanupOwner(
            task=task,
            retry=None,
            token=_ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_TOKEN,
        )
        _register_environment_factory_cleanup_owner_task(task, owner)
    handoff = _EnvironmentFactoryCleanupSettlementTaskHandoff(
        owner=owner,
        token=_ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_TOKEN,
    )
    if not set_exception_state(
        error,
        _ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_ATTRIBUTE,
        handoff,
    ):
        raise RuntimeError("Could not attach factory cleanup settlement ownership.")


def environment_factory_cleanup_settlement_task(
    error: BaseException,
) -> asyncio.Task[None] | None:
    """Return the exact deferred cleanup task carried by a factory failure."""

    handoff = exception_state(
        error,
        _ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_ATTRIBUTE,
    )
    if (
        type(handoff) is not _EnvironmentFactoryCleanupSettlementTaskHandoff
        or handoff.token is not _ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_TOKEN
        or not _is_authenticated_environment_factory_cleanup_owner(handoff.owner)
    ):
        return None
    return handoff.owner.task


def retry_environment_factory_cleanup_settlement_task(
    task: asyncio.Task[None],
) -> asyncio.Task[None]:
    """Retry one authenticated failed cleanup task, if it carries a retry owner."""

    if not isinstance(task, asyncio.Task):
        raise TypeError("Factory cleanup settlement retry requires an asyncio Task.")
    owner = _environment_factory_cleanup_owner_for_task(task)
    if owner is None or owner.task is not task:
        return task
    return owner.retry_failed_task()


def environment_factory_cleanup_retry_available(
    task: asyncio.Task[None],
) -> bool:
    """Return whether ``task`` owns an authenticated cleanup retry."""

    if not isinstance(task, asyncio.Task):
        raise TypeError("Factory cleanup settlement lookup requires an asyncio Task.")
    owner = _environment_factory_cleanup_owner_for_task(task)
    return owner is not None and owner.task is task and owner.retry is not None


def environment_factory_cleanup_settlement_tasks(
    error: BaseException,
) -> tuple[asyncio.Task[None], ...]:
    """Collect every authenticated cleanup owner in one exception tree."""

    if not isinstance(error, BaseException):
        raise TypeError("Factory cleanup settlement lookup requires an exception.")
    return tuple(
        dict.fromkeys(
            task
            for candidate in iter_exception_tree(error)
            if (task := environment_factory_cleanup_settlement_task(candidate)) is not None
        )
    )


def combine_environment_factory_cleanup_settlement_tasks(
    tasks: Sequence[asyncio.Task[None]],
    *,
    task_name: str,
    failure_message: str,
) -> asyncio.Task[None] | None:
    """Return one owner that settles every distinct authenticated cleanup task."""

    unique_tasks = tuple(dict.fromkeys(tasks))
    if not unique_tasks:
        return None
    if len(unique_tasks) == 1:
        return unique_tasks[0]

    owners = tuple(_environment_factory_cleanup_owner_for_task(task) for task in unique_tasks)

    def combined_task() -> asyncio.Task[None]:
        return asyncio.create_task(
            settle_all(
                tuple(
                    owner.task if owner is not None else task
                    for task, owner in zip(unique_tasks, owners, strict=True)
                )
            ),
            name=task_name,
        )

    async def settle_all(tasks_to_settle: Sequence[asyncio.Task[None]]) -> None:
        failures: list[BaseException] = []
        for task in tasks_to_settle:
            outcome = await await_shielded_task_outcome(task)
            if outcome.error is not None:
                failures.append(outcome.error)
            if outcome.cancellation is not None and outcome.cancellation is not outcome.error:
                failures.append(outcome.cancellation)
        if len(failures) == 1:
            raise failures[0]
        if failures:
            raise BaseExceptionGroup(failure_message, failures)

    task = combined_task()

    if any(owner is not None and owner.retry is not None for owner in owners):

        def retry_combined() -> asyncio.Task[None]:
            for owner in owners:
                if owner is not None:
                    owner.retry_failed_task()
            return combined_task()

        register_environment_factory_cleanup_retry(task, retry_combined)
    return task


def _environment_factory_cleanup_owner_for_task(
    task: asyncio.Task[None],
) -> _EnvironmentFactoryCleanupOwner | None:
    try:
        owner = _ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK.get(task)
    except BaseException:
        return None
    return owner if _is_authenticated_environment_factory_cleanup_owner(owner) else None


def _register_environment_factory_cleanup_owner_task(
    task: asyncio.Task[None],
    owner: _EnvironmentFactoryCleanupOwner,
) -> None:
    _ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK[task] = owner

    def retire_completed(completed: asyncio.Task[None]) -> None:
        if owner.task is not completed:
            _ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK.pop(completed, None)
            return
        if owner.retry is None:
            _ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK.pop(completed, None)
            return
        if not completed.cancelled() and completed.exception() is None:
            _ENVIRONMENT_FACTORY_CLEANUP_OWNERS_BY_TASK.pop(completed, None)

    task.add_done_callback(retire_completed)


def _is_authenticated_environment_factory_cleanup_owner(
    owner: object,
) -> bool:
    return (
        type(owner) is _EnvironmentFactoryCleanupOwner
        and owner.token is _ENVIRONMENT_FACTORY_CLEANUP_SETTLEMENT_TASK_TOKEN
        and isinstance(owner.task, asyncio.Task)
        and (owner.retry is None or callable(owner.retry))
    )


class EnvironmentFactoryOperation(StrEnum):
    """Whether a factory must allocate a new environment or reconnect one."""

    CREATE = "create"
    RECONNECT = "reconnect"


class EnvironmentFactoryReleaseAction(StrEnum):
    """How an unadopted factory result must release its live resources."""

    DISCARD = "discard"
    PRESERVE = "preserve"


EnvironmentFactoryRelease = Callable[[EnvironmentFactoryReleaseAction], Awaitable[None]]


class EnvironmentAllocationState(StrEnum):
    """Durable progress of one remote allocation intent."""

    UNPREPARED = "unprepared"
    PREPARED = "prepared"
    DISPATCHED = "dispatched"
    ACKNOWLEDGED = "acknowledged"
    REAPING = "reaping"
    REAPED = "reaped"


class EnvironmentAllocationUnsupportedError(RuntimeError):
    """Raised before provider mutation when crash-safe allocation is unavailable."""


@dataclass(frozen=True)
class EnvironmentAllocationScope:
    """Stable provider and adapter generation that own one allocation."""

    provider: str
    adapter_generation: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "provider",
            _bounded_allocation_text(
                self.provider,
                "provider",
                max_bytes=ENVIRONMENT_ALLOCATION_SCOPE_FIELD_MAX_BYTES,
            ),
        )
        object.__setattr__(
            self,
            "adapter_generation",
            _bounded_allocation_text(
                self.adapter_generation,
                "adapter_generation",
                max_bytes=ENVIRONMENT_ALLOCATION_SCOPE_FIELD_MAX_BYTES,
            ),
        )


@dataclass(frozen=True)
class EnvironmentAllocationIntent:
    """Portable identity prepared before one remote provider mutation."""

    allocation_id: str
    provider: str
    adapter_generation: str
    session_id: str
    environment_name: str
    requested_operation: EnvironmentFactoryOperation
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = ENVIRONMENT_ALLOCATION_INTENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.schema_version) is not int
            or self.schema_version != ENVIRONMENT_ALLOCATION_INTENT_SCHEMA_VERSION
        ):
            raise ValueError("Environment allocation intent schema version is unsupported.")
        allocation_id = _bounded_allocation_text(
            self.allocation_id,
            "allocation_id",
            max_bytes=ENVIRONMENT_ALLOCATION_ID_MAX_BYTES,
        )
        if _ENVIRONMENT_ALLOCATION_ID_PATTERN.fullmatch(allocation_id) is None:
            raise ValueError("allocation_id must be a canonical Cayu allocation identifier.")
        if not isinstance(self.requested_operation, EnvironmentFactoryOperation):
            raise TypeError("requested_operation must be an EnvironmentFactoryOperation.")
        if self.requested_operation is not EnvironmentFactoryOperation.CREATE:
            raise ValueError("Remote allocation intents may only authorize create operations.")
        metadata = copy_durable_metadata(self.provider_metadata, "provider_metadata")
        if (
            len(
                canonical_durable_json_bytes(
                    metadata,
                    "provider_metadata",
                )
            )
            > ENVIRONMENT_ALLOCATION_PROVIDER_METADATA_MAX_BYTES
        ):
            raise ValueError(
                "Environment allocation provider metadata exceeds the durable byte limit."
            )
        object.__setattr__(self, "allocation_id", allocation_id)
        object.__setattr__(
            self,
            "provider",
            _bounded_allocation_text(
                self.provider,
                "provider",
                max_bytes=ENVIRONMENT_ALLOCATION_SCOPE_FIELD_MAX_BYTES,
            ),
        )
        object.__setattr__(
            self,
            "adapter_generation",
            _bounded_allocation_text(
                self.adapter_generation,
                "adapter_generation",
                max_bytes=ENVIRONMENT_ALLOCATION_SCOPE_FIELD_MAX_BYTES,
            ),
        )
        object.__setattr__(
            self,
            "session_id",
            _bounded_allocation_text(
                self.session_id,
                "session_id",
                max_bytes=ENVIRONMENT_ALLOCATION_OWNER_FIELD_MAX_BYTES,
            ),
        )
        object.__setattr__(
            self,
            "environment_name",
            _bounded_allocation_text(
                self.environment_name,
                "environment_name",
                max_bytes=ENVIRONMENT_ALLOCATION_OWNER_FIELD_MAX_BYTES,
            ),
        )
        object.__setattr__(self, "provider_metadata", metadata)

    @property
    def scope(self) -> EnvironmentAllocationScope:
        return EnvironmentAllocationScope(
            provider=self.provider,
            adapter_generation=self.adapter_generation,
        )

    def with_provider_metadata(
        self,
        provider_metadata: Mapping[str, Any],
    ) -> EnvironmentAllocationIntent:
        if not isinstance(provider_metadata, Mapping):
            raise TypeError("provider_metadata must be a mapping.")
        return EnvironmentAllocationIntent(
            allocation_id=self.allocation_id,
            provider=self.provider,
            adapter_generation=self.adapter_generation,
            session_id=self.session_id,
            environment_name=self.environment_name,
            requested_operation=self.requested_operation,
            provider_metadata=dict(provider_metadata),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "allocation_id": self.allocation_id,
            "provider": self.provider,
            "adapter_generation": self.adapter_generation,
            "session_id": self.session_id,
            "environment_name": self.environment_name,
            "requested_operation": self.requested_operation.value,
            "provider_metadata": copy_durable_json_object(
                self.provider_metadata,
                "provider_metadata",
            ),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> EnvironmentAllocationIntent:
        if not isinstance(payload, Mapping):
            raise TypeError("Environment allocation intent payload must be a mapping.")
        copied = copy_durable_json_object(dict(payload), "allocation_intent")
        expected = {
            "schema_version",
            "allocation_id",
            "provider",
            "adapter_generation",
            "session_id",
            "environment_name",
            "requested_operation",
            "provider_metadata",
        }
        if set(copied) != expected:
            raise ValueError("Environment allocation intent has an invalid schema.")
        try:
            operation = EnvironmentFactoryOperation(copied["requested_operation"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Environment allocation intent requested_operation is invalid."
            ) from exc
        return cls(
            schema_version=copied["schema_version"],
            allocation_id=copied["allocation_id"],
            provider=copied["provider"],
            adapter_generation=copied["adapter_generation"],
            session_id=copied["session_id"],
            environment_name=copied["environment_name"],
            requested_operation=operation,
            provider_metadata=copied["provider_metadata"],
        )


class EnvironmentAllocationContext(ABC):
    """Runtime-owned durable coordinator passed to recoverable factories."""

    @property
    @abstractmethod
    def intent(self) -> EnvironmentAllocationIntent:
        """Return the current detached allocation intent."""

    @property
    @abstractmethod
    def state(self) -> EnvironmentAllocationState:
        """Return the last reconciled durable state."""

    @property
    def dispatch_precluded(self) -> bool:
        """Whether cleanup atomically fenced a prepared, never-dispatched intent."""
        return False

    @property
    @abstractmethod
    def acknowledged_reconnect_metadata(self) -> dict[str, Any] | None:
        """Return detached provider acknowledgement, when known."""

    def name_resource(
        self, *, resource_id: str | None = None, resource_name: str | None = None
    ) -> None:
        """Say what the provider calls the resource, for the allocation's lasting record.

        Give a name the adapter chose before ``prepare``, and an id before ``acknowledge``.
        ``resource_id`` must be one the provider never gives to another resource; leave it
        out when the provider reuses them. What isn't a clean string is not recorded. A context that wraps another must pass this on,
        or the record names no resource.
        """
        del resource_id, resource_name

    @abstractmethod
    async def prepare(
        self,
        provider_metadata: Mapping[str, Any],
    ) -> EnvironmentAllocationIntent:
        """Persist the final intent before provider dispatch."""

    @abstractmethod
    async def mark_dispatched(self) -> None:
        """Fence recovery before the irreversible provider call."""

    @abstractmethod
    async def acknowledge(self, reconnect_metadata: Mapping[str, Any]) -> None:
        """Persist the exact provider result before returning it."""

    @abstractmethod
    async def mark_reaping(self) -> bool:
        """Fence cleanup against publication; false means publication already won."""

    @abstractmethod
    async def mark_reaped(self) -> None:
        """Record positively completed cleanup after the durable cleanup fence."""


@dataclass(frozen=True)
class EnvironmentFactoryRequest:
    """Durable session context used to create or attach an environment."""

    session_id: str
    agent_name: str
    environment_name: str
    parent_session_id: str | None = None
    causal_budget_id: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    reconnect_metadata: dict[str, Any] = field(default_factory=dict)
    operation: EnvironmentFactoryOperation = EnvironmentFactoryOperation.CREATE
    execution_requirements: ExecutionRequirements = field(
        default_factory=ExecutionRequirements.trusted
    )
    execution_profile_fingerprint: str | None = None
    interaction_id: str | None = None
    #: Non-secret reconnect metadata of an allocation the runtime retired after
    #: positive disposal proof, when this CREATE replaces it. Factories should
    #: provision a compatible execution identity (for example the same exact
    #: image version) and must not reconnect to it. Empty otherwise.
    replacement_predecessor: dict[str, Any] = field(default_factory=dict)
    #: Owner token of the current process when the session store does not
    #: outlive it (for example the in-memory store), for creation and reconnect
    #: alike; ``None`` for durable stores, and when this process cannot
    #: establish its boot, PID namespace and start time. A factory may record it
    #: on any resource it creates so a later process can remove the resource
    #: once :func:`cayu.environments.process_local_owner_exited` reports the
    #: owner gone. See ``cayu.environments.process_ownership``.
    process_local_owner: str | None = None
    #: The session that events about this allocation belong on, when that isn't
    #: ``session_id``. Only the runtime sets it: a shared allocation's request
    #: names the allocation (``<owner>.shared-<hex>``), which isn't a session,
    #: so this names the scope's owner session instead. ``None`` means
    #: ``session_id``; read it through ``event_session``.
    event_session_id: str | None = None
    #: Monotonic epoch of the caller's claim on the allocation this request
    #: names, when the runtime tracks one: whoever takes the allocation over
    #: later gets a larger epoch. A factory whose provider can fence attaches
    #: by epoch should pass it, so an owner that lost the allocation can't
    #: displace its successor with a late attach. ``None`` when the runtime
    #: tracks no epoch for the allocation (ordinary per-session requests today).
    ownership_epoch: int | None = None

    @property
    def event_session(self) -> str:
        """The session a factory records events about this allocation on."""

        return self.event_session_id or self.session_id

    def __post_init__(self) -> None:
        if not isinstance(self.operation, EnvironmentFactoryOperation):
            raise TypeError("operation must be an EnvironmentFactoryOperation.")
        if not isinstance(self.execution_requirements, ExecutionRequirements):
            raise TypeError("execution_requirements must be ExecutionRequirements.")
        object.__setattr__(
            self, "session_id", require_clean_nonblank(self.session_id, "session_id")
        )
        object.__setattr__(
            self, "agent_name", require_clean_nonblank(self.agent_name, "agent_name")
        )
        object.__setattr__(
            self,
            "environment_name",
            require_clean_nonblank(self.environment_name, "environment_name"),
        )
        if self.interaction_id is not None:
            object.__setattr__(
                self,
                "interaction_id",
                require_clean_nonblank(self.interaction_id, "interaction_id"),
            )
        if self.execution_profile_fingerprint is not None and (
            type(self.execution_profile_fingerprint) is not str
            or len(self.execution_profile_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.execution_profile_fingerprint
            )
        ):
            raise ValueError("execution_profile_fingerprint must be a lowercase SHA-256 digest.")
        if self.parent_session_id is not None:
            object.__setattr__(
                self,
                "parent_session_id",
                require_clean_nonblank(self.parent_session_id, "parent_session_id"),
            )
        if self.causal_budget_id is not None:
            object.__setattr__(
                self,
                "causal_budget_id",
                require_clean_nonblank(self.causal_budget_id, "causal_budget_id"),
            )
        object.__setattr__(self, "labels", copy_label_map(self.labels, "labels"))
        object.__setattr__(
            self,
            "metadata",
            copy_durable_metadata(self.metadata),
        )
        object.__setattr__(
            self,
            "reconnect_metadata",
            copy_durable_metadata(self.reconnect_metadata, "reconnect_metadata"),
        )
        object.__setattr__(
            self,
            "replacement_predecessor",
            copy_durable_metadata(self.replacement_predecessor, "replacement_predecessor"),
        )
        if self.event_session_id is not None:
            object.__setattr__(
                self,
                "event_session_id",
                require_clean_nonblank(self.event_session_id, "event_session_id"),
            )
        if self.process_local_owner is not None and not is_process_local_owner_token(
            self.process_local_owner
        ):
            raise ValueError("process_local_owner must be a process-local owner token.")
        if self.ownership_epoch is not None and (
            type(self.ownership_epoch) is not int or self.ownership_epoch < 0
        ):
            raise ValueError("ownership_epoch must be a nonnegative integer or None.")
        if self.replacement_predecessor and (
            self.operation is not EnvironmentFactoryOperation.CREATE or self.reconnect_metadata
        ):
            raise ValueError("Only a CREATE without reconnect metadata may replace an allocation.")
        object.__setattr__(
            self,
            "execution_requirements",
            ExecutionRequirements.model_validate(
                self.execution_requirements.model_dump(mode="python", warnings=False)
            ),
        )


@dataclass(frozen=True)
class EnvironmentFactoryResult:
    """Concrete environment and pre-adoption release contract for a session.

    ``release`` owns factory-created resources until workspace binding succeeds.
    After successful binding, the binding owns the adopted environment lifecycle.

    ``allocation_fingerprint`` is the content-free identity of the backend
    allocation this result attaches to, as a lowercase SHA-256 digest. Cayu
    checkpoints it beside ``reconnect_metadata`` and, after the allocation is
    disposed, uses it to prove that the disposal released exactly the allocation
    a binding used. A factory that wraps another factory passes the inner
    result's value through unchanged, whatever shape it gives its own
    ``reconnect_metadata``. When this field is unset, Cayu still reads a
    top-level ``reconnect_metadata["allocation_fingerprint"]``; when both are
    present they must be equal.
    """

    environment: Environment
    metadata: dict[str, Any] = field(default_factory=dict)
    reconnect_metadata: dict[str, Any] = field(default_factory=dict)
    release: EnvironmentFactoryRelease | None = None
    release_timeout_s: float = DEFAULT_ENVIRONMENT_FACTORY_RELEASE_TIMEOUT_SECONDS
    allocation_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.environment, Environment):
            raise TypeError("EnvironmentFactoryResult.environment must be an Environment.")
        if self.allocation_fingerprint is not None and (
            type(self.allocation_fingerprint) is not str
            or len(self.allocation_fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in self.allocation_fingerprint)
        ):
            raise ValueError(
                "EnvironmentFactoryResult.allocation_fingerprint must be a lowercase SHA-256 digest."
            )
        if self.release is not None and not callable(self.release):
            raise TypeError("EnvironmentFactoryResult.release must be callable or None.")
        if type(self.release_timeout_s) not in {int, float}:
            raise TypeError("EnvironmentFactoryResult.release_timeout_s must be numeric.")
        if not isfinite(self.release_timeout_s) or self.release_timeout_s <= 0:
            raise ValueError(
                "EnvironmentFactoryResult.release_timeout_s must be finite and greater than zero."
            )
        object.__setattr__(self, "release_timeout_s", float(self.release_timeout_s))
        object.__setattr__(self, "environment", copy_environment(self.environment))
        object.__setattr__(
            self,
            "metadata",
            copy_durable_metadata(self.metadata, "metadata"),
        )
        object.__setattr__(
            self,
            "reconnect_metadata",
            copy_durable_metadata(self.reconnect_metadata, "reconnect_metadata"),
        )
        published = self.reconnect_metadata.get("allocation_fingerprint")
        if (
            self.allocation_fingerprint is not None
            and published is not None
            and published != self.allocation_fingerprint
        ):
            raise ValueError(
                "EnvironmentFactoryResult.allocation_fingerprint conflicts with "
                "reconnect_metadata['allocation_fingerprint']."
            )


class EnvironmentFactory(ABC):
    """Creates or attaches a concrete environment for a session."""

    #: The durable workspace every session copies in from and binds for its whole
    #: run, so two sessions of this factory can't run at once; ``None`` when
    #: sessions don't share one.
    source_workspace: LocalWorkspace | None = None

    def with_source_workspace(self, source_workspace: LocalWorkspace) -> EnvironmentFactory | None:
        """Return a factory configured like this one whose sessions copy in from ``source_workspace``.

        The new factory has this factory's ``execution_profile_identity``, so a
        session behaves as it would here, on another checkout. The eval runner
        uses it to give each trial of a case with a workspace fixture its own
        copy of the fixture's repository. ``None``, the default, means the
        factory can't take another source.
        """

        del source_workspace
        return None

    @property
    def secret_resolution_scope(self) -> Literal["static", "dynamic"]:
        """Declare the immutable secret capability of every CREATE/RECONNECT result.

        Static factories must never expose a vault or credential proxy. Runtime
        snapshots this declaration at registration, fingerprints it for recovery,
        and rejects violating results before binding or tool dispatch. Undeclared
        factories remain dynamic, even when one result has no secret resolvers.
        """

        return "dynamic"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return a stable application declaration, or ``None`` when non-portable."""

        return None

    @property
    def egress_authority_identity(self) -> EgressAuthorityIdentity | None:
        """Return the immutable egress authority proposed for future invocations."""

        return None

    @property
    def egress_authority_follows_allocation(self) -> bool:
        """Whether a result's egress authority belongs to its allocation, not its session.

        Sessions that share one allocation (an ``allocation_scope`` other than
        ``session``) never reach ``create()`` after the first, so a factory with
        an egress authority shares only when this is True. Return True only
        when every grant a result carries comes from this factory's fixed
        configuration, one broker serves the whole allocation, and nothing in
        the authority depends on the request other than its ``session_id``
        (which names the allocation) and ``event_session``, where audit events
        go. Every session of a scope then holds exactly the authority its own
        ``create()`` would have given it. The default False keeps refusing.
        """

        return False

    @property
    def attaches_session_parts(self) -> bool:
        """Whether ``attach_session_parts`` gives each session of a shared allocation its parts.

        When True, a session attaching to a shared allocation gets the shared
        runner and workspace plus the artifact store, knowledge store, knowledge
        scope and MCP servers that ``attach_session_parts`` returns for its own
        request, and the shared result's own parts reach no session. When
        False (the default), sharing is refused unless the shared result's
        parts are this factory's fixed configuration.
        """

        return False

    async def attach_session_parts(
        self,
        request: EnvironmentFactoryRequest,
        shared: EnvironmentFactoryResult,
    ) -> SharedSessionParts:
        """Return the parts ``request``'s session gets on a shared allocation.

        Called once for every session that attaches to a shared allocation,
        the one that created it included, with that session's own request
        (its ``session_id``, lineage, labels and execution requirements).
        ``shared`` is the result the allocation was created with; read it,
        don't change it. Return what this factory's ``create()`` would have
        given that session: only ``cayu.environments.SharedSessionParts``
        that live outside the runner. Never put request-dependent authority
        into the shared runner or workspace, since every session of the scope
        uses them. It must not allocate anything that needs releasing.
        Wrappers must forward this hook and ``attaches_session_parts``. The
        default refuses.
        """

        del request, shared
        raise EnvironmentAllocationUnsupportedError(
            "This environment factory gives no per-session parts to a shared allocation."
        )

    @property
    def rebuild_record(self) -> EnvironmentRebuildRecord | None:
        """Opt in to being recreated in another process of the same application.

        Return a ``cayu.environments.rebuild.EnvironmentRebuildRecord`` that
        describes this factory's configuration, such as a clone source and
        revision. Cayu reads it at registration (refusing a payload with a
        known secret) and records it in each session's durable
        ``environment.factory.completed`` event, so a process that registers a
        rebuilder for its kind can recreate this factory to fork or resume the
        session. The default ``None`` keeps the factory process-local. Wrappers
        should forward the inner factory's record.
        """

        return None

    def execution_admission_candidate(
        self,
        request: EnvironmentFactoryRequest,
    ) -> ExecutionAdmissionCandidate | None:
        """Return explicit pre-create evidence without allocating resources.

        The default deliberately makes no capability claim. Implementations
        must keep this hook side-effect free because Cayu calls it before
        ``create``.
        """

        del request
        return None

    def construction_admission_candidate(self) -> ExecutionAdmissionCandidate | None:
        """Return side-effect-free configured capability evidence at app setup."""

        return None

    def execution_environment_authority(self) -> ExecutionEnvironmentAuthority | None:
        """Return the exact security boundary every materialized runner preserves."""

        return None

    def workload_authority(self, name: str) -> RunnerWorkloadAuthority | None:
        """Return configured authority for a workload every result must preserve."""

        del name
        return None

    @property
    def configured_artifact_store(self) -> ArtifactStore | None:
        """Return the stable artifact store exposed by every factory result."""

        return None

    def allocation_scope(
        self,
        request: EnvironmentFactoryRequest,
    ) -> EnvironmentAllocationScope | None:
        """Declare one crash-recoverable remote allocation boundary.

        Returning ``None`` means the factory does not allocate a process-external
        resource through this seam. Implementations that return a scope must also
        override :meth:`create_recoverable`; Cayu will never fall back to
        ``create`` after accepting a recoverable scope.
        """

        del request
        return None

    async def create_recoverable(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> EnvironmentFactoryResult:
        """Create or recover exactly one intent-owned remote allocation."""

        del request, allocation
        raise EnvironmentAllocationUnsupportedError(
            "Environment factory declared remote allocation without implementing "
            "crash-safe creation and recovery."
        )

    async def reap_allocation(
        self,
        request: EnvironmentFactoryRequest,
        allocation: EnvironmentAllocationContext,
    ) -> None:
        """Reap abandoned setup without allocating, binding, or running guest work.

        Validate the exact intent and adapter scope before taking the durable
        cleanup fence. Record REAPED only after disposal and dependent reference
        release are positively complete. Ambiguity must retain retryable ownership.
        Wrappers forwarding a recoverable factory must forward this hook too.
        """
        del request, allocation
        raise EnvironmentAllocationUnsupportedError(
            "Environment factory cannot reap an unpublished allocation."
        )

    async def recover_finalization_disposal(
        self,
        request: EnvironmentFactoryRequest,
        state: dict[str, Any],
    ) -> None:
        """Idempotently dispose an allocation whose publication durably finished.

        This cleanup-only hook must validate the exact reconnect identity and
        disposal state, tolerate an already absent allocation, and never create
        a replacement or access/publish guest output. Factory wrappers must
        forward this hook when forwarding a factory that supports disposal.
        """
        del request, state
        raise EnvironmentAllocationUnsupportedError(
            "Environment factory cannot recover completed-publication disposal."
        )

    async def is_allocation_disposed(self, request: EnvironmentFactoryRequest) -> bool:
        """Positively attest terminal disposal of the exact reconnect allocation.

        Called for a new invocation after a completed or failed session, after
        profile admission. When the environment's workspace checkpoint policy
        opts into ``allocation_replacement="restore"``, it is also called before
        reconnecting an interrupted or recovering session; a proof there
        authorizes a replacement allocation plus checkpoint restore. Return True only with durable provider ownership evidence;
        absence or uncertainty is not proof. Do not dispose, reconnect, or create
        resources here. The default preserves exact-allocation reconnect.
        Wrappers must forward this hook to preserve this capability.
        """
        del request
        return False

    def is_reconnect_error_retryable(
        self,
        request: EnvironmentFactoryRequest,
        error: BaseException,
    ) -> bool | None:
        """Classify whether a failed RECONNECT on a kept allocation should be retried.

        Return ``True`` for a transient provider, transport or lock failure so
        the runtime refuses the attempt and keeps the allocation record for a
        retry. Return ``False`` for a lasting failure (such as an allocation
        whose binding disposed of it without disposal proof) so a kept
        allocation can be replaced. Return ``None`` (the default) to let the
        runtime classify the error from its built-in transient error rules.
        Wrappers must forward this hook.
        """
        del request, error
        return None

    async def discard_unreachable_allocation(
        self,
        request: EnvironmentFactoryRequest,
        metadata: Mapping[str, Any],
    ) -> bool:
        """Dispose of an allocation this factory created that nothing can reconnect to.

        ``metadata`` is the ``EnvironmentFactoryResult.metadata`` of the result
        that created it, and ``request`` names the allocation's ``session_id``
        and environment as that creation did. Cayu calls it during
        ``recover_incomplete_sessions`` for a shared allocation a workflow run
        left behind when the factory published no reconnect metadata (so no
        RECONNECT request can reach it), for example after a resumed run had to
        start a new one. Validate the metadata, tolerate an allocation that is
        already gone, never copy work back, and return True once it is gone.
        The default returns False: the allocation is left to lapse or leak.
        Wrappers must forward this hook.
        """

        del request, metadata
        return False

    @property
    def deferred_materialization(self) -> bool:
        """Whether results defer runner creation to first use.

        A deferred factory returns an environment built from a
        ``cayu.environments.deferred.DeferredMaterialization``: session start
        binds nothing, and the first runner use creates and binds the runner.
        Manifests and ``cayu inspect`` report this declaration.
        """

        return False

    async def release_deferred_materialization(self, request: EnvironmentFactoryRequest) -> bool:
        """Remove a resource a crashed run materialized for this exact allocation.

        Called by ``recover_incomplete_session`` with RECONNECT authority for a
        recovered session that has no pending completion finalization, so the
        resource holds no output the runtime still has to publish. The session
        keeps its allocation and materializes again on its next use. Return
        whether a resource was removed. Absence is not an error. The default
        manages nothing.
        """

        del request
        return False

    async def release_idle_resources(self) -> None:
        """Trim factory-held idle resources, such as warm spares.

        Called by ``CayuApp.drain_environment_cleanups``, which applications may
        also call while idle. A later session may create such resources again.
        It must never touch a resource a session owns. The default holds nothing.
        """

        return None

    async def close_idle_resources(self) -> None:
        """Release factory-held idle resources for good, at application shutdown.

        Called by ``CayuApp.close_idle_environment_resources`` (the server calls it
        after its shutdown drain). Afterwards the factory creates no new idle
        resources, and sessions that still materialize must work without them
        (for example by starting cold). The default trims like
        ``release_idle_resources``.
        """

        await self.release_idle_resources()

    @abstractmethod
    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        """Return a concrete environment for the requested session."""


def copy_environment_factory_request(
    request: EnvironmentFactoryRequest,
) -> EnvironmentFactoryRequest:
    if not isinstance(request, EnvironmentFactoryRequest):
        raise TypeError("Environment factory request copies require an EnvironmentFactoryRequest.")
    return EnvironmentFactoryRequest(
        session_id=request.session_id,
        agent_name=request.agent_name,
        environment_name=request.environment_name,
        execution_profile_fingerprint=request.execution_profile_fingerprint,
        operation=request.operation,
        parent_session_id=request.parent_session_id,
        causal_budget_id=request.causal_budget_id,
        labels=request.labels,
        metadata=request.metadata,
        reconnect_metadata=request.reconnect_metadata,
        execution_requirements=request.execution_requirements,
        interaction_id=request.interaction_id,
        replacement_predecessor=request.replacement_predecessor,
        process_local_owner=request.process_local_owner,
        event_session_id=request.event_session_id,
        ownership_epoch=request.ownership_epoch,
    )


def copy_environment_factory_result(result: EnvironmentFactoryResult) -> EnvironmentFactoryResult:
    if not isinstance(result, EnvironmentFactoryResult):
        raise TypeError("Environment factory result copies require an EnvironmentFactoryResult.")
    return EnvironmentFactoryResult(
        environment=result.environment,
        metadata=result.metadata,
        reconnect_metadata=result.reconnect_metadata,
        release=result.release,
        release_timeout_s=result.release_timeout_s,
        allocation_fingerprint=result.allocation_fingerprint,
    )


def _bounded_allocation_text(
    value: str,
    field_name: str,
    *,
    max_bytes: int,
) -> str:
    copied = require_durable_clean_nonblank(value, field_name)
    if len(copied.encode("utf-8")) > max_bytes:
        raise ValueError(f"{field_name} exceeds the durable byte limit.")
    return copied
