"""Deterministic task-failure authority for recovered continuations."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Any, Literal

from cayu._clock import normalize_utc_datetime
from cayu._exception_groups import (
    exception_cause,
    exception_context,
    exception_group_children,
)
from cayu._exception_state import exception_state, set_exception_state
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    require_durable_clean_nonblank,
)
from cayu.approvals.tools import ToolApprovalRequest
from cayu.events import Event, EventType, copy_event
from cayu.sessions._checkpoint_mutations import SessionRuntimePublicationConflict
from cayu.sessions._terminal_evidence import (
    SESSION_RUN_OPERATION_ID_PAYLOAD_KEY,
    queued_dispatch_terminal_event_id,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tasks._terminalization import _terminalize_claimed_task
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import (
    TaskTerminalizationReceipt,
    TaskTerminalizationRequest,
    TaskTerminalKind,
    prepare_task_terminalization,
)

_RUNTIME_TASK_FAILURE_MARKER_KEY = "runtime_task_failure"
_RUNTIME_TASK_FAILURE_SCHEMA = "cayu.runtime-task-failure.v2"
# The selected session terminal event id is optional so v2 markers written by
# v0.19.1, which have no such key, still parse.
_SESSION_TERMINAL_EVENT_ID_KEY = "session_terminal_event_id"
_RUNTIME_TASK_FAILURE_MARKER_KEYS = frozenset(
    {
        "schema",
        "failure_id",
        "session_instance_id",
        "run_epoch",
        "interaction_id",
        "execution_profile_fingerprint",
        "observed_at",
        "session_failure_payload",
        "turn_completed_payload",
    }
)
_RUNTIME_TASK_FAILURE_TERMINALIZATION_PENDING_STATE = (
    "_cayu_runtime_task_failure_terminalization_pending"
)


class RuntimeTaskFailureTerminalizationPending(RuntimeError):
    """Private handoff proving that an exact failure decision owns task settlement."""

    def __init__(
        self,
        *,
        decision_id: str,
        runtime_task_failure_id: str,
        task_id: str,
        session_id: str,
        session_instance_id: str,
        run_epoch: int,
    ) -> None:
        super().__init__("Exact runtime task-failure terminalization remains pending.")
        self.decision_id = require_durable_clean_nonblank(decision_id, "decision_id")
        self.runtime_task_failure_id = require_durable_clean_nonblank(
            runtime_task_failure_id,
            "runtime_task_failure_id",
        )
        self.task_id = require_durable_clean_nonblank(task_id, "task_id")
        self.session_id = require_durable_clean_nonblank(session_id, "session_id")
        self.session_instance_id = require_durable_clean_nonblank(
            session_instance_id,
            "session_instance_id",
        )
        if type(run_epoch) is not int or run_epoch < 0:
            raise ValueError("run_epoch must be a non-negative integer.")
        self.run_epoch = run_epoch


def retain_runtime_task_failure_terminalization_pending(
    error: BaseException,
    pending: RuntimeTaskFailureTerminalizationPending,
) -> bool:
    """Attach one runtime-owned worker handoff without changing the primary error."""

    if type(pending) is not RuntimeTaskFailureTerminalizationPending:
        raise TypeError("pending must be RuntimeTaskFailureTerminalizationPending.")
    return set_exception_state(
        error,
        _RUNTIME_TASK_FAILURE_TERMINALIZATION_PENDING_STATE,
        pending,
    )


def runtime_task_failure_terminalization_pending_from_error(
    error: BaseException,
) -> RuntimeTaskFailureTerminalizationPending | None:
    """Recover the private pending handoff from a propagated runtime failure."""

    found: RuntimeTaskFailureTerminalizationPending | None = None
    pending: list[BaseException] = [error]
    visited: set[int] = set()
    while pending:
        candidate = pending.pop()
        if id(candidate) in visited:
            continue
        visited.add(id(candidate))
        value = (
            candidate
            if type(candidate) is RuntimeTaskFailureTerminalizationPending
            else exception_state(
                candidate,
                _RUNTIME_TASK_FAILURE_TERMINALIZATION_PENDING_STATE,
            )
        )
        if value is not None:
            if type(value) is not RuntimeTaskFailureTerminalizationPending:
                raise RuntimeError("Runtime task-failure pending handoff is malformed.")
            if found is not None and value is not found:
                raise RuntimeError("Runtime task-failure pending handoff is conflicting.")
            found = value
        if isinstance(candidate, BaseExceptionGroup):
            children = exception_group_children(candidate)
            if children is not None:
                pending.extend(reversed(children))
        cause = exception_cause(candidate)
        if cause is not None:
            pending.append(cause)
        context = exception_context(candidate)
        if context is not None:
            pending.append(context)
    return found


@dataclass(frozen=True)
class RuntimeTaskFailureIdentity:
    """Durable identity of one runtime-caught attached-task failure."""

    task_id: str
    session_id: str
    session_instance_id: str
    run_epoch: int
    interaction_id: str
    execution_profile_fingerprint: str
    observed_at: datetime

    def __post_init__(self) -> None:
        for field_name in (
            "task_id",
            "session_id",
            "session_instance_id",
            "interaction_id",
            "execution_profile_fingerprint",
        ):
            require_durable_clean_nonblank(getattr(self, field_name), field_name)
        if len(self.execution_profile_fingerprint) != 64 or any(
            character not in "0123456789abcdef" for character in self.execution_profile_fingerprint
        ):
            raise ValueError("execution_profile_fingerprint must be a lowercase SHA-256 digest.")
        if type(self.run_epoch) is not int or self.run_epoch < 0:
            raise ValueError("run_epoch must be a non-negative integer.")
        object.__setattr__(
            self,
            "observed_at",
            normalize_utc_datetime(self.observed_at, "observed_at"),
        )

    @property
    def failure_id(self) -> str:
        material = canonical_durable_json_bytes(
            {
                "schema": _RUNTIME_TASK_FAILURE_SCHEMA,
                "task_id": self.task_id,
                "session_id": self.session_id,
                "session_instance_id": self.session_instance_id,
                "run_epoch": self.run_epoch,
                "interaction_id": self.interaction_id,
                "execution_profile_fingerprint": self.execution_profile_fingerprint,
            },
            "runtime_task_failure_identity",
        )
        return f"runtime-task-failure:v2:{sha256(material).hexdigest()}"


def runtime_task_failure_payload(
    *,
    identity: RuntimeTaskFailureIdentity,
    diagnostic_payload: dict[str, Any],
    session_failure_payload: dict[str, Any],
    session_terminal_event_id: str,
    turn_completed_payload: dict[str, Any],
) -> dict[str, Any]:
    """Bind a portable diagnostic to replayable runtime failure authority."""

    if type(identity) is not RuntimeTaskFailureIdentity:
        raise TypeError("identity must be a RuntimeTaskFailureIdentity.")
    payload = dict(diagnostic_payload)
    if payload.get("session_id") != identity.session_id:
        raise ValueError("Runtime task failure diagnostic has a conflicting session_id.")
    runtime_task_failure_session_event_id(
        identity, session_failure_payload, selected_event_id=session_terminal_event_id
    )
    payload[_RUNTIME_TASK_FAILURE_MARKER_KEY] = {
        "schema": _RUNTIME_TASK_FAILURE_SCHEMA,
        "failure_id": identity.failure_id,
        "session_instance_id": identity.session_instance_id,
        "run_epoch": identity.run_epoch,
        "interaction_id": identity.interaction_id,
        "execution_profile_fingerprint": identity.execution_profile_fingerprint,
        "observed_at": identity.observed_at.isoformat(),
        _SESSION_TERMINAL_EVENT_ID_KEY: session_terminal_event_id,
        "session_failure_payload": copy_durable_json_object(
            session_failure_payload,
            "session_failure_payload",
        ),
        "turn_completed_payload": copy_durable_json_object(
            turn_completed_payload,
            "turn_completed_payload",
        ),
    }
    # Apply the task error's durable-value boundary before this reaches a store.
    return copy_durable_json_object(payload, "task.error")


def runtime_task_failure_identity_from_task(
    task: Task,
    *,
    session_id: str,
    session_instance_id: str,
) -> RuntimeTaskFailureIdentity | None:
    """Parse and authenticate the runtime-owned identity retained by a failed task."""

    if (
        type(task) is not Task
        or task.status is not TaskStatus.FAILED
        or task.session_id != session_id
        or task.session_instance_id != session_instance_id
        or type(task.error) is not dict
        or task.error.get("session_id") != session_id
    ):
        return None
    marker = task.error.get(_RUNTIME_TASK_FAILURE_MARKER_KEY)
    if type(marker) is not dict or set(marker) not in (
        _RUNTIME_TASK_FAILURE_MARKER_KEYS,
        _RUNTIME_TASK_FAILURE_MARKER_KEYS | {_SESSION_TERMINAL_EVENT_ID_KEY},
    ):
        return None
    if (
        marker.get("schema") != _RUNTIME_TASK_FAILURE_SCHEMA
        or marker.get("session_instance_id") != session_instance_id
        or type(marker.get("run_epoch")) is not int
        or type(marker.get("interaction_id")) is not str
        or type(marker.get("execution_profile_fingerprint")) is not str
        or type(marker.get("observed_at")) is not str
        or type(marker.get(_SESSION_TERMINAL_EVENT_ID_KEY, "")) is not str
        or type(marker.get("session_failure_payload")) is not dict
        or type(marker.get("turn_completed_payload")) is not dict
    ):
        return None
    try:
        identity = RuntimeTaskFailureIdentity(
            task_id=task.id,
            session_id=session_id,
            session_instance_id=session_instance_id,
            run_epoch=marker["run_epoch"],
            interaction_id=marker["interaction_id"],
            execution_profile_fingerprint=marker["execution_profile_fingerprint"],
            observed_at=datetime.fromisoformat(marker["observed_at"]),
        )
    except (TypeError, ValueError):
        return None
    if marker.get("failure_id") != identity.failure_id:
        return None
    try:
        runtime_task_failure_session_event_id(
            identity,
            marker["session_failure_payload"],
            selected_event_id=_marker_session_terminal_event_id(marker, identity),
        )
    except (TypeError, ValueError):
        return None
    return identity


def _marker_session_terminal_event_id(
    marker: dict[str, Any], identity: RuntimeTaskFailureIdentity
) -> str:
    # v0.19.1 wrote v2 markers without the selected event id. It always
    # published a linked failure under the ordinary event id, never a queued one.
    selected = marker.get(_SESSION_TERMINAL_EVENT_ID_KEY)
    if selected is None:
        return runtime_task_failure_event_id(identity, "session_failed")
    return selected


def runtime_task_failure_terminal_event_id(task: Task, identity: RuntimeTaskFailureIdentity) -> str:
    """Return the session terminal event id a parsed runtime failure marker selected."""

    assert type(task.error) is dict
    return _marker_session_terminal_event_id(task.error[_RUNTIME_TASK_FAILURE_MARKER_KEY], identity)


def runtime_task_failure_session_payload(task: Task) -> dict[str, Any] | None:
    """Return the exact terminal session payload retained with a runtime failure."""

    if type(task.error) is not dict:
        return None
    marker = task.error.get(_RUNTIME_TASK_FAILURE_MARKER_KEY)
    if type(marker) is not dict or type(marker.get("session_failure_payload")) is not dict:
        return None
    try:
        return copy_durable_json_object(
            marker["session_failure_payload"],
            "runtime_task_failure.session_failure_payload",
        )
    except (TypeError, ValueError):
        return None


def runtime_task_failure_turn_payload(task: Task) -> dict[str, Any] | None:
    """Return the exact invocation summary retained with a runtime failure."""

    if type(task.error) is not dict:
        return None
    marker = task.error.get(_RUNTIME_TASK_FAILURE_MARKER_KEY)
    if type(marker) is not dict or type(marker.get("turn_completed_payload")) is not dict:
        return None
    try:
        return copy_durable_json_object(
            marker["turn_completed_payload"],
            "runtime_task_failure.turn_completed_payload",
        )
    except (TypeError, ValueError):
        return None


def runtime_task_failure_event_id(
    identity: RuntimeTaskFailureIdentity,
    outcome: Literal[
        "task_failed",
        "interaction_failed",
        "turn_completed",
        "session_failed",
    ],
) -> str:
    """Return one stable event identity for generic task-failure convergence."""

    if type(identity) is not RuntimeTaskFailureIdentity:
        raise TypeError("identity must be a RuntimeTaskFailureIdentity.")
    return f"{identity.failure_id}:{outcome}"


def runtime_task_failure_session_event_id(
    identity: RuntimeTaskFailureIdentity,
    session_payload: dict[str, Any],
    *,
    selected_event_id: str,
) -> str:
    """Restore the session identity from the exact task-owned failure payload."""

    ordinary_id = runtime_task_failure_event_id(identity, "session_failed")
    if selected_event_id == ordinary_id:
        return ordinary_id
    operation_id = session_payload.get(SESSION_RUN_OPERATION_ID_PAYLOAD_KEY)
    if type(operation_id) is not str:
        raise ValueError("Queued failure requires its selected operation identity.")
    if selected_event_id != queued_dispatch_terminal_event_id(operation_id):
        raise ValueError("Task failure session event conflicts with its selected operation.")
    return selected_event_id


def runtime_task_failure_receipt_matches(
    *,
    receipt: TaskTerminalizationReceipt | None,
    task: Task | None,
    task_worker_id: str,
    task_handoff_id: str | None,
    task_lease_expires_at: datetime | None = None,
    session_id: str,
    session_instance_id: str,
) -> bool:
    """Validate exact claimed-worker authority for a generic failure replay."""

    if task is None or task.error is None:
        return False
    identity = runtime_task_failure_identity_from_task(
        task,
        session_id=session_id,
        session_instance_id=session_instance_id,
    )
    if identity is None:
        return False
    request, request_sha256 = prepare_task_terminalization(
        TaskTerminalizationRequest(
            task_id=task.id,
            worker_id=task_worker_id,
            lease_expires_at=task_lease_expires_at,
            handoff_id=task_handoff_id,
            kind=TaskTerminalKind.FAILED,
            error=task.error,
            idempotency_key=runtime_task_terminalization_idempotency_key(
                task_id=task.id,
                session_id=session_id,
                kind=TaskTerminalKind.FAILED,
            ),
        )
    )
    return bool(
        receipt is not None
        and receipt.task_id == task.id
        and receipt.worker_id == task_worker_id
        and receipt.kind is TaskTerminalKind.FAILED
        and receipt.idempotency_key == request.idempotency_key
        and receipt.request_sha256 == request_sha256
        and receipt.task == task
    )


def runtime_task_failure_terminalization_request(
    *,
    task_id: str,
    task_worker_id: str,
    task_lease_expires_at: datetime | None = None,
    task_handoff_id: str | None,
    session_id: str,
    error: dict[str, Any],
) -> TaskTerminalizationRequest:
    """Build the exact claimed-worker mutation used by live failure and replay."""

    return TaskTerminalizationRequest(
        task_id=task_id,
        worker_id=task_worker_id,
        lease_expires_at=task_lease_expires_at,
        handoff_id=task_handoff_id,
        kind=TaskTerminalKind.FAILED,
        error=error,
        idempotency_key=runtime_task_terminalization_idempotency_key(
            task_id=task_id,
            session_id=session_id,
            kind=TaskTerminalKind.FAILED,
        ),
    )


def runtime_task_failure_terminalization_request_sha256(
    *,
    task_id: str,
    task_worker_id: str,
    task_handoff_id: str | None,
    session_id: str,
    error: dict[str, Any],
) -> str:
    """Return the content identity of one claimed runtime failure mutation."""

    _, request_sha256 = prepare_task_terminalization(
        runtime_task_failure_terminalization_request(
            task_id=task_id,
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
            session_id=session_id,
            error=error,
        )
    )
    return request_sha256


def runtime_task_failure_decision_receipt_matches(
    *,
    receipt: TaskTerminalizationReceipt | None,
    task: Task | None,
    expected_request_sha256: str,
    session_id: str,
    session_instance_id: str,
) -> bool:
    """Authenticate historical claimed-worker authority from immutable evidence."""

    if (
        receipt is None
        or task is None
        or task.error is None
        or receipt.task_id != task.id
        or receipt.idempotency_key
        != runtime_task_terminalization_idempotency_key(
            task_id=task.id,
            session_id=session_id,
            kind=TaskTerminalKind.FAILED,
        )
        or receipt.kind is not TaskTerminalKind.FAILED
        or receipt.request_sha256 != expected_request_sha256
        or receipt.task != task
        or task.status is not TaskStatus.FAILED
        or task.session_id != session_id
        or task.session_instance_id != session_instance_id
    ):
        return False
    return (
        runtime_task_failure_identity_from_task(
            task,
            session_id=session_id,
            session_instance_id=session_instance_id,
        )
        is not None
    )


async def load_direct_runtime_task_failure_replay(
    task_store: TaskStore,
    *,
    task_id: str,
    session_id: str,
    session_instance_id: str,
) -> tuple[Task, RuntimeTaskFailureIdentity] | None:
    """Load exact workerless generic failure evidence from a receipt-capable store."""

    task = await task_store.load_task(task_id)
    if task is None or task.error is None:
        return None
    identity = runtime_task_failure_identity_from_task(
        task,
        session_id=session_id,
        session_instance_id=session_instance_id,
    )
    if identity is None:
        return None
    replayed = await load_direct_task_failure_replay(
        task_store,
        task_id=task_id,
        session_id=session_id,
        session_instance_id=session_instance_id,
        expected_error=task.error,
        claimed_terminalization_idempotency_key=runtime_task_terminalization_idempotency_key(
            task_id=task_id,
            session_id=session_id,
            kind=TaskTerminalKind.FAILED,
        ),
    )
    if replayed is None:
        return None
    return replayed, identity


def runtime_task_terminalization_idempotency_key(
    *,
    task_id: str,
    session_id: str,
    kind: TaskTerminalKind,
) -> str:
    """Return the runtime-owned terminalization key shared by live and replay paths."""

    task_id = require_durable_clean_nonblank(task_id, "task_id")
    session_id = require_durable_clean_nonblank(session_id, "session_id")
    material = canonical_durable_json_bytes(
        {
            "schema": "cayu.runtime-task-terminalization.v1",
            "task_id": task_id,
            "session_id": session_id,
            "kind": kind.value,
        },
        "runtime_task_terminalization",
    )
    return f"runtime-task-terminal:v1:{sha256(material).hexdigest()}"


async def load_direct_task_failure_replay(
    task_store: TaskStore,
    *,
    task_id: str,
    session_id: str,
    session_instance_id: str,
    expected_error: dict[str, Any],
    claimed_terminalization_idempotency_key: str,
) -> Task | None:
    """Load exact ownerless failure evidence without adopting a claimed failure.

    Built-in receipt-capable stores commit a claimed task mutation and its receipt
    atomically. Reading the terminal task before the receipt therefore makes an
    absent receipt authoritative: a matching immutable task was terminalized by
    the workerless direct path, not by a worker whose credential was omitted on
    replay. Stores without that atomic receipt contract cannot prove the origin
    after terminalization and fail closed.
    """

    if not task_store.supports_idempotent_terminalization:
        return None
    task = await task_store.load_task(task_id)
    if (
        task is None
        or task.status is not TaskStatus.FAILED
        or task.session_id != session_id
        or task.session_instance_id != session_instance_id
        or task.worker_id is not None
        or task.lease_expires_at is not None
        or task.interrupted_handoff_id is not None
        or task.error != expected_error
    ):
        return None
    receipt = await task_store.load_task_terminalization_receipt(
        task_id,
        claimed_terminalization_idempotency_key,
    )
    if receipt is not None:
        return None
    return task


def provider_operation_task_failure_payload(*, session_id: str) -> dict[str, str]:
    """Return the stable task failure intent for an explicit provider disposition."""

    session_id = require_durable_clean_nonblank(session_id, "session_id")
    return {
        "message": "Provider operation was explicitly failed after recovery.",
        "type": "provider_operation_unavailable",
        "session_id": session_id,
    }


@dataclass(frozen=True)
class ApprovalTaskFailureIdentity:
    """Immutable approval identity retained by task-failure receipts.

    A stored failure takes it from the approval's close. A retry presents the one its
    request names, which finds a failure only when the two are equal.
    """

    approval_id: str
    tool_round_id: str
    tool_call_id: str
    resolution_request_digest: str

    def __post_init__(self) -> None:
        for field_name in (
            "approval_id",
            "tool_round_id",
            "tool_call_id",
            "resolution_request_digest",
        ):
            require_durable_clean_nonblank(getattr(self, field_name), field_name)


def closed_approval_failure_identity(
    close_intent: Mapping[str, Any],
) -> ApprovalTaskFailureIdentity:
    """Name a closed approval's failure from the intent that its close stored.

    A request can name another call of the round, and its digest can differ from the
    one that claimed the approval. The close is stored once, for whoever fails it later.
    """

    return ApprovalTaskFailureIdentity(
        approval_id=close_intent["approval_id"],
        tool_round_id=close_intent["tool_round_id"],
        tool_call_id=close_intent["tool_call_id"],
        resolution_request_digest=close_intent["resolution_request_digest"],
    )


def closed_approval_task_id(close_intent: Mapping[str, Any]) -> str | None:
    """The task of the closed turn, or ``None`` when it had no task.

    That task can have attached after the session's creation, so a close that does not
    say is refused: the session's first task could be another turn's.
    """

    task_id = close_intent.get("task_id")
    if "task_id" not in close_intent or (task_id is not None and type(task_id) is not str):
        raise RuntimeError(
            "The tool approval closed without recording the task of its turn, so its failure "
            "cannot be finished."
        )
    return task_id


def approval_task_failure_payload(
    *,
    session_id: str,
    identity: ApprovalTaskFailureIdentity,
) -> dict[str, str]:
    """Return the stable task failure intent for a closed approval continuation."""

    session_id = require_durable_clean_nonblank(session_id, "session_id")
    return {
        "message": "Tool approval continuation failed after durable closure.",
        "type": "tool_approval_continuation_failed",
        "session_id": session_id,
        "approval_id": identity.approval_id,
        "tool_round_id": identity.tool_round_id,
        "tool_call_id": identity.tool_call_id,
        "resolution_request_digest": identity.resolution_request_digest,
    }


def approval_task_terminalization_idempotency_key(
    *,
    task_id: str,
    session_id: str,
    identity: ApprovalTaskFailureIdentity,
) -> str:
    """Return one content-addressed key for the exact approval failure."""

    task_id = require_durable_clean_nonblank(task_id, "task_id")
    session_id = require_durable_clean_nonblank(session_id, "session_id")
    material = canonical_durable_json_bytes(
        {
            "schema": "cayu.approval-continuation-task-failure.v1",
            "task_id": task_id,
            "session_id": session_id,
            "approval_id": identity.approval_id,
            "tool_round_id": identity.tool_round_id,
            "tool_call_id": identity.tool_call_id,
            "resolution_request_digest": identity.resolution_request_digest,
        },
        "approval_continuation_task_failure",
    )
    return f"approval-task-failure:v1:{sha256(material).hexdigest()}"


def approval_task_terminalization_request(
    *,
    task_id: str,
    task_worker_id: str,
    task_handoff_id: str | None,
    session_id: str,
    identity: ApprovalTaskFailureIdentity,
) -> TaskTerminalizationRequest:
    """Build the exact receipt-backed failure used by first-run and replay."""

    return TaskTerminalizationRequest(
        task_id=task_id,
        worker_id=task_worker_id,
        handoff_id=task_handoff_id,
        kind=TaskTerminalKind.FAILED,
        error=approval_task_failure_payload(session_id=session_id, identity=identity),
        idempotency_key=approval_task_terminalization_idempotency_key(
            task_id=task_id,
            session_id=session_id,
            identity=identity,
        ),
    )


def approval_task_recovery_terminalization_request(
    *,
    task_id: str,
    task_worker_id: str,
    claim_generation: int,
    session_id: str,
    identity: ApprovalTaskFailureIdentity,
) -> TaskTerminalizationRequest:
    """The same failure, written by recovery for the expired claim ``claim_generation``.

    The generation fences the write, so no handoff is presented.
    """

    return approval_task_terminalization_request(
        task_id=task_id,
        task_worker_id=task_worker_id,
        task_handoff_id=None,
        session_id=session_id,
        identity=identity,
    ).model_copy(update={"claim_generation": claim_generation})


def approval_task_failure_receipt_matches(
    *,
    receipt: TaskTerminalizationReceipt | None,
    task: Task | None,
    task_id: str,
    task_worker_id: str,
    task_handoff_id: str | None,
    session_id: str,
    session_instance_id: str,
    identity: ApprovalTaskFailureIdentity,
) -> bool:
    """Validate exact immutable authority for an approval-failure replay."""

    request, request_sha256 = prepare_task_terminalization(
        approval_task_terminalization_request(
            task_id=task_id,
            task_worker_id=task_worker_id,
            task_handoff_id=task_handoff_id,
            session_id=session_id,
            identity=identity,
        )
    )
    if (
        receipt is not None
        and receipt.request_sha256 != request_sha256
        and receipt.task.claim_generation is not None
    ):
        # Recovery failed the task for the expired claim the receipt's task records.
        _, request_sha256 = prepare_task_terminalization(
            approval_task_recovery_terminalization_request(
                task_id=task_id,
                task_worker_id=task_worker_id,
                claim_generation=receipt.task.claim_generation,
                session_id=session_id,
                identity=identity,
            )
        )
    return bool(
        receipt is not None
        and task is not None
        and receipt.task_id == task_id
        and receipt.worker_id == task_worker_id
        and receipt.kind is TaskTerminalKind.FAILED
        and receipt.idempotency_key == request.idempotency_key
        and receipt.request_sha256 == request_sha256
        and receipt.task == task
        and task.status is TaskStatus.FAILED
        and task.session_id == session_id
        and task.session_instance_id == session_instance_id
        and task.error == request.error
    )


def approval_failure_event_id(
    identity: ApprovalTaskFailureIdentity,
    outcome: Literal["task_failed", "session_failed"],
) -> str:
    """Return one stable event identity for the approval failure outcome."""

    material = canonical_durable_json_bytes(
        {
            "schema": "cayu.approval-continuation-failure-event.v1",
            "approval_id": identity.approval_id,
            "tool_round_id": identity.tool_round_id,
            "tool_call_id": identity.tool_call_id,
            "resolution_request_digest": identity.resolution_request_digest,
        },
        "approval_continuation_failure_event",
    )
    return f"approval-failure:v1:{sha256(material).hexdigest()}:{outcome}"


async def _direct_approval_task_failure(
    task_store: TaskStore, *, task_id: str, session: Session, identity: ApprovalTaskFailureIdentity
) -> Task | None:
    return await load_direct_task_failure_replay(
        task_store,
        task_id=task_id,
        session_id=session.id,
        session_instance_id=session.instance_id,
        expected_error=approval_task_failure_payload(session_id=session.id, identity=identity),
        claimed_terminalization_idempotency_key=approval_task_terminalization_idempotency_key(
            task_id=task_id, session_id=session.id, identity=identity
        ),
    )


def closed_approval_task_failure(
    task_store: TaskStore | None,
    *,
    request: ToolApprovalRequest,
    identity: ApprovalTaskFailureIdentity,
    task_id: str | None,
    session: Session,
) -> Callable[[], Awaitable[Task]] | None:
    """Fail the approval's task as the resolving owner, or replay that failure."""

    if task_id is None:
        return None

    async def fail_task() -> Task:
        if task_store is None:
            raise RuntimeError("Attached approval failure requires a task store.")
        if request.task_worker_id is not None:
            return await _terminalize_claimed_task(
                task_store,
                approval_task_terminalization_request(
                    task_id=task_id,
                    task_worker_id=request.task_worker_id,
                    task_handoff_id=request.task_handoff_id,
                    session_id=session.id,
                    identity=identity,
                ),
            )
        task = await _direct_approval_task_failure(
            task_store, task_id=task_id, session=session, identity=identity
        )
        if task is not None:
            return task
        failure = approval_task_failure_payload(session_id=session.id, identity=identity)
        return await task_store.fail_task(task_id, failure, worker_id=None)

    return fail_task


async def closed_approval_failure_is_unfinished(
    session_store: SessionStore,
    *,
    session: Session,
    identity: ApprovalTaskFailureIdentity,
    closure_event: Event,
) -> bool:
    """Whether a closed approval's failure moved the session without its event so far.

    That failure moves the session to ``failed`` before it fails the task, so its owner
    may still be publishing it: ``live_failure_owner`` tells. Every other failure after
    the close first starts a model step or ends the interaction.
    """

    if session.status is not SessionStatus.FAILED:
        return False
    if (
        await load_durable_approval_failure_event(session_store, session=session, identity=identity)
        is not None
    ):
        return False
    latest = await session_store.query_events(
        EventQuery(
            session_id=session.id,
            event_types=(
                EventType.SESSION_CHECKPOINTED,
                EventType.MODEL_STARTED,
                EventType.SESSION_FAILED,
                *INTERACTION_LIFECYCLE_EVENT_TYPES,
            ),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    return bool(latest) and latest[0].event.id == closure_event.id


async def load_durable_approval_failure_event(
    session_store: SessionStore,
    *,
    session: Session,
    identity: ApprovalTaskFailureIdentity,
) -> Event | None:
    """Return the session event a closed approval's failure already published."""

    records = await session_store.query_events(
        EventQuery(
            session_id=session.id,
            event_id=approval_failure_event_id(identity, "session_failed"),
            limit=2,
        )
    )
    if not records:
        return None
    if len(records) != 1:
        raise SessionRuntimePublicationConflict(
            "Approval failure has duplicate terminal session evidence."
        )
    event = records[0].event
    expected_payload = approval_task_failure_payload(
        session_id=session.id,
        identity=identity,
    )
    if (
        event.type is not EventType.SESSION_FAILED
        or event.session_id != session.id
        or event.interaction_id is not None
        or event.payload.get("error") != expected_payload["message"]
        or event.payload.get("error_type") != expected_payload["type"]
        or any(
            event.payload.get(field_name) != expected_payload[field_name]
            for field_name in (
                "approval_id",
                "tool_round_id",
                "tool_call_id",
                "resolution_request_digest",
            )
        )
    ):
        raise SessionRuntimePublicationConflict(
            "Approval failure terminal evidence conflicts with its resolution identity."
        )
    return copy_event(event)
