"""Shared rules for replacing a stored session's execution deadline between runs.

Every built-in store applies them inside its own write owner, so the replaced
deadline and the fence check commit together.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from cayu._clock import normalize_utc_datetime
from cayu._validation import copy_durable_json_object, copy_session_metadata
from cayu.deadlines import (
    EXECUTION_DEADLINE_METADATA_KEY,
    EXECUTION_DEADLINE_METADATA_KEYS,
    EXECUTION_DEADLINE_ORIGIN_METADATA_KEY,
    EXECUTION_DEADLINE_RENEWAL_METADATA_KEY,
    TASK_EVENT_BINDING_METADATA_KEY,
    TASK_EVENT_DEADLINE_METADATA_KEY,
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    ExecutionDeadlineRenewal,
    current_task_event_deadline,
    current_task_event_id,
    deadline_from_metadata,
    deadline_metadata,
    effective_deadline,
    resumed_execution_deadline,
    task_event_deadline_from_metadata,
)
from cayu.sessions._invocation_scope import _current_session_run_epoch
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.sessions.records import SessionStatus, SessionStatusConflict

if TYPE_CHECKING:
    from cayu.sessions.records import Session

# A session in one of these states has a run in progress (or about to start),
# and that run already holds the deadline it was admitted with.
RUN_IN_PROGRESS_STATUSES = frozenset(
    {SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING}
)


def require_execution_deadline_replacement(
    session_id: str,
    *,
    status: SessionStatus,
    session_instance_id: str | None,
    run_epoch: int,
    expected_session_instance_id: str | None,
    expected_run_epoch: int,
) -> None:
    """Refuse a replacement unless the session is the one read and the caller may change it.

    That is between runs, or from inside the run that was just admitted with
    this deadline change (the caller holds that run's epoch fence), so a
    settle stores its deadline only after its decision was admitted.
    """

    if session_instance_id != expected_session_instance_id or run_epoch != expected_run_epoch:
        raise SessionRunFenced(
            f"Session {session_id} changed before its execution deadline could be replaced."
        )
    if status is SessionStatus.RUNNING and _current_session_run_epoch(session_id) == run_epoch:
        return
    if status in RUN_IN_PROGRESS_STATUSES:
        raise SessionStatusConflict(
            f"Session {session_id} is {status.value}; its execution deadline can be replaced "
            "only between runs or by the run that was admitted with it."
        )


def require_replacement_deadline(
    deadline: object, renewal: object = None
) -> tuple[ExecutionDeadline, ExecutionDeadlineRenewal | None]:
    if type(deadline) is not ExecutionDeadline:
        raise TypeError("deadline must be an ExecutionDeadline.")
    if renewal is not None and type(renewal) is not ExecutionDeadlineRenewal:
        raise TypeError("renewal must be an ExecutionDeadlineRenewal.")
    return deadline, renewal


def continuation_event_metadata(
    metadata: dict[str, Any],
    status: SessionStatus | None,
    *,
    explicit: bool,
    allow_rebind: bool = False,
) -> dict[str, Any]:
    """A settled turn can accept a new event; pending human waits keep their bound."""
    binding = metadata.get(TASK_EVENT_BINDING_METADATA_KEY)
    event_id = current_task_event_id()
    if (
        status is not SessionStatus.COMPLETED
        and not (allow_rebind and status in {SessionStatus.FAILED, SessionStatus.INTERRUPTED})
    ) or not isinstance(binding, dict):
        return metadata
    if not (
        (event_id is not None and event_id != binding["event_id"])
        or (event_id is None and explicit)
    ):
        return metadata
    return metadata_without_task_event(metadata)


def metadata_without_task_event(metadata: dict[str, Any]) -> dict[str, Any]:
    """Session metadata with the session's own bound, as a turn for another event starts from."""
    binding = metadata.get(TASK_EVENT_BINDING_METADATA_KEY)
    if not isinstance(binding, dict):
        return metadata
    restored = {k: v for k, v in metadata.items() if k not in EXECUTION_DEADLINE_METADATA_KEYS}
    restored[EXECUTION_DEADLINE_METADATA_KEY] = binding["base_deadline"]
    if binding.get("base_origin") is not None:
        restored[EXECUTION_DEADLINE_ORIGIN_METADATA_KEY] = binding["base_origin"]
    return restored


def metadata_with_execution_deadline(
    metadata: dict[str, Any],
    deadline: ExecutionDeadline,
    renewal: ExecutionDeadlineRenewal | None = None,
    *,
    status: SessionStatus | None = None,
    replace_worker_default: bool = False,
) -> dict[str, Any]:
    """Session metadata with ``deadline``, its origin and renewal in place of the stored ones."""

    metadata = continuation_event_metadata(
        metadata,
        status,
        explicit=deadline.origin == "explicit",
        allow_rebind=deadline._event_rebinding_allowed,
    )
    binding = metadata.get(TASK_EVENT_BINDING_METADATA_KEY)
    # Direct store edits can have no origin. Event caps arrive as enclosing limits.
    replaces_base = (
        replace_worker_default or deadline.origin in (None, "explicit") or renewal is not None
    )
    base = deadline if replaces_base else deadline_from_metadata(metadata)
    replaced = {
        key: value for key, value in metadata.items() if key not in EXECUTION_DEADLINE_METADATA_KEYS
    }
    event = effective_deadline(
        task_event_deadline_from_metadata(metadata),
        current_task_event_deadline(),
    )
    deadline = effective_deadline(deadline, event)
    replaced.update(deadline_metadata(deadline))
    if event.expires_at is not None:
        replaced[TASK_EVENT_DEADLINE_METADATA_KEY] = event.model_dump(mode="json")
        if binding is not None and not replaces_base:
            replaced[TASK_EVENT_BINDING_METADATA_KEY] = binding
        else:
            replaced[TASK_EVENT_BINDING_METADATA_KEY] = {
                "event_id": binding["event_id"] if binding is not None else current_task_event_id(),
                "base_deadline": base.model_dump(mode="json"),
                "base_origin": base.origin,
            }
    if renewal is not None and deadline.expires_at is not None:
        replaced[EXECUTION_DEADLINE_RENEWAL_METADATA_KEY] = renewal.model_dump(mode="json")
    return copy_session_metadata(replaced)


def execution_deadline_metadata_snapshot(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Exact subset of ``EXECUTION_DEADLINE_METADATA_KEYS`` present in ``metadata``."""

    return copy_durable_json_object(
        {key: metadata[key] for key in EXECUTION_DEADLINE_METADATA_KEYS if key in metadata},
        "execution deadline metadata",
    )


class ExecutionDeadlineAdmission(BaseModel):
    """Exact pre- and post-admission deadline metadata bound to one invocation."""

    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, revalidate_instances="always"
    )

    session_instance_id: str
    expected_run_epoch: StrictInt = Field(ge=0)
    expected_status: SessionStatus
    expected_metadata: dict[str, Any]
    target_metadata: dict[str, Any]

    @field_validator("session_instance_id")
    @classmethod
    def validate_session_instance_id(cls, value: str) -> str:
        return SessionInvocationBinding.validate_session_instance_id(value)

    @field_validator("expected_metadata", "target_metadata", mode="before")
    @classmethod
    def copy_deadline_metadata(cls, value: object, info: Any) -> dict[str, Any]:
        if type(value) is not dict:
            raise TypeError(f"{info.field_name} must be a mapping.")
        copied = copy_durable_json_object(value, info.field_name)
        if any(key not in EXECUTION_DEADLINE_METADATA_KEYS for key in copied):
            raise ValueError(
                f"{info.field_name} may contain only execution deadline metadata keys."
            )
        return copied

    @model_validator(mode="after")
    def validate_source_status(self) -> ExecutionDeadlineAdmission:
        if self.expected_status in RUN_IN_PROGRESS_STATUSES:
            raise ValueError("Execution deadline admission cannot target an in-progress session.")
        return self


def copy_optional_execution_deadline_admission(
    admission: object,
) -> ExecutionDeadlineAdmission | None:
    if admission is None:
        return None
    if type(admission) is ExecutionDeadlineAdmission:
        return ExecutionDeadlineAdmission.model_validate(admission.model_dump(mode="python"))
    if type(admission) is dict:
        return ExecutionDeadlineAdmission.model_validate(admission)
    raise TypeError("deadline_admission must be an ExecutionDeadlineAdmission.")


def require_execution_deadline_admission_transition(
    admission: ExecutionDeadlineAdmission | None,
    *,
    to_status: SessionStatus,
    has_interaction_admission: bool,
    has_store_time_transform: bool,
    has_result_transform: bool,
) -> None:
    """Restrict deadline admission plans to typed invocation admission into RUNNING."""
    if admission is None:
        return
    from cayu.sessions import _checkpoint_preservation as checkpoint_preservation

    if not checkpoint_preservation._INVOCATION_LIFECYCLE_AUTHORITY_MUTATION_ALLOWED.get():
        raise SessionRunFenced(
            "Execution deadline admission must use the typed lifecycle command boundary."
        )
    if (
        to_status is not SessionStatus.RUNNING
        or not has_interaction_admission
        or not has_store_time_transform
        or not has_result_transform
    ):
        raise ValueError(
            "Execution deadline admission requires typed invocation admission into running."
        )


def require_execution_deadline_admission(
    session: Session, admission: ExecutionDeadlineAdmission, *, now: datetime | None = None
) -> None:
    """Verify the locked session still matches the planned deadline source and expiry."""
    if (
        session.instance_id != admission.session_instance_id
        or session.run_epoch != admission.expected_run_epoch
        or session.status is not admission.expected_status
        or execution_deadline_metadata_snapshot(session.metadata) != admission.expected_metadata
    ):
        raise SessionRunFenced(
            f"Session {session.id} changed before its execution deadline could be replaced."
        )
    if now is not None:
        effective = resumed_execution_deadline(deadline_from_metadata(admission.target_metadata))
        if effective.expires_at is not None and effective.expires_at <= normalize_utc_datetime(
            now, "now"
        ):
            failure = ExecutionDeadlineExceeded(effective, "resume")
            failure.diagnostics["remaining_seconds"] = 0.0
            raise failure
        effective.require_admission("resume")


def session_metadata_after_execution_deadline_admission(
    session: Session,
    admission: ExecutionDeadlineAdmission | None,
    *,
    transition_metadata: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Apply frozen deadline fields onto admitted metadata without touching other keys."""
    if admission is None:
        return transition_metadata
    require_execution_deadline_admission(session, admission)
    if admission.target_metadata == admission.expected_metadata:
        return transition_metadata
    base = dict(session.metadata if transition_metadata is None else transition_metadata)
    for key in EXECUTION_DEADLINE_METADATA_KEYS:
        base.pop(key, None)
    base.update(admission.target_metadata)
    return copy_session_metadata(base)
