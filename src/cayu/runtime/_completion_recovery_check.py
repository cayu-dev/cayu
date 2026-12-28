"""What a completion recovery checks in the store before each of its steps."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from cayu._validation import canonical_durable_json_bytes
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.sessions import _completion_finalization as completion_finalization
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session


class CopyBackAlreadyFinished(SessionRunFenced):
    """The worker thought lost finished its copy-back while recovery was on its way."""


def require_completion_recovery(
    current: Session,
    checkpoint: dict[str, Any] | None,
    now: datetime,
    *,
    session: Session,
    invocation_context: InvocationContext,
    marker_bytes: bytes,
    claim: tuple[str, datetime] | None,
) -> None:
    """Raise unless the recovery that read ``marker_bytes`` still owns the session."""

    profile = invocation_context.profile
    recorded = json.loads(marker_bytes)
    expected_statuses = completion_finalization.completion_finalization_statuses(recorded)
    if session.status in expected_statuses:
        expected_statuses = {session.status}
    changed = []
    if current.instance_id != session.instance_id:
        changed.append("the session was replaced by another one with its id")
    if current.run_epoch != session.run_epoch:
        changed.append(f"the run epoch is {current.run_epoch}, not {session.run_epoch}")
    if current.status not in expected_statuses:
        expected = " or ".join(sorted(status.value for status in expected_statuses))
        changed.append(f"the status is {current.status.value}, not {expected}")
    if changed:
        raise SessionRunFenced(f"Completion recovery lost its session: {'; '.join(changed)}.")
    active = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if (
        active is None
        or active.profile.fingerprint != profile.fingerprint
        or active.session_id != session.id
        or active.run_epoch != session.run_epoch
        or active.interaction_id != invocation_context.binding.interaction_id
    ):
        raise SessionRunFenced("Completion recovery lost its frozen profile.")
    if claim is None or claim[0] != invocation_context.recovery_claim_id or claim[1] <= now:
        raise SessionRunFenced("Completion recovery lost its live recovery claim.")
    environment = invocation_context.registered_environment
    if (
        environment is None
        or environment.spec.name != recorded["environment_name"]
        or environment.environment_exposure is not None
    ):
        raise SessionRunFenced("Completion recovery lost its cleanup-only environment.")
    marker = completion_finalization.pending_completion_finalization_from_checkpoint(checkpoint)
    if completion_finalization.copy_back_finished(checkpoint, recorded):
        raise CopyBackAlreadyFinished(
            "The worker that was thought lost finished its copy-back during recovery."
        )
    if marker is None:
        raise SessionRunFenced("Completion recovery found no completion marker any more.")
    if (
        canonical_durable_json_bytes(marker, "completion recovery marker") != marker_bytes
        or marker["execution_profile_fingerprint"] != profile.fingerprint
    ):
        raise SessionRunFenced("Completion recovery found another completion marker.")
