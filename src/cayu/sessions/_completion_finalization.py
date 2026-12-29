"""Saved completion-finalization evidence shared by storage and runtime cleanup.

Reading a marker validates and detaches its data; it does not grant authority
for cleanup or publication. Native stores and runtime owners retain those checks.
"""

from __future__ import annotations

from typing import Any

import cayu.sessions as sessions
from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_record,
    require_clean_nonblank,
)
from cayu.sessions import _checkpoint_mutations as checkpoint_mutation_rules
from cayu.sessions._checkpoint_mutations import RuntimePublicationMutation
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.checkpoints import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    UNSAVED_BIND_CHECKPOINT_KEY,
)

#: Set for a completed producer turn, so that recovery copies its edits back.
TURN_COMPLETED_KEY = "turn_completed"
#: Takes the marker's place when it is cleared: whose copy-back it was, and whether it was
#: made (``copied``) or given up. Storing a marker removes it.
SETTLED_COPY_BACK_CHECKPOINT_KEY = "settled_copy_back"
#: Set once nothing is left to copy (``saved``, or ``lost`` with its environment), while the
#: failed session's linked task still has to fail. ``task_id`` names that task.
COPY_BACK_ENDED_KEY = "copy_back_ended"
#: Who gave the files up, and why. Only a recovery that finishes the marker may clear it.
DISCARD_KEY = "discarded"
#: In a discard, and in the settled record after it: the turn whose files were given up, when
#: nothing had recorded them as owed. Its worker, which knows its bind by a name that is not
#: stored, can only recognise the decision by this.
DISCARDED_TURN_KEY = "interaction_id"
_MAX_COMPLETION_FINALIZATION_CHECKPOINT_BYTES = 4 * 1024 * 1024


def pending_completion_finalization_from_checkpoint(
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return private finalization retry state for an invocation's terminal outcome."""

    if checkpoint is None:
        return None
    raw = checkpoint.get(PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY)
    if raw is None:
        return None
    if type(raw) is not dict:
        raise ValueError("Pending completion finalization checkpoint must be an object.")
    marker = copy_durable_json_object(raw, "pending completion finalization")
    if (
        type(marker.get("version")) is not int
        or marker["version"] != 1
        or marker.get("outcome") not in ("completed", "failed", "interrupted")
    ):
        raise ValueError("Pending completion finalization checkpoint has an unsupported format.")
    for field_name in (
        "environment_name",
        "binding_generation_id",
        "execution_profile_fingerprint",
    ):
        value = marker.get(field_name)
        if type(value) is not str:
            raise ValueError(f"Pending completion finalization {field_name} must be a string.")
        require_clean_nonblank(value, field_name)
    bind_id = marker.get("bind_id")
    if bind_id is not None:
        if type(bind_id) is not str:
            raise ValueError("Pending completion finalization bind_id must be a string.")
        require_clean_nonblank(bind_id, "bind_id")
    disposal_state = marker.get("disposal_state")
    if disposal_state is not None and type(disposal_state) is not dict:
        raise ValueError("Completion disposal state must be an object.")
    task_id = marker.get("task_id")
    if task_id is not None:
        if type(task_id) is not str:
            raise ValueError("Pending completion finalization task_id must be a string.")
        require_clean_nonblank(task_id, "task_id")
    if type(marker.get(TURN_COMPLETED_KEY, False)) is not bool:
        raise ValueError("Pending completion finalization turn_completed must be a boolean.")
    if marker.get(COPY_BACK_ENDED_KEY, "saved") not in ("saved", "lost"):
        raise ValueError("Pending completion finalization copy_back_ended is not supported.")
    if type(marker.get("binding_state")) is not dict:
        raise ValueError("Pending completion finalization binding state must be an object.")
    if (
        len(
            canonical_durable_json_bytes(
                marker,
                "pending completion finalization",
            )
        )
        > _MAX_COMPLETION_FINALIZATION_CHECKPOINT_BYTES
    ):
        raise ValueError("Pending completion finalization checkpoint exceeds its byte limit.")
    return marker


def unsaved_bind_from_checkpoint(checkpoint: dict[str, Any] | None) -> dict[str, Any] | None:
    """Which bind's files nobody has saved or recorded as owed yet (``runtime/_unsaved_bind``)."""

    raw = (checkpoint or {}).get(UNSAVED_BIND_CHECKPOINT_KEY)
    if raw is None:
        return None
    if (
        type(raw) is not dict
        or raw.get("version") != 1
        or type(raw.get("owed_after_stop")) is not bool
        or type(raw.get("reattaches", True)) is not bool
        or any(
            type(raw.get(name)) is not str or not raw[name].strip()
            for name in ("environment_name", "binding_generation_id", "bind_id", "operation_key")
        )
    ):
        raise ValueError("The checkpoint's unsaved bind has an unsupported format.")
    return copy_durable_json_object(raw, "unsaved bind")


def out_of_reach(unsaved: dict[str, Any]) -> bool:
    """Whether its bind recorded that no other process can reattach to it.

    A key that doesn't say so may still be reached.
    """

    return unsaved.get("reattaches") is False


def files_out_of_reach(
    status: sessions.SessionStatus, checkpoint: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The key of a failed session whose files only the lost process could reach."""

    unsaved = unsaved_bind_from_checkpoint(checkpoint)
    if (
        status is sessions.SessionStatus.FAILED
        and unsaved is not None
        and unsaved["owed_after_stop"]
        and out_of_reach(unsaved)
    ):
        return unsaved
    return None


def lost_run_owes_files(status: sessions.SessionStatus, checkpoint: dict[str, Any] | None) -> bool:
    """Whether a session that has ended owes the files of a run that was lost before its end.

    Files that only the lost process could reach can't be saved. A failed session then owes
    nothing, as when its own worker ends it. Any other one waits for a person, since what it
    goes on with would delete them.
    """

    unsaved = unsaved_bind_from_checkpoint(checkpoint)
    return (
        unsaved is not None
        and unsaved["owed_after_stop"]
        and not (status is sessions.SessionStatus.FAILED and out_of_reach(unsaved))
    )


def has_unsettled_copy_back(
    status: sessions.SessionStatus, checkpoint: dict[str, Any] | None
) -> bool:
    """Whether an ended session still has a copy-back to make, or the rest of one to finish."""

    return pending_completion_finalization_from_checkpoint(
        checkpoint
    ) is not None or lost_run_owes_files(status, checkpoint)


def marker_bind_id(marker: dict[str, Any]) -> str:
    """Which bind owes the copy-back of ``marker``.

    A worker of an earlier version stores only the generation of its environment.
    """

    return marker.get("bind_id") or marker["binding_generation_id"]


def checkpoint_with_owed_copy_back(
    checkpoint: dict[str, Any], marker: dict[str, Any]
) -> dict[str, Any]:
    """Store ``marker`` in ``checkpoint``. How an earlier copy-back ended says nothing now."""

    checkpoint.pop(SETTLED_COPY_BACK_CHECKPOINT_KEY, None)
    checkpoint.pop(UNSAVED_BIND_CHECKPOINT_KEY, None)
    checkpoint[PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY] = marker
    return checkpoint


def checkpoint_with_settled_copy_back(
    checkpoint: dict[str, Any], marker: dict[str, Any], *, copied: bool = True
) -> dict[str, Any]:
    """Replace ``marker`` in ``checkpoint`` with the record of how its copy-back ended."""

    checkpoint.pop(PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY)
    checkpoint[SETTLED_COPY_BACK_CHECKPOINT_KEY] = settled_by_ended_marker(marker) or {
        "bind_id": marker_bind_id(marker),
        "copied": copied,
    }
    discarded = marker.get(DISCARD_KEY)
    if type(discarded) is dict and discarded.get(DISCARDED_TURN_KEY) is not None:
        checkpoint[SETTLED_COPY_BACK_CHECKPOINT_KEY][DISCARDED_TURN_KEY] = discarded[
            DISCARDED_TURN_KEY
        ]
    return checkpoint


def settled_by_ended_marker(marker: dict[str, Any] | None) -> dict[str, Any] | None:
    """How the copy-back of a marker ended that is only kept for its task. Else nothing."""

    if marker is None or COPY_BACK_ENDED_KEY not in marker:
        return None
    return {
        "bind_id": marker_bind_id(marker),
        "copied": marker[COPY_BACK_ENDED_KEY] == "saved",
    }


def still_has_files_to_copy(marker: dict[str, Any] | None) -> bool:
    """Whether recovering ``marker`` copies files, and doesn't only finish what comes after."""

    return (
        marker is not None
        and settled_by_ended_marker(marker) is None
        # Stored once only the sandbox is left to dispose of.
        and marker.get("disposal_state") is None
    )


def keeps_next_turn_waiting(marker: dict[str, Any] | None) -> bool:
    """Whether a turn that began now would lose files, or meet a sandbox that was given up."""

    return marker is not None and (still_has_files_to_copy(marker) or DISCARD_KEY in marker)


async def owed_marker(store: sessions.SessionStore, session_id: str) -> dict[str, Any] | None:
    """What keeps the next turn of a session that has ended waiting, if anything does.

    That is its marker, or the bind of a lost run, of which recovery makes the marker.
    """

    fields = await store.load_checkpoint_fields(
        [session_id],
        [PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY, UNSAVED_BIND_CHECKPOINT_KEY],
    )
    checkpoint = fields.get(session_id)
    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    if keeps_next_turn_waiting(marker):
        return marker
    unsaved = unsaved_bind_from_checkpoint(checkpoint)
    if unsaved is None or not unsaved["owed_after_stop"]:
        return None
    if out_of_reach(unsaved):
        session = await store.load(session_id)
        if session is None or not lost_run_owes_files(session.status, checkpoint):
            return None
    return unsaved


def require_no_files_owed(
    session_id: str, status: sessions.SessionStatus, checkpoint: dict[str, Any] | None
) -> None:
    """Refuse to let a turn begin that would bind a workspace whose files are still owed.

    Binding it afresh clears what the last turn left there. Nothing here says whether that
    turn's owner still lives, so ask that first.
    """

    marker = (checkpoint or {}).get(PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY)
    if lost_run_owes_files(status, checkpoint) or (
        marker is not None
        and keeps_next_turn_waiting(pending_completion_finalization_from_checkpoint(checkpoint))
    ):
        from cayu.sessions.recovery import SessionOwesFiles

        raise SessionOwesFiles(session_id, status)


def checkpoint_without_marker(
    checkpoint: dict[str, Any] | None, expected: dict[str, Any], *, copied: bool
) -> dict[str, Any] | None:
    """Clear ``expected`` because its copy-back was made, or because it never can be."""

    current = pending_completion_finalization_from_checkpoint(checkpoint)
    if checkpoint is None or current is None:
        return checkpoint
    if not same_completion_marker(current, expected):
        raise RuntimeError("Completion finalization marker changed before cleanup.")
    return checkpoint_with_settled_copy_back(
        copy_durable_record(checkpoint, "checkpoint"), current, copied=copied
    )


def copy_back_finished(checkpoint: dict[str, Any] | None, marker: dict[str, Any]) -> bool:
    """Whether ``marker``'s copy-back was made since, although it was still owed then."""

    if checkpoint is None or COPY_BACK_ENDED_KEY in marker or "bind_id" not in marker:
        # The worker of a marker without a bind leaves no record of how its copy-back ended.
        # One that names its generation can be of an earlier turn.
        return False
    current = pending_completion_finalization_from_checkpoint(checkpoint)
    settled = (
        checkpoint.get(SETTLED_COPY_BACK_CHECKPOINT_KEY)
        if current is None
        else settled_by_ended_marker(current)
    )
    return settled == {"bind_id": marker_bind_id(marker), "copied": True}


def copy_back_given_up(checkpoint: dict[str, Any] | None, marker: dict[str, Any]) -> bool:
    """Whether ``checkpoint`` says that the files ``marker`` names are lost."""

    settled = (checkpoint or {}).get(SETTLED_COPY_BACK_CHECKPOINT_KEY)
    return (
        type(settled) is dict
        and settled.get("bind_id") == marker_bind_id(marker)
        and settled.get("copied") is False
    )


def fails_its_task(
    marker: dict[str, Any], status: sessions.SessionStatus, *, next_turn_runs: bool = False
) -> bool:
    """Whether the turn of ``marker`` ends its linked task as failed, however its copy ended.

    The marker of a completed turn says ``completed`` also after a stop, and after a failed
    copy-back. The first leaves the task as it is. The second fails the session, from
    ``running``, and the task with it. ``next_turn_runs`` says that ``status`` is that of a
    later turn, which has taken the task over.
    """

    if marker["outcome"] != "completed" or next_turn_runs:
        return False
    return status in (sessions.SessionStatus.RUNNING, sessions.SessionStatus.FAILED)


def completion_finalization_statuses(
    marker: dict[str, Any],
) -> frozenset[sessions.SessionStatus]:
    """The statuses besides ``running`` that a session can have while it owes this copy-back.

    A marker keeps the outcome of its turn, which decides what is copied back. A stop can
    win over a completed turn, and recovery ends one whose worker was lost as failed. A
    failure is decided before its copy-back begins, so no stop follows it. A paused session
    could fail while it still owed its files, before a turn was refused until they are copied.
    """

    status = sessions.SessionStatus
    return {
        "completed": frozenset({status.INTERRUPTING, status.INTERRUPTED, status.FAILED}),
        "failed": frozenset({status.FAILED}),
        "interrupted": frozenset({status.INTERRUPTING, status.INTERRUPTED, status.FAILED}),
    }[marker["outcome"]]


def same_completion_marker(left: dict[str, Any] | None, right: dict[str, Any]) -> bool:
    if left is None:
        return False
    if "disposal_state" in right and left.get("disposal_state") != right["disposal_state"]:
        return False
    return {key: value for key, value in left.items() if key != "disposal_state"} == {
        key: value for key, value in right.items() if key != "disposal_state"
    }


def _validate_completion_finalization_mutation_shape(value: dict[str, Any]) -> None:
    """Completion may only install one previously absent finalization marker."""

    operations = value.get("operations")
    if type(operations) is not list or len(operations) != 1:
        raise ValueError(
            "A completion-finalization transition requires exactly one checkpoint operation."
        )
    operation = operations[0]
    if (
        type(operation) is not dict
        or operation.get("key") != PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY
        or operation.get("expected_value_digest") is not None
        or operation.get("action") != "set"
        or type(operation.get("value")) is not dict
    ):
        raise ValueError("A completion-finalization transition must install a new pending marker.")


def _prepare_queue_completion_checkpoint_mutation(
    value: dict[str, Any] | None,
    to_status: sessions.SessionStatus,
) -> RuntimePublicationMutation | None:
    if value is None:
        return None
    if to_status is not sessions.SessionStatus.RUNNING:
        raise ValueError("Queue completion checkpointing must retain running status.")
    copied = copy_durable_json_object(value, "checkpoint_mutation")
    _validate_completion_finalization_mutation_shape(copied)
    mutation = RuntimePublicationMutation.model_validate(copied)
    pending_completion_finalization_from_checkpoint(
        {PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY: mutation.operations[0].value}
    )
    return mutation


def _apply_queue_completion_checkpoint_mutation(
    session: sessions.Session,
    mutation: RuntimePublicationMutation,
    checkpoint: dict[str, Any] | None,
) -> dict[str, Any]:
    """Check durable owner authority under the session lock, then apply the marker CAS."""

    active = active_invocation_execution_profile_from_checkpoint(checkpoint)
    marker = mutation.operations[0].value
    if (
        session.status is not sessions.SessionStatus.RUNNING
        or active is None
        or active.session_id != session.id
        or active.run_epoch != session.run_epoch
        or marker["execution_profile_fingerprint"] != active.profile.fingerprint
        or marker["environment_name"] != session.environment_name
    ):
        raise SessionRunFenced("Queue completion finalization lost its active owner authority.")
    updated = checkpoint_mutation_rules._apply_runtime_publication_checkpoint_mutation(
        mutation, checkpoint
    )
    assert updated is not None
    return updated
