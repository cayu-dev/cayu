"""Take a tool round that can't be replayed out of a session's resumable work.

The round's evidence stays in the checkpoint. Its assistant message never enters the
transcript, because it may hold a secret or provider state that nothing can check any more.
"""

from __future__ import annotations

from typing import Any

from cayu._validation import copy_durable_record
from cayu.sessions import _model_completion_publication as model_completion_publication
from cayu.sessions import _pending_tool_round as pending_rounds
from cayu.sessions import _pending_tool_round_reader as pending_round_reader
from cayu.sessions.records import Session
from cayu.vaults.redaction import SecretRedactor

ABANDONED_UNREPLAYABLE_TOOL_ROUND_CHECKPOINT_KEY = "abandoned_unreplayable_tool_round"


def retain_abandoned_unreplayable_tool_round(
    checkpoint: dict[str, Any],
    durable_round: dict[str, Any],
) -> dict[str, Any]:
    """Retain every opaque round while making repeated archival idempotent."""

    copied = copy_durable_record(checkpoint, "checkpoint")
    abandoned = copied.get(ABANDONED_UNREPLAYABLE_TOOL_ROUND_CHECKPOINT_KEY)
    if abandoned is None:
        copied[ABANDONED_UNREPLAYABLE_TOOL_ROUND_CHECKPOINT_KEY] = {
            "schema_version": 1,
            "reason": "opaque_provider_state",
            "tool_round": durable_round,
        }
        return copied
    if type(abandoned) is not dict or type(abandoned.get("tool_round")) is not dict:
        raise RuntimeError("Session retains malformed abandoned tool-round evidence.")
    if abandoned["tool_round"] == durable_round:
        return copied
    prior = abandoned.get("prior_tool_rounds", [])
    if type(prior) is not list or any(type(item) is not dict for item in prior):
        raise RuntimeError("Session retains malformed abandoned tool-round history.")
    abandoned["prior_tool_rounds"] = [*prior, abandoned["tool_round"]]
    abandoned["tool_round"] = durable_round
    return copied


def pop_abandoned_round_model_step_pointer(
    checkpoint: dict[str, Any], *, model_step_id: str, tool_round_id: str
) -> None:
    """Drop the deferred model-step pointer of a round leaving resumable work."""

    pointer = model_completion_publication.model_step_publication_from_checkpoint(checkpoint)
    if pointer is None:
        return
    if (
        not pointer.assistant_message_deferred
        or pointer.logical_step_id != model_step_id
        or pointer.tool_round_id != tool_round_id
    ):
        raise RuntimeError("Abandoned tool round conflicts with its durable model-step pointer.")
    checkpoint.pop(model_completion_publication.LAST_MODEL_STEP_PUBLICATION_CHECKPOINT_KEY)


def checkpoint_without_pending_tool_round(
    session: Session,
    checkpoint: dict[str, Any] | None,
    pending_round: pending_rounds.PendingToolRound,
    *,
    redactor: SecretRedactor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remove one exact round, and its deferred assistant step, from resumable work."""

    expected_identity = pending_rounds.pending_tool_round_identity(pending_round)
    current = pending_round_reader.pending_tool_round_from_checkpoint(
        checkpoint,
        redactor=redactor,
        consume_on_rejection=True,
        runtime_session=session,
    )
    if current is None or pending_rounds.pending_tool_round_identity(current) != expected_identity:
        raise RuntimeError("Pending tool round changed before it was abandoned.")
    copied = copy_durable_record(checkpoint, "checkpoint")
    durable_round = copied.pop(pending_rounds.PENDING_TOOL_ROUND_CHECKPOINT_KEY)
    pop_abandoned_round_model_step_pointer(
        copied,
        model_step_id=expected_identity.model_step_id,
        tool_round_id=expected_identity.tool_round_id,
    )
    return copied, durable_round
