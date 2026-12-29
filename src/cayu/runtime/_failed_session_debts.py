"""What a failed session can still owe, for the sweeps that finish it.

A sweep that finds nothing owed stores that, and no sweep reads the session again until it
changes (``cayu.storage._failed_session_look_schema``). So a debt that is not looked for here
is missed for good, while one that is named too often only costs a read in every pass.
"""

from __future__ import annotations

from typing import Any

from cayu.runtime._held_tool_call_stop import TAKEN_CHECKPOINT_KEY
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions._completion_finalization import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
    files_out_of_reach,
    lost_run_owes_files,
)
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._invocation_terminal_decision import (
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.checkpoints import INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY
from cayu.sessions.records import Session
from cayu.sessions.recovery import _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY
from cayu.sessions.store import SessionStore

#: The number of these rules. Raise it with every new kind of debt and every key that moves to
#: ``DEBT_CHECKPOINT_KEYS``: the sweeps then look once more at each failed session.
FAILED_SESSION_RULES = 4

# Every key the runtime keeps in a session's checkpoint is in one of the next two sets.
# What a sweep over failed sessions finishes, or reads to tell whether there is something.
DEBT_CHECKPOINT_KEYS = frozenset(
    {
        "abandoned_session",
        "active_invocation_execution_profile",
        "environment_factory_allocation_intents",
        "environment_factory_allocation_receipts",
        "environment_factory_reconnect",
        "held_tool_calls_taken",
        "incomplete_session_recovery_claim",
        "initial_transcript_pending",
        "invocation_terminal_decision",
        "pending_completion_finalization",
        "settled_invocation_terminal_decision",
        "unsaved_bind",
    }
)
# What no sweep over failed sessions acts on. Another sweep, a person or the session's next
# run does, or nobody has to.
OTHER_CHECKPOINT_KEYS = frozenset(
    {
        "__cayu_provider_operation_cancellation_claim_v1__",
        "abandoned_unreplayable_tool_round",
        "ambiguous_pending_user_input",
        "approval_automatic_attempt",
        "approval_resolution_intent",
        "approval_resolution_knowledge",
        "approval_resolution_request",
        "automatic_recall",
        "automatic_recall_history",
        "before_stop_continuations",
        "browser_controls",
        "cayu:egress_authority_transition",
        "checkpoint_schema_version",
        "completion_result_event_publications",
        "context_compaction",
        "durable_subagent_submission_seeds",
        "durable_subagent_submissions",
        "environment_factory_allocation_generations",
        "environment_factory_allocation_identity",
        "environment_factory_allocation_identity_binding",
        "environment_factory_allocation_owner",
        "environment_factory_pending_disposals",
        "environment_factory_retired_disposals",
        "execution_snapshots",
        "foreground_child_post_action_continuation",
        "foreground_child_terminal",
        "foreground_child_wait",
        "foreground_parent_continuation",
        "held_tool_call_asked",
        "held_tool_calls_closed",
        "held_tool_calls_untold",
        "held_tool_calls_waiting",
        "invocation_configuration",
        "invocation_lifecycle_receipt",
        "last_model_step_publication",
        "model_failover",
        "pending_interruption_cascade",
        "pending_session_interrupt",
        "pending_tool_approval",
        "pending_tool_approval_knowledge",
        "pending_tool_round",
        "pending_user_input",
        "pending_wake",
        "producer_output_owner",
        "prompt_anatomy_transition_intents",
        "provider_operation_fallback_dispatch_ordinals",
        "provider_operation_pending_resolution_disposition",
        "queued_dispatch_terminal_receipts",
        "recovery_plan_execution",
        "runtime_authored_user_message",
        "session_continuations",
        "session_exports",
        "session_operations",
        "session_run_operation",
        "settled_copy_back",
        "shared_environment_allocations",
        "usage_triggered_context",
        "user_input_resolution_intent",
        "work_attempt_recovery_authority",
        "workspace_checkpoints",
        "workspace_observations",
    }
)


def owes_by_checkpoint(session: Session, checkpoint: dict[str, Any] | None) -> bool | None:
    """Whether a failed session owes something, or ``None`` when more than this has to be read.

    ``True`` also stands for what cannot be told, such as a key that is in no set.
    """

    if checkpoint is None:
        return False
    if (
        not checkpoint.keys() <= DEBT_CHECKPOINT_KEYS | OTHER_CHECKPOINT_KEYS
        or PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint
        or INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY in checkpoint
        or _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY in checkpoint
        # Somebody may still be asked about them, whether the session was closed or failed.
        or TAKEN_CHECKPOINT_KEY in checkpoint
        # Its files are still in a sandbox that may not be registered here.
        or lost_run_owes_files(session.status, checkpoint)
    ):
        return True
    profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if profile is not None and not active_invocation_execution_profile_is_released(
        profile, session_id=session.id, run_epoch=session.run_epoch
    ):
        # Its run still ends, or was lost before it let go of the session.
        return True
    if (
        ABANDONED_SESSION_CHECKPOINT_KEY in checkpoint
        # Nothing can save them, but its history may not say so yet.
        or files_out_of_reach(session.status, checkpoint) is not None
    ):
        return None
    settled = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    # The failure of a linked task can leave its environment to clean up.
    return None if settled is not None and settled.runtime_task_failure_id is not None else False


async def a_subagent_call_is_open(
    store: SessionStore, session: Session, record: dict[str, Any]
) -> bool:
    """Whether an abandoned session has a call to settle once the subagent that it started ends.

    That end changes nothing in the session itself.
    """

    owner = ToolEffectStateOwner(store)
    for call in record["unknown_tool_calls"]:
        effect = await owner.resolve_call(
            session, tool_round_id=call["tool_round_id"], tool_call_id=call["tool_call_id"]
        )
        if (
            effect is not None
            and effect.child_recovery_arguments is not None
            and effect.state in {"prepared", "executing", "outcome_unknown"}
        ):
            return True
    return False
