"""Exact native failure readback for an independently authenticated producer."""

from hashlib import sha256

from cayu._validation import canonical_durable_json_bytes
from cayu.collaboration._producer_contracts import ProducerNativeFailure
from cayu.events import EventType
from cayu.execution_profiles import (
    ExecutionProfileIdentity,
)
from cayu.runtime._completed_producer_turn import (
    WORKSPACE_SAVE_EVENT_TYPES,
    saved_completed_turn,
    stopped_after_save,
)
from cayu.runtime._producer_lineage import require_producer_epoch
from cayu.sessions._checkpoint_preservation import _invocation_lifecycle_authority_read_scope
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions._interaction_receipts import _load_interaction_transition_receipt
from cayu.sessions._producer_checkpoint import workspace_owed_key
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import SessionStatus


async def read_native_failure(store, attachment, index):
    """Read native settlement, never infer failure from a mutable session status.

    The producer attachment pins the session and its immutable operation receipts.
    The event query only locates a receipt; the native owner authenticates its
    complete invocation/profile/incarnation before it becomes production evidence.
    No output, execution authority, effect exclusion or ledger settlement is minted.
    """
    invocation = index.invocation
    if invocation is None:
        return None
    prepared = attachment.command.admission.prepared
    assert prepared is not None
    profile = ExecutionProfileIdentity.model_validate_json(prepared.execution_profile_json)
    if invocation.profile_commitment != "sha256:" + profile.fingerprint:
        raise ValueError("Producer failure profile conflicts.")
    active = ActiveInvocationExecutionProfile(
        session_id=index.session_id,
        interaction_id=invocation.interaction_id,
        run_epoch=invocation.run_epoch,
        profile=profile,
    )
    rows = await store.query_events(
        EventQuery(
            session_id=index.session_id,
            interaction_id=invocation.interaction_id,
            # A failed invocation may retain a pending tool round. Its
            # interaction event then remains paused, while the exact native
            # transition records FAILED. Event classification is not proof.
            event_types=(
                EventType.INTERACTION_FAILED,
                EventType.INTERACTION_PAUSED,
                EventType.INTERACTION_INTERRUPTED,
            ),
            # Locate the latest candidate, then authenticate its exact native
            # receipt and epoch. Prior human pauses are not terminal failures.
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if not rows:
        return None
    event = rows[0].event
    session = await store.load(index.session_id)
    if session is None or session.instance_id != index.session_instance_id:
        raise ValueError("Producer failure session is unavailable.")
    with _invocation_lifecycle_authority_read_scope():
        checkpoint = await store.load_checkpoint(index.session_id)
    receipt = await _settlement_receipt(store, index, profile, checkpoint, session, event)
    if receipt is None or (
        not receipt.status_changed
        or receipt.transition.event != event
        or event.interaction_id != invocation.interaction_id
    ):
        raise ValueError("Producer failure lacks exact native settlement.")
    from cayu.sessions._invocation_lifecycle import (
        require_invocation_rebind_lineage,
    )

    current = active_invocation_execution_profile_from_checkpoint(checkpoint)
    if index.cleanup_receipt is not None:
        assert index.cleanup_receipt.run_epoch is not None
        current = ActiveInvocationExecutionProfile(
            session_id=index.session_id,
            interaction_id=invocation.interaction_id,
            run_epoch=index.cleanup_receipt.run_epoch,
            profile=profile,
        )
    if current is None:
        raise ValueError("Producer failure lacks retained invocation authority.")
    require_invocation_rebind_lineage(
        checkpoint, session_instance_id=index.session_instance_id, original=active, current=current
    )
    require_invocation_rebind_lineage(
        checkpoint,
        session_instance_id=index.session_instance_id,
        original=active,
        current=ActiveInvocationExecutionProfile(
            session_id=index.session_id,
            interaction_id=invocation.interaction_id,
            run_epoch=receipt.session.run_epoch,
            profile=profile,
        ),
    )
    if receipt.session.run_epoch < current.run_epoch:
        return None
    if receipt.session.run_epoch != current.run_epoch:
        raise ValueError("Producer failure belongs to a future invocation.")
    disposition = "failed"
    settlement = receipt.transition.model_dump(mode="json")
    if receipt.transition.to_status is SessionStatus.INTERRUPTED:
        stopped = None
        if index.paused_stop is not None:
            released = await store._read_native_producer_release(attachment.command)
            if (
                released.run_epoch != receipt.session.run_epoch
                or released.run_epoch != index.paused_stop.run_epoch
                or released.release_commitment != index.paused_stop.release_commitment
            ):
                raise ValueError("Paused producer stop release conflicts.")
            stopped = {
                "paused_stop": index.paused_stop.model_dump(mode="json"),
                "release": released.model_dump(mode="json"),
            }
        else:
            stopped = await _stopped_invocation_evidence(store, attachment, index, event)
        if stopped is None:
            if event.type is not EventType.INTERACTION_INTERRUPTED:
                # Human gates and retained provider/effect recovery use PAUSED,
                # even when the containing session has interrupted status.
                return None
            # Stream abandonment and caller cancellation can terminalize without
            # an explicit producer-steering request. The exact transition above
            # authenticates the terminal interaction; independently require the
            # protected lifecycle release (including any recovery rebind chain).
            # This proves native completion, not external-effect settlement.
            released = await store._read_native_producer_release(attachment.command)
            if (
                released.registration != attachment.command
                or released.session_id != index.session_id
                or released.session_instance_id != index.session_instance_id
                or released.interaction_id != invocation.interaction_id
            ):
                raise ValueError("Producer interruption release belongs to another invocation.")
            stopped = {"release": released.model_dump(mode="json")}
        disposition = "stopped"
        settlement = {"transition": settlement, **stopped}
    elif receipt.transition.to_status is not SessionStatus.FAILED:
        # Approval/input and effect-reconciliation pauses remain unresolved,
        # never an invented failure or permission to replay the producer.
        return None
    return ProducerNativeFailure(
        registration=attachment.command,
        interaction_id=invocation.interaction_id,
        run_epoch=receipt.session.run_epoch,
        event_id=event.id,
        settlement_commitment="sha256:"
        + sha256(
            canonical_durable_json_bytes(settlement, "producer_failure_settlement")
        ).hexdigest(),
        disposition=disposition,
    )


async def _settlement_receipt(store, index, profile, checkpoint, session, event):
    """Load an interaction settlement by the epoch that recorded it.

    A resumed or recovered producer settles in a later epoch than the one that
    admitted it. That epoch can still be the current one, because the run fence
    stays held while a workspace is unsaved.
    """
    raw = await store._load_historical_interaction_settlement_record(index.session_id, event.id)
    if raw is None:
        return None
    settled = _load_interaction_transition_receipt(raw).invocation_active_profile
    if settled is None:
        return None
    active = require_producer_epoch(index, checkpoint, profile, settled.run_epoch)
    if session.run_epoch == active.run_epoch:
        return await store._load_interaction_transition_receipt_by_event_id(
            index.session_id,
            event_id=event.id,
            expected_session_instance_id=index.session_instance_id,
            expected_active_invocation_profile=active,
        )
    return await store.load_historical_interaction_settlement(
        index.session_id,
        expected_session_instance_id=index.session_instance_id,
        expected_event=event,
        expected_profile=profile,
    )


async def read_output_after_workspace(store, session, output, profile, attachment, index):
    """Resolve an answer whose session still had to save its workspace.

    Output is retained first, then its interaction settles, and then a
    completion-critical workspace is saved. Until all three happened the answer is
    unresolved (``None``), and a session that failed or was stopped on the way has
    no answer to deliver. Input queued behind the answer also ends the session
    ``interrupted``, but doesn't stop the answer: the save alone decides then. Without
    such a workspace the retained output is final, so it stays readable when the
    worker is lost before the interaction settles.
    """
    if session.status is SessionStatus.COMPLETED or index.cleanup_receipt is not None:
        # Cleanup already fixed the completion it settled. The status can belong
        # to a later invocation.
        return output
    rows = await store.query_events(
        EventQuery(
            session_id=index.session_id,
            interaction_id=output.interaction_id,
            event_types=(EventType.INTERACTION_COMPLETED,),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    if not rows:
        if await store.load_session_operation(
            index.session_id, workspace_owed_key(index.operation_key)
        ):
            return await read_native_failure(store, attachment, index)
        return output
    event = rows[0].event
    with _invocation_lifecycle_authority_read_scope():
        checkpoint = await store.load_checkpoint(index.session_id)
    receipt = await _settlement_receipt(store, index, profile, checkpoint, session, event)
    if (
        receipt is None
        or receipt.transition.event != event
        or event.interaction_id != output.interaction_id
    ):
        raise ValueError("Producer output lacks its exact native settlement.")
    if receipt.transition.to_status is not SessionStatus.RUNNING:
        return output
    if await store.query_events(
        EventQuery(
            session_id=index.session_id,
            event_types=(EventType.SESSION_COMPLETED,),
            after_sequence=rows[0].sequence,
            limit=1,
        )
    ):
        # The workspace was saved. The status can belong to later work.
        return output
    # The first of these events is final: a save that a later recovery repeats
    # can't bring back an answer that was already reported as lost.
    ended = await store.query_events(
        EventQuery(
            session_id=index.session_id,
            event_types=WORKSPACE_SAVE_EVENT_TYPES,
            after_sequence=rows[0].sequence,
            limit=1,
        )
    )
    if ended and saved_completed_turn(ended[0].event):
        return output
    stopped = await stopped_after_save(store, ended[0]) if ended else None
    if stopped:
        return output
    if session.status is SessionStatus.INTERRUPTED and stopped is None:
        # The session is marked interrupted before its workspace is saved, or its stop
        # before that is published.
        return None
    if session.status not in (SessionStatus.FAILED, SessionStatus.INTERRUPTED):
        return None
    settlement = {
        "transition": receipt.transition.model_dump(mode="json"),
        "session_status": session.status.value,
    }
    return ProducerNativeFailure(
        registration=output.registration,
        interaction_id=output.interaction_id,
        run_epoch=receipt.session.run_epoch,
        event_id=event.id,
        settlement_commitment="sha256:"
        + sha256(
            canonical_durable_json_bytes(settlement, "producer_failure_settlement")
        ).hexdigest(),
        disposition="failed" if session.status is SessionStatus.FAILED else "stopped",
    )


async def _stopped_invocation_evidence(store, attachment, index, event):
    """A paused status or a requested stop is not proof that steering completed."""
    from cayu.collaboration._preparation import contract_bytes
    from cayu.runtime._session_steering import steering_operation_key
    from cayu.runtime.session_steering import SessionSteeringReceipt
    from cayu.sessions._checkpoint_preservation import _invocation_lifecycle_authority_read_scope
    from cayu.sessions._invocation_terminal_decision import (
        InvocationTerminalOutcome,
        settled_invocation_terminal_decision_from_checkpoint,
    )
    from cayu.vaults.redaction import SecretRedactor

    invocation = index.invocation
    assert invocation is not None
    key = steering_operation_key(index.session_instance_id, invocation.interaction_id)
    with _invocation_lifecycle_authority_read_scope():
        checkpoint = await store.load_checkpoint(index.session_id)
    decision = settled_invocation_terminal_decision_from_checkpoint(checkpoint)
    if (
        decision is None
        or decision.outcome is not InvocationTerminalOutcome.INTERRUPTED
        or decision.interruption_request_id != key
    ):
        return None
    raw = await store.load_session_operation(index.session_id, key)
    if raw is None:
        raise ValueError("Producer stop decision lacks native steering evidence.")
    steering = SessionSteeringReceipt.model_validate(raw)
    expected_key = (
        "producer-stop:"
        + sha256(
            contract_bytes(attachment.command.operation, redactor=SecretRedactor())
        ).hexdigest()
    )
    if (
        steering.request.idempotency_key != expected_key
        or steering.request.session_id != index.session_id
        or steering.request.session_instance_id != index.session_instance_id
        or steering.request.interaction_id != invocation.interaction_id
        or decision.session_id != index.session_id
        or decision.session_instance_id != index.session_instance_id
        or steering.request.expected_run_epoch > decision.run_epoch
        or decision.profile_interaction_id != invocation.interaction_id
        or decision.interaction_id != event.interaction_id
        or event.id
        not in (decision.interaction_event_id, decision.predecessor_interaction_event_id)
        or "sha256:" + decision.execution_profile_fingerprint != invocation.profile_commitment
        or steering.execution_profile_fingerprint != decision.execution_profile_fingerprint
    ):
        raise ValueError("Producer stop terminal evidence conflicts with its invocation.")
    prepared = attachment.command.admission.prepared
    assert prepared is not None
    profile = ExecutionProfileIdentity.model_validate_json(prepared.execution_profile_json)
    require_producer_epoch(index, checkpoint, profile, steering.request.expected_run_epoch)
    require_producer_epoch(index, checkpoint, profile, decision.run_epoch)
    return {
        "decision": decision.model_dump(mode="json"),
        "steering": steering.model_dump(mode="json"),
    }
