"""Read-only historical terminal evidence for an exact admitted delivery."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.events import EventType
from cayu.resource_access import _runtime_owned_store_access
from cayu.sessions._completion_finalization import (
    _prepare_queue_completion_checkpoint_mutation,
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions._execution_profile_checkpoint import ActiveInvocationExecutionProfile
from cayu.sessions._interaction_receipts import (
    _interaction_transition_spec_from_receipt,
    _load_invocation_terminal_event_receipt,
)
from cayu.sessions._invocation_lifecycle import (
    InvocationLifecycleCommandKind,
    ReleaseInvocationCommand,
    _historical_terminal_release_receipt_from_state,
    _invocation_lifecycle_command_sha256,
    _invocation_lifecycle_receipt_ledger_from_checkpoint,
    _InvocationLifecycleCommandReceipt,
)
from cayu.sessions._invocation_terminal_decision import (
    InvocationTerminalOutcome,
    invocation_terminal_decision_from_checkpoint,
    invocation_terminal_decision_matches_active_profile,
    invocation_terminal_event_id,
)
from cayu.sessions._paired_writes import owed_decision_from_install_mutation
from cayu.sessions._runtime_publication import _runtime_publication_event_digest
from cayu.sessions._terminal_evidence import (
    TERMINAL_EVIDENCE_EVENT_TYPES,
    TERMINAL_LIFECYCLE_EVENT_TYPES,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.interactions import (
    INTERACTION_LIFECYCLE_EVENT_TYPES,
    INTERACTION_TERMINAL_EVENT_TYPES,
)
from cayu.sessions.records import Session, SessionStatus

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.events import Event
    from cayu.sessions._interaction_receipts import _InteractionTransitionReceipt
    from cayu.sessions.store import SessionStore


@dataclass(frozen=True, slots=True)
class _CompletedDeliveryProof:
    """Content-free historical proof that one original admitted turn completed."""

    session_id: str
    session_instance_id: str
    interaction_id: str
    admitted_run_epoch: int
    released_run_epoch: int
    completion_event_id: str

    def valid_epochs(self) -> bool:
        # Structural only. Every answered pause adds a release and a rebind.
        return (
            type(self.admitted_run_epoch) is int
            and type(self.released_run_epoch) is int
            and 1 <= self.admitted_run_epoch < self.released_run_epoch <= MAX_DURABLE_JSON_INTEGER
            and (self.released_run_epoch - self.admitted_run_epoch) % 2 == 1
        )

    def original_admission(
        self, checkpoint: dict[str, Any] | None
    ) -> _InvocationLifecycleCommandReceipt | None:
        """Find the original admission, never a continuation at a later epoch."""
        kind = (
            InvocationLifecycleCommandKind.CREATE
            if self.admitted_run_epoch == 1
            else InvocationLifecycleCommandKind.ADMIT
        )
        matches = [
            r
            for r in _invocation_lifecycle_receipt_ledger_from_checkpoint(checkpoint).receipts
            if r.kind is kind
            and r.session_id == self.session_id
            and r.session_instance_id == self.session_instance_id
            and r.active_profile.interaction_id == self.interaction_id
            and r.active_profile.run_epoch == self.admitted_run_epoch
        ]
        return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True, slots=True)
class _FailedDeliveryProof:
    """A failed interaction cannot serve as a completed predecessor."""

    session_instance_id: str
    released_run_epoch: int
    failure_event_id: str


async def _published_failure(
    store: SessionStore,
    receipt: _InteractionTransitionReceipt,
    endpoint: ActiveInvocationExecutionProfile,
) -> Event | None:
    # Normal finalization installs the decision in the transition. Paired
    # publication carries the decision and session event directly instead.
    decision = receipt.terminal_decision
    if receipt.checkpoint_mutation is not None:
        if decision is not None or receipt.terminal_event is not None:
            return None
        decision = owed_decision_from_install_mutation(
            receipt.checkpoint_mutation, event=receipt.event, to_status=SessionStatus.FAILED
        )
    elif receipt.terminal_event is None:
        return None
    if (
        decision is None
        or decision.outcome is not InvocationTerminalOutcome.FAILED
        or decision.interaction_id != endpoint.interaction_id
        or decision.interaction_event_id != receipt.event.id
        or decision.model_recovery_id is not None
        or not invocation_terminal_decision_matches_active_profile(
            decision,
            session_id=endpoint.session_id,
            session_instance_id=receipt.session.instance_id,
            run_epoch=endpoint.run_epoch,
            interaction_id=endpoint.interaction_id,
            execution_profile_fingerprint=endpoint.profile.fingerprint,
        )
    ):
        return None
    records = await store.query_events(
        EventQuery(session_id=endpoint.session_id, event_id=decision.terminal_event_id, limit=2)
    )
    if len(records) != 1:
        return None
    event = records[0].event
    if (
        event.id == decision.terminal_event_id
        and event.session_id == endpoint.session_id
        and event.type is EventType.SESSION_FAILED
        and event.interaction_id is None
        and event.timestamp == decision.observed_at
        and (receipt.terminal_event is None or receipt.terminal_event == event)
    ):
        return event
    return None


@dataclass(frozen=True, slots=True)
class _FinalizationEvidence:
    generation: str
    event_id: str
    sequence: int
    receipt_digest: str


async def _published_finalization(
    store: SessionStore,
    receipt: _InteractionTransitionReceipt,
    release: _InvocationLifecycleCommandReceipt,
    sequence: int,
) -> _FinalizationEvidence | None:
    # Copy-back starts with a conditional marker write, still RUNNING. Only the
    # later session publication and release can prove the final outcome.
    if (
        receipt.schema_version != 5
        or receipt.from_statuses != (SessionStatus.RUNNING,)
        or not receipt.only_if_no_queued_messages
        or receipt.invocation_authority_state != "active"
        or receipt.terminal_event is not None
        or receipt.terminal_decision is not None
        or receipt.model_completion_stage_settlement is not None
    ):
        return None
    transition = _interaction_transition_spec_from_receipt(receipt)
    mutation = _prepare_queue_completion_checkpoint_mutation(
        transition.checkpoint_mutation, transition.to_status
    )
    if mutation is None:
        return None
    marker = mutation.operations[0].value
    endpoint = release.active_profile
    session = release.result_session
    if (
        marker["outcome"] != "completed"
        or marker.get("task_id") is not None
        or marker["environment_name"] != receipt.session.environment_name
        or marker["environment_name"] != session.environment_name
        or marker["execution_profile_fingerprint"] != endpoint.profile.fingerprint
    ):
        return None
    failed = session.status is SessionStatus.FAILED
    if failed:
        # A failure keeps the provisional event ID. Locate it within this turn,
        # then authenticate it against the native receipt and release command.
        boundary = await store.query_events(
            EventQuery(
                session_id=session.id,
                after_sequence=sequence,
                event_types=(*TERMINAL_EVIDENCE_EVENT_TYPES, *INTERACTION_LIFECYCLE_EVENT_TYPES),
                limit=2,
            )
        )
        if not boundary or boundary[0].event.type is not EventType.SESSION_FAILED:
            return None
        if len(boundary) > 1 and boundary[1].event.type not in (
            *TERMINAL_LIFECYCLE_EVENT_TYPES,
            EventType.INTERACTION_STARTED,
            EventType.INTERACTION_RESUMED,
        ):
            return None
        event_id = boundary[0].event.id
    else:
        event_id = invocation_terminal_event_id(
            outcome=InvocationTerminalOutcome.COMPLETED,
            session_id=session.id,
            session_instance_id=session.instance_id,
            run_epoch=endpoint.run_epoch,
            interaction_id=endpoint.interaction_id,
            source_id=receipt.event.id,
            event_kind="session",
        )
    rows = await store.query_events(EventQuery(session_id=session.id, event_id=event_id, limit=2))
    if len(rows) != 1 or rows[0].sequence <= sequence:
        return None
    event = rows[0].event
    if (
        event.id != event_id
        or event.session_id != session.id
        or event.interaction_id is not None
        or event.agent_name != session.agent_name
        or event.environment_name != session.environment_name
    ):
        return None
    if failed:
        if rows[0].sequence != boundary[0].sequence or _runtime_publication_event_digest(
            event
        ) != _runtime_publication_event_digest(boundary[0].event):
            return None
    elif (
        event.type is not EventType.SESSION_COMPLETED
        or event.timestamp != receipt.event.timestamp
        or "binding_finalize_error" in event.payload
    ):
        return None
    loader = getattr(store, "_load_historical_interaction_settlement_record", None)
    if not callable(loader):
        return None
    terminal = _load_invocation_terminal_event_receipt(
        await loader(session.id, event_id, terminal=True)
    )
    if (
        terminal.session_id != session.id
        or terminal.session_instance_id != session.instance_id
        or terminal.active_profile != endpoint
        or _runtime_publication_event_digest(terminal.event)
        != _runtime_publication_event_digest(event)
    ):
        return None
    # Only success can also release against the original RUNNING transition.
    for publication, settlement in ((event, None), (None, transition)):
        if failed and settlement is not None:
            return None
        command = ReleaseInvocationCommand(
            session_id=session.id,
            expected_session_instance_id=session.instance_id,
            expected_run_epoch=endpoint.run_epoch,
            expected_active_profile=endpoint,
            terminal_session_event=publication,
            settlement_transition=settlement,
        )
        if _invocation_lifecycle_command_sha256(command) == release.command_sha256:
            return _FinalizationEvidence(
                marker["binding_generation_id"], event_id, rows[0].sequence, terminal.record_digest
            )
    return None


@dataclass(frozen=True, slots=True)
class _TerminalEvidence:
    receipt: _InteractionTransitionReceipt
    release: _InvocationLifecycleCommandReceipt
    failure: Event | None
    finalization: _FinalizationEvidence | None
    chain: tuple[tuple[str, ...], list[str]] | None

    def finalization_clear(self, session: Session, checkpoint: dict[str, Any] | None) -> bool:
        if self.finalization is None:
            return True
        marker = pending_completion_finalization_from_checkpoint(checkpoint)
        decision = invocation_terminal_decision_from_checkpoint(checkpoint)
        if session.run_epoch == self.release.result_session.run_epoch:
            return marker is None and decision is None
        # A later turn may have its own pending publication.
        if marker is not None and marker["binding_generation_id"] == self.finalization.generation:
            return False
        return decision is None or (
            decision.run_epoch > self.release.result_session.run_epoch
            and decision.profile_interaction_id != self.release.active_profile.interaction_id
        )


async def _terminal_evidence(
    app: CayuApp,
    session: Session,
    checkpoint: dict[str, Any] | None,
    original: ActiveInvocationExecutionProfile,
) -> _TerminalEvidence | None:
    store = app._runtime_session_store
    if session.run_epoch <= original.run_epoch:
        return None
    records = await store.query_events(
        EventQuery(
            session_id=session.id,
            interaction_id=original.interaction_id,
            event_types=tuple(INTERACTION_TERMINAL_EVENT_TYPES),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=2,
        )
    )
    if len(records) != 1:
        return None
    event = records[0].event
    if event.session_id != session.id or event.interaction_id != original.interaction_id:
        return None
    if event.type is EventType.INTERACTION_COMPLETED:
        status = SessionStatus.COMPLETED
    elif event.type is EventType.INTERACTION_FAILED:
        status = SessionStatus.FAILED
    else:
        return None
    if event.payload.get("status") != status.value:
        return None
    loader = getattr(store, "_load_historical_interaction_settlement_receipt", None)
    if not callable(loader):
        return None
    receipt = await loader(
        session.id,
        expected_session_instance_id=session.instance_id,
        expected_event=event,
        expected_profile=original.profile,
    )
    if receipt is None:
        return None
    endpoint = receipt.invocation_active_profile
    if (
        endpoint is None
        or endpoint.session_id != session.id
        or endpoint.interaction_id != original.interaction_id
        or endpoint.profile != original.profile
        or receipt.session.id != session.id
        or receipt.session.instance_id != session.instance_id
        or receipt.invocation_session_instance_id != session.instance_id
        or receipt.recovery_claim_id is not None
        or receipt.invocation_authority_state not in {None, "active"}
        or not receipt.status_changed
        or receipt.session.status is not receipt.to_status
        or receipt.session.run_epoch != endpoint.run_epoch
        or receipt.event != event
    ):
        return None
    finalizing = status is SessionStatus.COMPLETED and receipt.to_status is SessionStatus.RUNNING
    if not finalizing and receipt.to_status is not status:
        return None
    statuses = (SessionStatus.COMPLETED, SessionStatus.FAILED) if finalizing else (status,)
    for expected in statuses:
        release = _historical_terminal_release_receipt_from_state(
            session,
            checkpoint,
            session_id=session.id,
            session_instance_id=session.instance_id,
            active_profile=endpoint,
            status=expected,
        )
        if release is not None:
            break
    else:
        return None
    failure = None
    finalization = None
    if finalizing:
        finalization = await _published_finalization(store, receipt, release, records[0].sequence)
        if finalization is None:
            return None
    elif status is SessionStatus.FAILED:
        failure = await _published_failure(store, receipt, endpoint)
        if failure is None:
            return None
    elif (
        receipt.terminal_event is not None
        and receipt.terminal_event.type is not EventType.SESSION_COMPLETED
    ):
        return None
    chain = None
    # Direct failures settle the task without authorizing another delivery.
    # Only an exact zero rules out tool starts on a direct completion.
    starts = event.payload.get("tool_call_count")
    if endpoint != original or (
        release.result_session.status is SessionStatus.COMPLETED
        and (type(starts) is not int or starts != 0)
    ):
        from cayu.runtime._answered_delivery import _answered_chain

        chain = await _answered_chain(app, session, checkpoint, original, endpoint, event)
    evidence = _TerminalEvidence(receipt, release, failure, finalization, chain)
    return evidence if evidence.finalization_clear(session, checkpoint) else None


async def _probe_original_interaction_outcome(
    app: CayuApp,
    *,
    session: Session,
    checkpoint: dict[str, Any] | None,
    active_profile: ActiveInvocationExecutionProfile,
    recheck_snapshot: Callable[[], Awaitable[tuple[Session, dict[str, Any] | None] | None]],
) -> _CompletedDeliveryProof | _FailedDeliveryProof | None:
    """Recheck both the admission authority and its exact retained terminal evidence."""

    async def read(current: Session, state: dict[str, Any] | None) -> _TerminalEvidence | None:
        async with _runtime_owned_store_access():
            try:
                return await _terminal_evidence(app, current, state, active_profile)
            except (LookupError, RuntimeError, TypeError, ValueError):
                return None

    evidence = await read(session, checkpoint)
    if evidence is None:
        return None
    receipt, release = evidence.receipt, evidence.release
    rechecked = await recheck_snapshot()
    if rechecked is None:
        return None
    current, state = rechecked
    if (
        current.id != session.id
        or current.instance_id != session.instance_id
        or current.run_epoch < release.result_session.run_epoch
    ):
        return None
    if evidence != await read(current, state):
        return None

    # Both scans use runtime-owned access. Reauthorize after the last store read,
    # even when the original interaction ended without a pause.
    refreshed = await recheck_snapshot()
    if refreshed is None:
        return None
    final_session, final_checkpoint = refreshed
    endpoint = release.active_profile
    try:
        if not evidence.finalization_clear(final_session, final_checkpoint):
            return None
        if evidence.chain is not None:
            from cayu.runtime._answered_delivery import _answered_lineage

            retained = _answered_lineage(final_session, final_checkpoint, active_profile, endpoint)
            if (
                final_session.tool_capability_ceiling != session.tool_capability_ceiling
                or tuple(r.record_sha256 for r in retained) != evidence.chain[0]
            ):
                return None
        final_release = _historical_terminal_release_receipt_from_state(
            final_session,
            final_checkpoint,
            session_id=session.id,
            session_instance_id=session.instance_id,
            active_profile=endpoint,
            status=release.result_session.status,
        )
    except (LookupError, RuntimeError, TypeError, ValueError):
        return None
    if final_release != release:
        return None
    if release.result_session.status is SessionStatus.FAILED:
        return _FailedDeliveryProof(
            session.instance_id,
            release.result_session.run_epoch,
            evidence.finalization.event_id if evidence.finalization else receipt.event.id,
        )
    return _CompletedDeliveryProof(
        session_id=session.id,
        session_instance_id=session.instance_id,
        interaction_id=active_profile.interaction_id,
        admitted_run_epoch=active_profile.run_epoch,
        released_run_epoch=release.result_session.run_epoch,
        completion_event_id=receipt.event.id,
    )


async def _probe_original_interaction_completion(
    app: CayuApp,
    *,
    session: Session,
    checkpoint: dict[str, Any] | None,
    active_profile: ActiveInvocationExecutionProfile,
    recheck_snapshot: Callable[[], Awaitable[tuple[Session, dict[str, Any] | None] | None]],
) -> _CompletedDeliveryProof | None:
    """Only completion can authorize enrollment or a subsequent delivery."""
    outcome = await _probe_original_interaction_outcome(
        app,
        session=session,
        checkpoint=checkpoint,
        active_profile=active_profile,
        recheck_snapshot=recheck_snapshot,
    )
    return outcome if isinstance(outcome, _CompletedDeliveryProof) else None
