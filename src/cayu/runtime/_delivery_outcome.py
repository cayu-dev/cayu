"""Private shared read-only completion evidence reader for managed deliveries.

Proves only that one exact originally admitted interaction completed and
released either directly or after authenticated action closures.
Returns ``None`` whenever positive proof is missing, pruned, or changed, and
grants no execution, recovery, or task authority.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.events import EventType
from cayu.resource_access import _runtime_owned_store_access
from cayu.sessions._execution_profile_checkpoint import ActiveInvocationExecutionProfile
from cayu.sessions._invocation_lifecycle import (
    InvocationLifecycleCommandKind,
    _historical_completed_release_from_state,
    _invocation_lifecycle_receipt_ledger_from_checkpoint,
    _InvocationLifecycleCommandReceipt,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.records import Session, SessionStatus

if TYPE_CHECKING:
    from cayu.applications import CayuApp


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


async def _probe_original_interaction_completion(
    app: CayuApp,
    *,
    session: Session,
    checkpoint: dict[str, Any] | None,
    active_profile: ActiveInvocationExecutionProfile,
    recheck_snapshot: Callable[[], Awaitable[tuple[Session, dict[str, Any] | None] | None]],
) -> _CompletedDeliveryProof | None:
    """Return exact content-free original-turn completion proof or ``None``."""
    try:
        release = _historical_completed_release_from_state(
            session,
            checkpoint,
            session_id=session.id,
            session_instance_id=session.instance_id,
            active_profile=active_profile,
        )
    except (RuntimeError, SessionRunFenced, TypeError, ValueError):
        return None
    # A normal answer needs an interrupted release, a rebind and a final release.
    if release is None and session.run_epoch < active_profile.run_epoch + 3:
        return None

    store = app._runtime_session_store
    async with _runtime_owned_store_access():
        try:
            records = await store.query_events(
                EventQuery(
                    session_id=session.id,
                    interaction_id=active_profile.interaction_id,
                    event_type=EventType.INTERACTION_COMPLETED,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=2,
                )
            )
        except NotImplementedError:
            return None
        if len(records) != 1:
            return None
        completion_event = records[0].event
        if (
            completion_event.session_id != session.id
            or completion_event.interaction_id != active_profile.interaction_id
            or completion_event.type is not EventType.INTERACTION_COMPLETED
        ):
            return None
        loader = getattr(store, "_load_historical_interaction_settlement_receipt", None)
        if not callable(loader):
            return None
        try:
            receipt = await loader(
                session.id,
                expected_session_instance_id=session.instance_id,
                expected_event=completion_event,
                expected_profile=active_profile.profile,
            )
        except (KeyError, NotImplementedError, RuntimeError, SessionRunFenced, ValueError):
            return None

    endpoint = receipt.invocation_active_profile
    if (
        endpoint is None
        or receipt.recovery_claim_id is not None
        or (release is not None and endpoint != active_profile)
        or receipt.invocation_authority_state not in {None, "active"}
        or not receipt.status_changed
        or receipt.to_status is not SessionStatus.COMPLETED
        or receipt.session.status is not SessionStatus.COMPLETED
        or receipt.session.run_epoch != endpoint.run_epoch
        or receipt.event != completion_event
        or (
            receipt.terminal_event is not None
            and receipt.terminal_event.type is not EventType.SESSION_COMPLETED
        )
    ):
        return None

    chain = None
    # The authenticated completion counts starts, including calls without an effect journal.
    # A tool-free direct turn needs only the original admission and release checks.
    starts = completion_event.payload.get("tool_call_count")
    if release is None or type(starts) is not int or starts != 0:
        from cayu.runtime._answered_delivery import _answered_chain, _answered_lineage

        try:
            release = _historical_completed_release_from_state(
                session,
                checkpoint,
                session_id=session.id,
                session_instance_id=session.instance_id,
                active_profile=endpoint,
            )
            if release is None:
                return None
            async with _runtime_owned_store_access():
                chain = await _answered_chain(
                    app, session, checkpoint, active_profile, endpoint, completion_event
                )
        except (LookupError, RuntimeError, TypeError, ValueError):
            return None

    rechecked = await recheck_snapshot()
    if rechecked is None:
        return None
    final_session, final_checkpoint = rechecked
    if (
        final_session.id != session.id
        or final_session.instance_id != session.instance_id
        or final_session.run_epoch < release.session.run_epoch
    ):
        return None
    try:
        if chain is not None:
            async with _runtime_owned_store_access():
                confirmed = await loader(
                    session.id,
                    expected_session_instance_id=session.instance_id,
                    expected_event=completion_event,
                    expected_profile=active_profile.profile,
                )
                if confirmed != receipt or chain != await _answered_chain(
                    app, final_session, final_checkpoint, active_profile, endpoint, completion_event
                ):
                    return None
    except (LookupError, RuntimeError, TypeError, ValueError):
        return None

    # The second scan uses runtime-owned access. Reauthorize after its last await.
    if chain is not None:
        refreshed = await recheck_snapshot()
        if refreshed is None:
            return None
        final_session, final_checkpoint = refreshed
    try:
        if chain is not None:
            retained = _answered_lineage(final_session, final_checkpoint, active_profile, endpoint)
            if (
                final_session.tool_capability_ceiling != session.tool_capability_ceiling
                or tuple(r.record_sha256 for r in retained) != chain[0]
            ):
                return None
        final_release = _historical_completed_release_from_state(
            final_session,
            final_checkpoint,
            session_id=session.id,
            session_instance_id=session.instance_id,
            active_profile=endpoint,
        )
    except (LookupError, RuntimeError, TypeError, ValueError):
        return None
    if final_release != release:
        return None

    return _CompletedDeliveryProof(
        session_id=session.id,
        session_instance_id=session.instance_id,
        interaction_id=active_profile.interaction_id,
        admitted_run_epoch=active_profile.run_epoch,
        released_run_epoch=release.session.run_epoch,
        completion_event_id=completion_event.id,
    )
