from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from itertools import islice
from uuid import uuid4

from cayu._event_schema import event_payload_policy
from cayu.budgets.base import BudgetStore
from cayu.budgets.pricing import _interrupted_attempt
from cayu.events import (
    Event,
    EventType,
    copy_event,
    event_with_durable_sequence,
    event_with_runtime_envelope_authority,
    validate_event_envelope,
)
from cayu.observability.events import (
    EventSink,
    InMemoryEventSink,
    _emit_in_memory_delivery,
    _EventSinkDelivery,
)
from cayu.observability.timing import RuntimeTimingConfig, RuntimeTimingSink
from cayu.releases import ReleaseIdentity
from cayu.runtime._event_projection import (
    prepare_budget_settlement_event_template,
    prepare_new_runtime_event,
    project_persisted_runtime_event,
    public_event_envelope_alias,
)
from cayu.runtime._phase_timing import RuntimeTimingRecorder, observe_timing_event, phase_scope
from cayu.runtime.public_authority import PublicAuthorityAliasCodec
from cayu.sessions._invocation_scope import (
    _mark_session_invocation_terminal_event,
    attribute_event_to_current_interaction,
    attribute_events_to_current_interaction,
)
from cayu.sessions.event_delivery import (
    PERSISTED_EVENT_SIDE_EFFECT_MAX_ATTEMPTS as _PERSISTED_SIDE_EFFECT_MAX_ATTEMPTS,
)
from cayu.sessions.event_delivery import (
    PersistedEventSideEffectClaim,
    PersistedEventSideEffectClaimLost,
    PersistedEventSideEffectDelivery,
    PersistedEventSideEffectStatus,
    _copy_pending_first_event_delivery,
    portable_persisted_event_side_effect_error,
)
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.execution import note_execution_progress
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore
from cayu.vaults.redaction import SecretRedactor

_PERSISTED_SIDE_EFFECT_RETRY_DELAY_SECONDS = 30.0
_MAX_AGGREGATED_FAILURES = 16
_MAX_EXCEPTION_NOTES = 16
_PERSISTED_SIDE_EFFECT_RECOVERY_CLAIM_TIMEOUT_SECONDS = 1.0
_RECOVERY_TIMEOUT_MEMORY_TTL_SECONDS = 3600.0
_RECOVERY_TIMEOUT_MEMORY_LIMIT = 4096
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _SideEffectRecoverySummary:
    recovered: int = 0
    pending: int = 0
    skipped: int = 0
    claim_timeouts: int = 0
    needs_attention: bool = False


@dataclass(frozen=True, slots=True)
class _PreparedRuntimeEvent:
    owner: object
    event: Event


def _reconcile_exact_persisted_event(
    expected: Event,
    records: list[EventRecord],
    *,
    conflict_message: str,
) -> Event | None:
    """Return one exact durable event, fail closed on reused identity."""

    if not records:
        return None
    persisted = records[0].event
    if len(records) != 1 or persisted != expected:
        raise RuntimeError(conflict_message)
    return copy_event(persisted)


class RuntimeEventWriter:
    """Persist runtime events and fan them out to configured sinks."""

    def __init__(
        self,
        *,
        session_store: SessionStore,
        budget_store: BudgetStore,
        event_sinks: Iterable[EventSink],
        secret_redactor: SecretRedactor | None = None,
        public_authority_alias_codec: PublicAuthorityAliasCodec | None = None,
        continue_foreground_parent: Callable[[PersistedEventSideEffectClaim], Awaitable[bool]]
        | None = None,
        runtime_timing: RuntimeTimingConfig | None = None,
        timing_sinks: Iterable[RuntimeTimingSink] = (),
        release_identity: ReleaseIdentity | None = None,
    ) -> None:
        if secret_redactor is not None and not isinstance(secret_redactor, SecretRedactor):
            raise TypeError("secret_redactor must be a SecretRedactor.")
        if public_authority_alias_codec is not None and not isinstance(
            public_authority_alias_codec,
            PublicAuthorityAliasCodec,
        ):
            raise TypeError("public_authority_alias_codec must be a PublicAuthorityAliasCodec.")
        self._session_store = session_store
        self._budget_store = budget_store
        self._event_sinks = tuple(event_sinks)
        self._internal_event_sinks: tuple[tuple[EventSink, int], ...] = ()
        self._secret_redactor = secret_redactor or SecretRedactor()
        store_alias_codec = session_store.public_authority_alias_codec
        if (
            public_authority_alias_codec is not None
            and public_authority_alias_codec != store_alias_codec
        ):
            raise ValueError(
                "session_store and RuntimeEventWriter must use the same public "
                "authority alias keyring."
            )
        self._public_authority_alias_codec = store_alias_codec
        self._prepared_event_owner = object()
        self._continue_foreground_parent = continue_foreground_parent
        self._release_identity = release_identity
        self._recovery_after_sequence: int | None = None
        self._recovery_sweep_watermark: int | None = None
        # At most one bounded batch of identities; no event payloads or errors.
        self._recovery_claim_timeouts: dict[tuple[str, str], float] = {}
        self.timing = RuntimeTimingRecorder(
            config=runtime_timing,
            sinks=(
                *(
                    sink
                    for sink in self._event_sinks
                    if (
                        sink._accepts_runtime_timing()
                        if isinstance(sink, EventSink)
                        else callable(getattr(sink, "emit_timing", None))
                    )
                ),
                *timing_sinks,
            ),
            redactor=self._secret_redactor,
            codec=self._public_authority_alias_codec,
        )
        if self._secret_redactor.has_values and (
            self._public_authority_alias_codec is None
            or not session_store.supports_public_authority_aliases
        ):
            raise ValueError(
                "A secret-redacting RuntimeEventWriter requires a durable indexed "
                "public-authority alias store and codec before publication."
            )

    @property
    def release_identity(self) -> ReleaseIdentity | None:
        """The Release this process records on the events that begin its work."""

        return self._release_identity

    async def emit(self, event: Event) -> Event:
        prepared = self._prepare_for_append(event)
        return await self._emit_prepared(prepared)

    async def emit_cooperatively(
        self,
        event: Event,
        *,
        estimated_bytes: int,
        scheduler: Callable[[int, Callable[[], object]], Awaitable[object]],
        persisted_observer: Callable[[Event], None] | None = None,
    ) -> Event:
        """Schedule preparation while retaining the writer-owned append boundary."""

        if not callable(scheduler):
            raise TypeError("Runtime event preparation scheduler must be callable.")
        prepared = await scheduler(estimated_bytes, lambda: self._prepare_for_append(event))
        if (
            type(prepared) is not _PreparedRuntimeEvent
            or prepared.owner is not self._prepared_event_owner
        ):
            raise RuntimeError("Runtime event preparation scheduler lost writer authority.")
        return await self._emit_prepared(prepared, persisted_observer=persisted_observer)

    def _prepare_for_append(self, event: Event) -> _PreparedRuntimeEvent:
        prepared = self.prepare(attribute_event_to_current_interaction(event))
        return _PreparedRuntimeEvent(self._prepared_event_owner, prepared)

    async def _emit_prepared(
        self,
        prepared: _PreparedRuntimeEvent,
        *,
        persisted_observer: Callable[[Event], None] | None = None,
    ) -> Event:
        """Append only a writer-owned prepared event token."""

        if (
            type(prepared) is not _PreparedRuntimeEvent
            or prepared.owner is not self._prepared_event_owner
        ):
            raise TypeError("Prepared runtime event authority is invalid.")
        event = prepared.event
        if event.type == EventType.TOOL_CALL_STARTED:
            phase = "started_persistence"
        elif event.type in {
            EventType.TOOL_CALL_COMPLETED,
            EventType.TOOL_CALL_FAILED,
            EventType.TOOL_CALL_BLOCKED,
        }:
            phase = "publication"
        else:
            phase = None
        # A tool lifecycle append and its durable side-effect delivery are one
        # publication step; other runtime events stay in their caller's phase.
        with (
            nullcontext()
            if phase is None
            else phase_scope(phase, call_id=event.payload.get("tool_call_id"))
        ):
            if self._appends_and_claims_atomically():
                # One transaction appends the event and claims its new handoff.
                # The writer names the claim, so a commit whose result never
                # arrives, or an observer that fails before delivery starts,
                # does not leave the handoff leased to nobody.
                claim_id = str(uuid4())
                try:
                    claim = await self._session_store.append_event_and_claim_side_effect(
                        event.session_id,
                        event,
                        claim_id=claim_id,
                    )
                    self._observe_persisted_event(event, persisted_observer)
                except BaseException:
                    await self._release_unreturned_claim(event, claim_id)
                    raise
            else:
                await self._session_store.append_event(event.session_id, event)
                self._observe_persisted_event(event, persisted_observer)
                claim = await self._session_store.claim_persisted_event_side_effect(
                    session_id=event.session_id,
                    event_id=event.id,
                )
            if claim is None:
                sequence = await self._handle_unclaimed_persisted_side_effect(event)
                return event_with_durable_sequence(event, sequence)
            delivered_event, _ = await self._deliver_persisted_side_effect_claim(claim)
            return delivered_event

    async def _release_unreturned_claim(self, event: Event, claim_id: str) -> None:
        """Return a committed but unreturned claim to recovery without spending an attempt.

        Best effort: if the release fails too, recovery takes the handoff when
        its lease expires, as after a crash.
        """

        try:
            delivery = await self._session_store.get_persisted_event_side_effect_delivery(
                session_id=event.session_id,
                event_id=event.id,
            )
            if (
                delivery is None
                or delivery.status is not PersistedEventSideEffectStatus.LEASED
                or delivery.claim_id != claim_id
                or delivery.lease_expires_at is None
            ):
                return
            await self._session_store.defer_persisted_event_side_effect(
                PersistedEventSideEffectClaim(
                    session_id=delivery.session_id,
                    event_id=delivery.event_id,
                    event_sequence=delivery.event_sequence,
                    event=event,
                    attempt=delivery.attempts,
                    claim_id=claim_id,
                    lease_expires_at=delivery.lease_expires_at,
                )
            )
        except Exception as exc:
            logger.warning(
                "Could not release an unreturned event side-effect claim; recovery "
                "takes it when its lease expires: error_type=%s",
                _object_type_name(exc),
            )

    def _appends_and_claims_atomically(self) -> bool:
        checker = getattr(
            self._session_store, "_supports_atomic_event_side_effect_claim_protocol", None
        )
        return callable(checker) and checker() is True

    def _observe_persisted_event(
        self,
        event: Event,
        persisted_observer: Callable[[Event], None] | None,
    ) -> None:
        note_execution_progress(event)
        observe_timing_event(event)
        if persisted_observer is not None:
            persisted_observer(event)
        self._retain_terminal_event_authority(event)

    async def persist(self, event: Event) -> Event:
        """Commit an event to the durable side-effect handoff without delivering it.

        This is reserved for failure evidence that must become durable before
        caller cancellation is redelivered. The store atomically creates the
        pending side-effect record, so normal recovery retains ownership of
        budget and sink delivery.
        """

        event = self.prepare(attribute_event_to_current_interaction(event))
        await self._session_store.append_event(event.session_id, event)
        self._retain_terminal_event_authority(event)
        return event.model_copy(deep=True)

    async def persist_exact_replay(self, event: Event) -> Event:
        """Persist one stable event or verify its exact acknowledgement-loss replay."""

        prepared = self.prepare(event)
        try:
            await self._session_store.append_event(prepared.session_id, prepared)
        except Exception as append_error:
            try:
                records = await self._session_store.query_events(
                    EventQuery(
                        session_id=prepared.session_id,
                        event_id=prepared.id,
                        limit=1,
                    )
                )
            except Exception as verification_error:
                append_error.add_note(
                    "Exact event replay verification also failed: "
                    f"{type(verification_error).__name__}: {verification_error}"
                )
                raise append_error from verification_error
            if len(records) != 1 or records[0].event != prepared:
                raise append_error
        self._retain_terminal_event_authority(prepared)
        return prepared.model_copy(deep=True)

    async def is_persisted(self, event: Event) -> bool:
        """Return whether this event identity reached the durable event handoff."""

        records = await self._session_store.query_events(
            EventQuery(session_id=event.session_id, event_id=event.id, limit=1)
        )
        return any(record.event.id == event.id for record in records)

    async def is_exact_persisted(self, event: Event) -> bool:
        """Return whether one exact prepared event reached the durable handoff."""

        records = await self._session_store.query_events(
            EventQuery(session_id=event.session_id, event_id=event.id, limit=2)
        )
        return (
            _reconcile_exact_persisted_event(
                event,
                records,
                conflict_message="Persisted event identity conflicts with exact readback.",
            )
            is not None
        )

    async def emit_many(self, session_id: str, events: list[Event]) -> list[Event]:
        """Persist and fan out a defensive copy of one event batch.

        Batch events use the same durable budget and sink handoff as ``emit``.
        This matters for store-atomic publications that include cost-bearing
        events, such as explicit compaction recovery.
        """
        copied_events = await self.persist_many(session_id, events)
        return await self.fan_out_persisted(copied_events)

    async def reserve_workflow_step_started(
        self,
        event: Event,
        *,
        workflow_name: str,
        attempt_id: str,
    ) -> bool:
        """Atomically fence and publish one workflow step reservation."""

        prepared = self.prepare(attribute_event_to_current_interaction(event))
        reserved = await self._session_store.append_workflow_step_started(
            prepared.session_id,
            prepared,
            workflow_name=workflow_name,
            attempt_id=attempt_id,
        )
        if not reserved:
            return False
        await self.fan_out_persisted([prepared])
        return True

    async def persist_many(self, session_id: str, events: list[Event]) -> list[Event]:
        """Persist a defensive event batch without delivering its side effects.

        Callers that must distinguish a failed durable append from failed
        post-commit delivery can persist first and then call
        :meth:`fan_out_persisted`. The store-owned side-effect handoff keeps a
        committed batch recoverable if fan-out is interrupted or fails.
        """
        if type(events) is not list:
            raise TypeError("Runtime events must be a list.")
        copied_events: list[Event] = []
        for event in attribute_events_to_current_interaction(events):
            if type(event) is not Event:
                raise TypeError("Runtime events must be Event instances.")
            if event.session_id != session_id:
                raise ValueError("Event session_id does not match target session.")
            copied_events.append(self.prepare(event))

        await self._session_store.append_events(session_id, copied_events)
        for event in copied_events:
            self._retain_terminal_event_authority(event)
        return copied_events

    @staticmethod
    def _retain_terminal_event_authority(event: Event) -> None:
        if event.type in {
            EventType.SESSION_COMPLETED,
            EventType.SESSION_FAILED,
            EventType.SESSION_INTERRUPTED,
        }:
            _mark_session_invocation_terminal_event(event)

    async def fan_out_atomically_persisted(
        self,
        events: list[Event],
        *,
        persisted_observer: Callable[[Event], None] | None = None,
    ) -> list[Event]:
        """Observe and fan out prepared events a store publication just committed.

        For events this writer prepared and the caller published with other
        durable state in one store write: they are observed as ``emit``
        observes an append, then their handoffs are delivered.
        """

        for event in events:
            self._observe_persisted_event(event, persisted_observer)
        return await self.fan_out_persisted(events)

    async def emit_exact_replay(self, event: Event) -> Event:
        """Emit one event with a stable ID, accepting its exact earlier persistence."""

        persisted = await self.persist_exact_replay(event)
        return (await self.fan_out_persisted([persisted]))[0]

    async def fan_out_persisted(self, events: list[Event]) -> list[Event]:
        """Apply budget/sink side effects after a store-owned atomic publication."""

        if type(events) is not list:
            raise TypeError("Runtime events must be a list.")
        copied_events: list[Event] = []
        for event in events:
            if type(event) is not Event:
                raise TypeError("Runtime events must be Event instances.")
            # This method accepts only already-persisted records. Reapplying
            # new-write authority validation here would strand imported legacy
            # rows and lose generated-ID provenance after deserialization.
            copied = copy_event(event)
            claim = await self._session_store.claim_persisted_event_side_effect(
                session_id=copied.session_id,
                event_id=copied.id,
            )
            if claim is None:
                sequence = await self._handle_unclaimed_persisted_side_effect(copied)
                delivered_event = event_with_durable_sequence(copied, sequence)
            else:
                delivered_event, _ = await self._deliver_persisted_side_effect_claim(claim)
            copied_events.append(delivered_event)
        return copied_events

    async def fan_out_first_persisted(self, expected: PersistedEventSideEffectDelivery) -> None:
        """Deliver only an atomically claimed exact first attempt, never a retry."""
        expected = _copy_pending_first_event_delivery(expected)
        claim = await self._session_store.claim_first_persisted_event_side_effect(expected)
        if claim is None:
            return
        if (
            type(claim) is not PersistedEventSideEffectClaim
            or claim.session_id != expected.session_id
            or claim.event_id != expected.event_id
            or type(claim.event_sequence) is not int
            or claim.event_sequence != expected.event_sequence
            or type(claim.attempt) is not int
            or claim.attempt != 1
            or type(claim.event) is not Event
            or claim.event.session_id != expected.session_id
            or claim.event.id != expected.event_id
        ):
            raise RuntimeError("First event delivery returned conflicting claim authority.")
        await self._deliver_persisted_side_effect_claim(claim)

    async def recover_persisted_side_effects(
        self, *, limit: int = 100, finish_slow_claims: bool = False
    ) -> list[Event]:
        """Deliver a bounded batch of committed event side effects after a crash.

        A claim that takes longer than a second gives way to the other events. With
        ``finish_slow_claims`` it is made again after them, for as long as the store itself
        allows, and any error of the store, its own timeout too, ends the sweep and reaches
        the caller. What wasn't claimed by then stays claimable. Without it a later sweep
        retries.
        """

        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000.")
        after_sequence = self._recovery_after_sequence
        watermark = self._recovery_sweep_watermark
        candidates = await self._session_store.list_persisted_event_side_effect_deliveries(
            statuses={
                PersistedEventSideEffectStatus.PENDING,
                PersistedEventSideEffectStatus.FAILED,
                PersistedEventSideEffectStatus.LEASED,
            },
            claimable_only=True,
            after_sequence=after_sequence,
            limit=limit,
        )
        # Only a full page can continue a sweep and needs a fixed boundary.
        if watermark is None and len(candidates) == limit:
            heads = await self._session_store.query_event_heads(
                EventQuery(order_by=EventOrder.SEQUENCE_DESC, limit=1)
            )
            watermark = heads[0].sequence if heads else 0
        # Advance even past deferred or contended candidates. A fixed sweep
        # boundary ensures continuous arrivals cannot postpone earlier retries.
        if (
            len(candidates) < limit
            or watermark is None
            or candidates[-1].event_sequence >= watermark
        ):
            self._recovery_after_sequence = None
            self._recovery_sweep_watermark = None
        else:
            self._recovery_after_sequence = candidates[-1].event_sequence
            self._recovery_sweep_watermark = watermark
        recovered: list[Event] = []
        summaries: dict[str, _SideEffectRecoverySummary] = {}
        now = asyncio.get_running_loop().time()
        for identity, timed_out_at in tuple(self._recovery_claim_timeouts.items()):
            if now - timed_out_at >= _RECOVERY_TIMEOUT_MEMORY_TTL_SECONDS:
                self._recovery_claim_timeouts.pop(identity, None)
        # A claim that was too slow is added again at the end, without this limit.
        attempts: list[tuple[PersistedEventSideEffectDelivery, float | None]] = [
            (candidate, _PERSISTED_SIDE_EFFECT_RECOVERY_CLAIM_TIMEOUT_SECONDS)
            for candidate in candidates
        ]
        for candidate, claim_limit in attempts:
            identity = (candidate.session_id, candidate.event_id)
            summary = summaries.setdefault(candidate.session_id, _SideEffectRecoverySummary())
            claim_timeout = asyncio.timeout(claim_limit)
            try:
                async with claim_timeout:
                    claim = await self._session_store.claim_persisted_event_side_effect(
                        session_id=candidate.session_id,
                        event_id=candidate.event_id,
                    )
            except Exception as exc:
                if not isinstance(exc, TimeoutError) or (
                    finish_slow_claims and not claim_timeout.expired()
                ):
                    # The store's own error, or its own time limit: it ends the sweep.
                    summary.pending += claim_limit is not None
                    summary.needs_attention = True
                    self._log_recovery_batches(summaries)
                    raise
                summary.pending += 1
                summary.claim_timeouts += 1
                if finish_slow_claims:
                    attempts.append((candidate, None))
                    continue
                summary.needs_attention |= identity in self._recovery_claim_timeouts
                self._recovery_claim_timeouts.pop(identity, None)
                self._recovery_claim_timeouts[identity] = asyncio.get_running_loop().time()
                while len(self._recovery_claim_timeouts) > _RECOVERY_TIMEOUT_MEMORY_LIMIT:
                    self._recovery_claim_timeouts.pop(next(iter(self._recovery_claim_timeouts)))
                continue
            if claim_limit is None:
                summary.pending -= 1
            if claim is None:
                # Another worker may have claimed or delivered this candidate.
                summary.skipped += 1
                continue
            self._recovery_claim_timeouts.pop(identity, None)
            try:
                _, delivered = await self._deliver_persisted_side_effect_claim(claim)
            except Exception as exc:
                summary.pending += 1
                summary.needs_attention = True
                public = project_persisted_runtime_event(
                    claim.event,
                    sequence=claim.event_sequence,
                    redactor=self._secret_redactor,
                    public_authority_alias_codec=self._public_authority_alias_codec,
                )
                logger.error(
                    "Persisted event side-effect recovery failed: "
                    "session_id=%s event_id=%s event_type=%s error_type=%s",
                    public.session_id,
                    public.id,
                    public.type,
                    _object_type_name(exc),
                )
                continue
            if delivered:
                summary.recovered += 1
                recovered.append(
                    project_persisted_runtime_event(
                        claim.event,
                        sequence=claim.event_sequence,
                        redactor=self._secret_redactor,
                        public_authority_alias_codec=self._public_authority_alias_codec,
                    )
                )
            else:
                summary.pending += 1
                summary.needs_attention |= candidate.status is PersistedEventSideEffectStatus.FAILED
        self._log_recovery_batches(summaries)
        return recovered

    def _log_recovery_batches(self, summaries: dict[str, _SideEffectRecoverySummary]) -> None:
        for session_id, summary in summaries.items():
            public_session_id = session_id
            if self._secret_redactor.redact_text(session_id) != session_id:
                assert self._public_authority_alias_codec is not None
                public_session_id = public_event_envelope_alias(
                    session_id,
                    field_name="session_id",
                    codec=self._public_authority_alias_codec,
                )
            logger.log(
                logging.WARNING if summary.needs_attention else logging.INFO,
                "Persisted event side-effect recovery batch: "
                "session_id=%s recovered=%d pending=%d skipped=%d claim_timeouts=%d%s",
                public_session_id.encode("unicode_escape").decode("ascii"),
                summary.recovered,
                summary.pending,
                summary.skipped,
                summary.claim_timeouts,
                "; inspect event-side-effect health" if summary.needs_attention else "",
            )

    async def _deliver_persisted_side_effect_claim(
        self,
        claim: PersistedEventSideEffectClaim,
    ) -> tuple[Event, bool]:
        try:
            # Accounting and durable claim ownership intentionally use the
            # original record. Legacy exposure is projected only after these
            # private authority decisions have completed.
            private_event = claim.event.model_copy(deep=True)
            await self._forward_budget_event_if_required(private_event)
            if (
                self._continue_foreground_parent is not None
                and private_event.type
                in {
                    EventType.SESSION_COMPLETED,
                    EventType.SESSION_FAILED,
                    EventType.SESSION_INTERRUPTED,
                }
                and not await self._continue_foreground_parent(claim)
            ):
                await self._session_store.defer_persisted_event_side_effect(claim)
                return event_with_durable_sequence(private_event, claim.event_sequence), False
            public_event = project_persisted_runtime_event(
                private_event,
                sequence=claim.event_sequence,
                redactor=self._secret_redactor,
                public_authority_alias_codec=self._public_authority_alias_codec,
            )
            delivery = _EventSinkDelivery(
                event=public_event,
                event_sequence=claim.event_sequence,
                private_session_id=claim.session_id,
                private_event_id=claim.event_id,
                private_interaction_id=private_event.interaction_id,
                private_tool_call_id=_private_payload_string(private_event, "tool_call_id"),
                private_parent_session_id=_private_payload_string(
                    private_event, "parent_session_id"
                ),
                private_model_attempt_id=_private_payload_string(private_event, "model_attempt_id"),
                private_auxiliary_tool_call_id=_private_payload_string(
                    private_event, "auxiliary_inference", "tool_call_id"
                ),
            )
        except Exception as exc:
            try:
                await self._mark_claim_failed(
                    claim,
                    error=_exception_summary(exc, redactor=self._secret_redactor),
                )
            except Exception as bookkeeping_exc:
                _add_exception_note(
                    exc,
                    "Persisted event side-effect failure bookkeeping also failed: "
                    f"{_exception_summary(bookkeeping_exc, redactor=self._secret_redactor)}",
                )
            raise
        sink_failures = await self._emit_to_sinks(delivery)
        delivered_event = event_with_durable_sequence(private_event, claim.event_sequence)
        if sink_failures:
            failure_summary = _failure_summary(
                sink_failures,
                redactor=self._secret_redactor,
            )
            try:
                await self._mark_claim_failed(
                    claim,
                    error=failure_summary,
                )
            except Exception as bookkeeping_exc:
                primary_failure = sink_failures[0]
                _add_exception_note(
                    primary_failure,
                    "Persisted event side-effect failure bookkeeping also failed: "
                    f"{_exception_summary(bookkeeping_exc, redactor=self._secret_redactor)}",
                )
                if len(sink_failures) > 1:
                    _add_exception_note(
                        primary_failure,
                        "Additional persisted event sink failures: "
                        + _failure_summary(
                            sink_failures,
                            start=1,
                            redactor=self._secret_redactor,
                        ),
                    )
                raise primary_failure from bookkeeping_exc
            return delivered_event, False
        try:
            await self._session_store.mark_persisted_event_side_effect_delivered(claim)
        except PersistedEventSideEffectClaimLost:
            return delivered_event, False
        except Exception as exc:
            public = public_event
            logger.error(
                "Persisted event side-effect delivery acknowledgement failed; "
                "leaving the durable claim for recovery: "
                "session_id=%s event_id=%s event_type=%s error_type=%s",
                public.session_id,
                public.id,
                public.type,
                _object_type_name(exc),
            )
            return delivered_event, False
        return delivered_event, True

    async def _forward_budget_event_if_required(self, event: Event) -> None:
        if _budget_event(event):
            await self._budget_store.append_event(event.model_copy(deep=True))

    async def _handle_unclaimed_persisted_side_effect(self, event: Event) -> int:
        delivery = await self._session_store.get_persisted_event_side_effect_delivery(
            session_id=event.session_id,
            event_id=event.id,
        )
        if delivery is None:
            raise RuntimeError("Persisted event side-effect delivery was not found.")
        if delivery.status in {
            PersistedEventSideEffectStatus.PENDING,
            PersistedEventSideEffectStatus.LEASED,
        }:
            # PostgreSQL can expose the pre-claim PENDING row while another
            # transaction owns its update. This idempotent fallback closes the
            # accounting race; the durable handoff still owns delivery/retry.
            try:
                await self._forward_budget_event_if_required(event)
            except Exception:
                return delivery.event_sequence
            return delivery.event_sequence
        if delivery.status in {
            PersistedEventSideEffectStatus.FAILED,
            PersistedEventSideEffectStatus.DELIVERED,
            PersistedEventSideEffectStatus.DEAD_LETTERED,
        }:
            return delivery.event_sequence
        raise RuntimeError(
            "Persisted event side-effect claim unexpectedly returned no claim "
            f"for {delivery.status.value} delivery."
        )

    async def _mark_claim_failed(
        self,
        claim: PersistedEventSideEffectClaim,
        *,
        error: str,
    ) -> PersistedEventSideEffectDelivery | None:
        try:
            delivery = await self._session_store.mark_persisted_event_side_effect_failed(
                claim,
                error=portable_persisted_event_side_effect_error(
                    self._secret_redactor.redact_text(error)
                ),
                max_attempts=_PERSISTED_SIDE_EFFECT_MAX_ATTEMPTS,
                retry_delay_seconds=_PERSISTED_SIDE_EFFECT_RETRY_DELAY_SECONDS,
            )
        except PersistedEventSideEffectClaimLost:
            return None
        if delivery.status is PersistedEventSideEffectStatus.DEAD_LETTERED:
            public = project_persisted_runtime_event(
                claim.event,
                sequence=claim.event_sequence,
                redactor=self._secret_redactor,
                public_authority_alias_codec=self._public_authority_alias_codec,
            )
            logger.error(
                "Persisted event side effect dead-lettered: "
                "session_id=%s event_id=%s event_type=%s attempts=%s budget_effect=%s",
                public.session_id,
                public.id,
                public.type,
                delivery.attempts,
                _budget_event(claim.event),
            )
        return delivery

    def _attach_event_sink(self, sink: EventSink, *, after_sequence: int = 0) -> None:
        if not isinstance(sink, EventSink):
            raise TypeError("sink must be an EventSink.")
        if type(after_sequence) is not int or after_sequence < 0:
            raise ValueError("after_sequence must be a non-negative integer.")
        self._internal_event_sinks = (*self._internal_event_sinks, (sink, after_sequence))

    async def _emit_to_sinks(self, delivery: _EventSinkDelivery) -> list[Exception]:
        failures: list[Exception] = []
        event = delivery.event
        sinks = self._event_sinks
        if self._internal_event_sinks:
            sinks = (
                *sinks,
                *(
                    sink
                    for sink, after_sequence in self._internal_event_sinks
                    if delivery.event_sequence > after_sequence
                ),
            )
        for sink in sinks:
            try:
                await _emit_event_sink(sink, delivery)
            except Exception as exc:
                try:
                    diagnostic = Event(
                        type=EventType.RUNTIME_SINK_FAILED,
                        session_id=delivery.private_session_id,
                        interaction_id=_safe_sink_failure_interaction_id(
                            delivery,
                            redactor=self._secret_redactor,
                        ),
                        agent_name=event.agent_name,
                        environment_name=event.environment_name,
                        payload={
                            "sink": _object_type_name(sink),
                            "error": _exception_message(
                                exc,
                                redactor=self._secret_redactor,
                            ),
                            "error_type": _object_type_name(exc),
                            "event_sequence": delivery.event_sequence,
                            "event_type": str(event.type),
                        },
                    )
                    envelope_fields = ["session_id"]
                    if diagnostic.interaction_id is not None:
                        envelope_fields.append("interaction_id")
                    diagnostic = event_with_runtime_envelope_authority(
                        diagnostic,
                        *envelope_fields,
                    )
                    await self._session_store.append_event(
                        delivery.private_session_id,
                        prepare_new_runtime_event(
                            diagnostic,
                            redactor=self._secret_redactor,
                        ),
                    )
                except Exception as diagnostic_exc:
                    _add_exception_note(
                        exc,
                        "runtime.sink.failed persistence failed: "
                        f"{_exception_summary(diagnostic_exc, redactor=self._secret_redactor)}",
                    )
                failures.append(exc)
        return failures

    def prepare(self, event: Event) -> Event:
        """Return an event validated for its first durable append."""

        prepared = self.prepare_candidate(event)
        validate_event_envelope(prepared)
        return prepared

    def prepare_candidate(self, event: Event) -> Event:
        """Prepare bounded private state without granting append admission."""

        return prepare_new_runtime_event(
            attribute_event_to_current_interaction(event),
            redactor=self._secret_redactor,
        )

    def prepare_budget_settlement_template(self, event: Event) -> Event:
        """Prepare causal metadata retained until ledger settlement."""

        return prepare_budget_settlement_event_template(
            attribute_event_to_current_interaction(event),
            redactor=self._secret_redactor,
        )

    def prepare_exact_replay(self, event: Event) -> Event:
        """Validate that publication policy preserves an immutable replay event."""

        prepared = self.prepare(event)
        if prepared != event:
            raise ValueError("Exact replay event requires redaction before publication.")
        return prepared

    def prepare_many(self, events: list[Event]) -> list[Event]:
        """Return publication-safe defensive copies of one event batch."""

        if type(events) is not list:
            raise TypeError("Runtime events must be a list.")
        return [self.prepare(event) for event in events]


def prepare_runtime_event(
    event: Event,
    *,
    redactor: SecretRedactor,
    reject_authority_secrets: bool = True,
) -> Event:
    """Backward-compatible new-write validation entry point.

    Legacy/public projection requires a durable sequence and therefore uses
    :func:`project_runtime_event` directly.
    """

    if reject_authority_secrets is not True:
        raise ValueError(
            "Legacy event projection requires project_runtime_event() and a durable event sequence."
        )
    return prepare_new_runtime_event(event, redactor=redactor)


async def _emit_event_sink(
    sink: EventSink,
    delivery: _EventSinkDelivery,
) -> None:
    """Expose private correlation only through exact runtime-owned adapters."""

    if type(sink) is InMemoryEventSink:
        await _emit_in_memory_delivery(sink, delivery)
        return
    # The optional telemetry module imports no OpenTelemetry package until the
    # concrete sink is constructed, so this lazy exact-type check keeps normal
    # runtime imports lightweight while preventing subclass overrides.
    from cayu.observability.otel import (
        OpenTelemetryEventSink,
        _emit_opentelemetry_delivery,
    )

    if type(sink) is OpenTelemetryEventSink:
        await _emit_opentelemetry_delivery(sink, delivery)
        return
    await sink.emit(copy_event(delivery.event))


def _safe_sink_failure_interaction_id(
    delivery: _EventSinkDelivery,
    *,
    redactor: SecretRedactor,
) -> str | None:
    """Avoid turning a public redaction marker into durable interaction authority."""

    interaction_id = delivery.private_interaction_id
    if interaction_id is None or redactor.redact_text(interaction_id) != interaction_id:
        return None
    return interaction_id


def _exception_summary(
    exc: Exception,
    *,
    redactor: SecretRedactor | None = None,
) -> str:
    resolved_redactor = redactor or SecretRedactor()
    parts = [f"{_object_type_name(exc)}: {_exception_message(exc, redactor=resolved_redactor)}"]
    try:
        notes = object.__getattribute__(exc, "__notes__")
    except BaseException:
        notes = ()
    if type(notes) is list:
        parts.extend(
            portable_persisted_event_side_effect_error(resolved_redactor.redact_text(note))
            for note in islice(notes, _MAX_EXCEPTION_NOTES)
            if type(note) is str
        )
        if len(notes) > _MAX_EXCEPTION_NOTES:
            parts.append(f"{len(notes) - _MAX_EXCEPTION_NOTES} additional notes omitted")
    return portable_persisted_event_side_effect_error("; ".join(parts))


def _failure_summary(
    failures: list[Exception],
    *,
    start: int = 0,
    redactor: SecretRedactor | None = None,
) -> str:
    """Bound diagnostic aggregation independently of configured sink count."""

    resolved_redactor = redactor or SecretRedactor()
    parts = [
        _exception_summary(failure, redactor=resolved_redactor)
        for failure in islice(failures, start, start + _MAX_AGGREGATED_FAILURES)
    ]
    omitted = len(failures) - start - len(parts)
    if omitted > 0:
        parts.append(f"{omitted} additional failures omitted")
    return portable_persisted_event_side_effect_error("; ".join(parts))


def _exception_message(
    exc: Exception,
    *,
    redactor: SecretRedactor | None = None,
) -> str:
    try:
        message = str(exc)
    except BaseException:
        message = None
    if message is not None:
        message = (redactor or SecretRedactor()).redact_text(message)
    return portable_persisted_event_side_effect_error(message)


def _object_type_name(value: object) -> str:
    """Return a portable type name without invoking an extension metaclass."""

    try:
        name = type.__getattribute__(type(value), "__name__")
    except BaseException:
        name = None
    return portable_persisted_event_side_effect_error(name)


def _private_payload_string(event: Event, *path: str) -> str | None:
    """Extract nonblank correlation only from schema-owned authority fields."""

    policy = event_payload_policy(event.type)
    if not (
        (len(path) == 1 and path[0] in policy.authority_keys)
        or path in policy.nested_authority_paths
    ):
        return None
    value: object = event.payload
    for key in path:
        if type(value) is not dict:
            return None
        value = value.get(key)
    return value if type(value) is str and value.strip() else None


def _add_exception_note(exc: BaseException, note: str) -> None:
    """Attach optional diagnostics without relying on extension overrides."""

    portable_note = portable_persisted_event_side_effect_error(note)
    with suppress(BaseException):
        BaseException.add_note(exc, portable_note)


def _budget_event(event: Event) -> bool:
    return event.type in {
        EventType.MODEL_COMPLETED,
        EventType.MODEL_HOSTED_TOOL_CALL,
        EventType.MODEL_AUXILIARY_ATTEMPT_SETTLED,
    } or _interrupted_attempt(event)
