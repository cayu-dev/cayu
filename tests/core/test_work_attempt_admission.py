from __future__ import annotations

import asyncio
import copy
import json
import sqlite3
import traceback as traceback_module
import warnings
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from threading import Event as ThreadEvent
from threading import Thread
from typing import Any

import pytest
from tests.core.task_invocation_fixtures import (
    stored_session_invocation,
    task_backed_session_invocation,
    unattributed_session_invocation_binding,
)
from tests.core.test_verified_work_contracts import (
    _accepted_decision,
    _artifact_evidence,
    _claim_completion_verification,
    _contract,
    _digest,
    _RecordingProvider,
    _rejected_decision,
    _result_reference,
    _task_result,
    _verifier_profile_fingerprint,
)
from tests.provider_traceback_assertions import is_cayu_source_filename

from cayu._validation import canonical_durable_json_bytes
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.configuration import CayuConfig, RunDefaults
from cayu.events import Event, EventType, event_with_runtime_envelope_authority
from cayu.messages import Message
from cayu.observability.events import EventSink, InMemoryEventSink
from cayu.runtime._invocation_lifecycle import (
    ReleaseInvocationCommand,
    SettleInvocationCommand,
    _release_invocation_command_with_cleanup_authority,
)
from cayu.runtime.completion_result_resolvers import (
    CompletionResultResolutionRequest,
    CompletionResultResolver,
    CompletionResultResolverRequest,
)
from cayu.runtime.execution_profiles import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.runtime.loop_policies import LoopPolicy
from cayu.sessions import _checkpoint_preservation as checkpoint_preservation
from cayu.sessions._interaction_transitions import InteractionTransitionSpec
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.checkpoints import (
    ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY,
    CHECKPOINT_SCHEMA_VERSION_KEY,
    INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import (
    CheckpointTransform,
    EventRecord,
    Session,
    SessionIdentity,
    SessionStatus,
)
from cayu.sessions.requests import ForkSessionRequest, ResumeRequest, RunRequest
from cayu.sessions.store import SessionStore
from cayu.sessions.transcript_input import DeferredInteractionInput
from cayu.storage import _sqlite_records as sqlite_records
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks.admission import (
    WORK_ATTEMPT_RECOVERY_CHECKPOINT_KEY,
    AdmittedCompletionProposalRequest,
    WorkAttemptAdmission,
    WorkAttemptAdmissionActivate,
    WorkAttemptAdmissionConflict,
    WorkAttemptAdmissionPrepare,
    WorkAttemptAdmissionState,
    WorkAttemptClaimRenewalRequest,
    WorkAttemptExecutionClaim,
    WorkAttemptExecutionClaimLost,
    WorkAttemptExecutionClaimRequest,
    WorkAttemptExecutionRequest,
    WorkAttemptProposalRequest,
    WorkAttemptRecoveryActivate,
    WorkAttemptRecoveryRequest,
    WorkAttemptRecoveryRequired,
    work_attempt_admission_prepare_matches_sha256,
    work_attempt_admission_prepare_sha256,
    work_attempt_execution_claim_request_sha256,
)
from cayu.tasks.contracts import (
    WORK_COMPLETION_DECISION_MAX_BYTES,
    CompletionDecisionApplicationRequest,
    CompletionProposal,
    CompletionProposalCreate,
    CompletionVerificationClaimRequest,
    TaskCompletionDecisionRequired,
    WorkAttemptCreate,
    WorkCompletionConflict,
    WorkEvidenceReference,
)
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import Task, TaskClaimLost, TaskStatus
from cayu.tasks.store import TaskStore
from cayu.tasks.terminalization import TaskTerminalizationRequest, TaskTerminalKind
from cayu.vaults.redaction import SecretRedactor


class _LoseFirstAdmissionPreparationAcknowledgement(InMemoryTaskStore):
    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self._lose_prepare_ack = True

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        admission = await super().prepare_work_attempt_admission(request)
        if self._lose_prepare_ack:
            self._lose_prepare_ack = False
            raise RuntimeError("injected admission preparation acknowledgement loss")
        return admission


class _AdmissionResultResolver(CompletionResultResolver):
    async def resolve(
        self,
        request: CompletionResultResolverRequest,
    ) -> dict[str, object]:
        del request
        return _task_result()


class _LoseFirstAdmissionActivationAcknowledgement(InMemoryTaskStore):
    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        ownership_clock: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self._lose_activation_ack = True

    async def activate_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionActivate,
    ) -> WorkAttemptAdmission:
        admission = await super().activate_work_attempt_admission(request)
        if self._lose_activation_ack:
            self._lose_activation_ack = False
            raise RuntimeError("injected admission activation acknowledgement loss")
        return admission


class _LoseFirstRecoveryActivationAcknowledgement(InMemoryTaskStore):
    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self._lose_recovery_ack = True

    async def activate_work_attempt_recovery(
        self,
        request: WorkAttemptRecoveryActivate,
    ) -> WorkAttemptAdmission:
        admission = await super().activate_work_attempt_recovery(request)
        if self._lose_recovery_ack:
            self._lose_recovery_ack = False
            raise RuntimeError("injected recovery activation acknowledgement loss")
        return admission


class _FailFirstRecoveryActivationBeforeMutation(InMemoryTaskStore):
    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self._fail_recovery_activation = True

    async def activate_work_attempt_recovery(
        self,
        request: WorkAttemptRecoveryActivate,
    ) -> WorkAttemptAdmission:
        if self._fail_recovery_activation:
            self._fail_recovery_activation = False
            raise RuntimeError("injected pre-mutation recovery activation failure")
        return await super().activate_work_attempt_recovery(request)


class _SecretBearingHistoricalClaimStore(_FailFirstRecoveryActivationBeforeMutation):
    """Substitute one historical recovery claim after its session transition."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, secret: str, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self._secret = secret
        self.forge_historical_claim = False

    async def load_work_attempt_execution_claim(
        self,
        claim_id: str,
    ) -> WorkAttemptExecutionClaim | None:
        claim = await super().load_work_attempt_execution_claim(claim_id)
        if claim is None or not self.forge_historical_claim:
            return claim
        return claim.model_copy(update={"admission_id": self._secret})


class _FailFirstSQLiteRecoveryActivationBeforeMutation(SQLiteTaskStore):
    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, path, *, clock, ownership_clock=None) -> None:
        super().__init__(path, clock=clock, ownership_clock=ownership_clock)
        self._fail_recovery_activation = True

    async def activate_work_attempt_recovery(
        self,
        request: WorkAttemptRecoveryActivate,
    ) -> WorkAttemptAdmission:
        if self._fail_recovery_activation:
            self._fail_recovery_activation = False
            raise RuntimeError("injected pre-mutation recovery activation failure")
        return await super().activate_work_attempt_recovery(request)


class _ConflictingWorkAttemptResultStore(InMemoryTaskStore):
    """Commit the built-in mutation, then forge one otherwise-valid return value."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        ownership_clock: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self.forge_prepare = False
        self.forge_prepare_sha256: str | None = None
        self.forge_activation = False
        self.forge_renewal = False
        self.forge_renewal_lease = False
        self.forge_recovery: str | None = None
        self.forge_proposal = False

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        admission = await super().prepare_work_attempt_admission(request)
        if self.forge_prepare or self.forge_prepare_sha256 is not None:
            return admission.model_copy(
                update={
                    "prepare_request_sha256": (
                        self.forge_prepare_sha256 or _digest("forged-prepare-result")
                    )
                }
            )
        return admission

    async def activate_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionActivate,
    ) -> WorkAttemptAdmission:
        admission = await super().activate_work_attempt_admission(request)
        if self.forge_activation:
            return admission.model_copy(
                update={
                    "source_request_sha256": _digest("forged-activation-result"),
                    # Keep the forged record internally valid so this fixture
                    # still exercises the outer exact-operation comparison.
                    "source_request": (
                        admission.source_request.model_copy(
                            update={"source_request_sha256": _digest("forged-activation-result")}
                        )
                        if admission.source_request is not None
                        else None
                    ),
                }
            )
        return admission

    async def renew_work_attempt_execution_claim(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        previous = await self.load_work_attempt_admission(request.admission_id)
        assert previous is not None
        admission = await super().renew_work_attempt_execution_claim(request)
        if self.forge_renewal_lease:
            return admission.model_copy(
                update={
                    "claim": admission.claim.model_copy(
                        update={
                            "lease_expires_at": previous.claim.lease_expires_at
                            + timedelta(seconds=request.lease_seconds + 1)
                        }
                    )
                }
            )
        if self.forge_renewal:
            return admission.model_copy(
                update={
                    "source_request_sha256": _digest("forged-renewal-result"),
                    "source_request": (
                        admission.source_request.model_copy(
                            update={"source_request_sha256": _digest("forged-renewal-result")}
                        )
                        if admission.source_request is not None
                        else None
                    ),
                }
            )
        return admission

    async def claim_work_attempt_recovery(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        previous = await self.load_work_attempt_admission(request.admission_id)
        assert previous is not None
        store_request = request
        if self.forge_recovery == "skipped_generation":
            store_request = request.model_copy(update={"generation": previous.claim.generation + 1})
        admission = await super().claim_work_attempt_recovery(store_request)
        if self.forge_recovery is None:
            return admission
        claim = admission.claim
        if self.forge_recovery == "early_replacement":
            claimed_at = previous.claim.lease_expires_at - timedelta(microseconds=1)
            claim = claim.model_copy(
                update={
                    "claimed_at": claimed_at,
                    "lease_expires_at": claimed_at + timedelta(seconds=request.lease_seconds),
                }
            )
        elif self.forge_recovery == "overlong_replacement":
            claim = claim.model_copy(
                update={"lease_expires_at": claim.lease_expires_at + timedelta(seconds=1)}
            )
        elif self.forge_recovery == "skipped_generation":
            claim = claim.model_copy(
                update={
                    "generation": request.generation,
                    "request_sha256": work_attempt_execution_claim_request_sha256(request),
                }
            )
        elif self.forge_recovery == "premature_activation":
            return admission.model_copy(
                update={
                    "state": WorkAttemptAdmissionState.ACTIVE,
                    "recovery_evidence_sha256": _digest("forged-recovery-evidence"),
                }
            )
        else:
            raise AssertionError(f"Unknown recovery forgery: {self.forge_recovery}")
        return admission.model_copy(update={"claim": claim})

    async def submit_admitted_completion_proposal(
        self,
        request: AdmittedCompletionProposalRequest,
    ) -> CompletionProposal:
        proposal = await super().submit_admitted_completion_proposal(request)
        if self.forge_proposal:
            return proposal.model_copy(update={"result": _result_reference("forged-result")})
        return proposal


class _SecretBearingTaskResultStore(InMemoryTaskStore):
    """Return a valid task model whose requested identity was substituted."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, secret: str, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self._secret = secret
        self.forge_task_result = False

    async def load_task(self, task_id: str) -> Task | None:
        task = await super().load_task(task_id)
        if task is None or not self.forge_task_result:
            return task
        return task.model_copy(update={"id": self._secret})


class _SecretBearingSessionCreationResult(InMemorySessionStore):
    """Commit session creation, then substitute a secret-bearing return identity."""

    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, secret: str) -> None:
        super().__init__()
        self._secret = secret

    async def create(
        self,
        request: RunRequest,
        *,
        identity: SessionIdentity,
        interaction_started_event: Event | None = None,
        interaction_source_messages: list[Message] | None = None,
        checkpoint_transform: CheckpointTransform | None = None,
        **kwargs: Any,
    ) -> Session:
        session = await super().create(
            request,
            identity=identity,
            interaction_started_event=interaction_started_event,
            interaction_source_messages=interaction_source_messages,
            checkpoint_transform=checkpoint_transform,
            **kwargs,
        )
        return session.model_copy(update={"id": self._secret})


class _SecretBearingCheckpointResult(InMemorySessionStore):
    """Return a secret-bearing checkpoint after committing session creation."""

    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, secret: str) -> None:
        super().__init__()
        self._secret = secret

    async def load_checkpoint(self, session_id: str) -> dict[str, object] | None:
        checkpoint = await super().load_checkpoint(session_id)
        if checkpoint is None:
            return {"extension_diagnostic": self._secret}
        return {**checkpoint, "extension_diagnostic": self._secret}


class _MalformedReceiptIdentityCheckpointResult(InMemorySessionStore):
    """Return a malformed receipt whose identity field contains a workload secret."""

    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, secret: str) -> None:
        super().__init__()
        self._secret = secret

    async def load_checkpoint(self, session_id: str) -> dict[str, object] | None:
        checkpoint = await super().load_checkpoint(session_id)
        if checkpoint is None:
            return None
        forged = copy.deepcopy(checkpoint)
        ledger = forged.get(INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY)
        if type(ledger) is dict and type(ledger.get("receipts")) is list:
            receipt = ledger["receipts"][0]
            receipt["result_session"]["provider_name"] = self._secret
        return forged


class _FailWorkAttemptDeferredInputRead(InMemorySessionStore):
    """Raise one secret-bearing authority-read failure after session publication."""

    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, secret: str) -> None:
        super().__init__()
        self._secret = secret

    async def load_deferred_interaction_input(
        self,
        session_id: str,
    ) -> DeferredInteractionInput | None:
        del session_id
        raise RuntimeError(self._secret)


class _BlockingWorkAttemptEventSink(EventSink):
    """Retain one real sink delivery until the test releases its effect."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.events: list[Event] = []

    async def emit(self, event: Event) -> None:
        self.started.set()
        await self.release.wait()
        self.events.append(event.model_copy(deep=True))


class _LeaseAdvancingWorkAttemptSessionStore(InMemorySessionStore):
    """Spend more than one task-store lease during selected event lookups."""

    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, now: list[datetime], renewed: asyncio.Event) -> None:
        super().__init__()
        self._now = now
        self._renewed = renewed
        self.delay_next_handoff = False

    async def query_events(self, query: EventQuery | None = None) -> list[EventRecord]:
        if (
            self.delay_next_handoff
            and query is not None
            and query.event_type is EventType.INTERACTION_STARTED
        ):
            self.delay_next_handoff = False
            for _ in range(2):
                self._renewed.clear()
                self._now[0] += timedelta(seconds=0.6)
                # Advance logical time only after the real heartbeat has
                # committed its renewal; scheduler delays must not skip it.
                await asyncio.wait_for(self._renewed.wait(), 10)
        return await super().query_events(query)


class _PartialWorkAttemptTaskStore(InMemoryTaskStore):
    """Advertise the feature while implementing only its first mutation."""

    supports_work_attempt_admission = True
    verified_work_mutations_are_cancellation_quiescent = True
    activate_work_attempt_admission = TaskStore.activate_work_attempt_admission

    def __init__(self) -> None:
        super().__init__()
        self.prepare_calls = 0

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        self.prepare_calls += 1
        return await super().prepare_work_attempt_admission(request)


class _RacingWorkAttemptClaimStore(InMemoryTaskStore):
    """Pause one claim after the runtime's lookup while a peer activates it."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self.lose_next_prepare_ack = False
        self.block_next_claim = False
        self.claim_started = asyncio.Event()
        self.release_claim = asyncio.Event()

    async def prepare_work_attempt_admission(
        self,
        request: WorkAttemptAdmissionPrepare,
    ) -> WorkAttemptAdmission:
        admission = await super().prepare_work_attempt_admission(request)
        if self.lose_next_prepare_ack:
            self.lose_next_prepare_ack = False
            raise RuntimeError("injected preparation acknowledgement loss")
        return admission

    async def claim_work_attempt_recovery(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        if self.block_next_claim:
            self.block_next_claim = False
            self.claim_started.set()
            await self.release_claim.wait()
        return await super().claim_work_attempt_recovery(request)


class _RacingWorkAttemptRenewalStore(InMemoryTaskStore):
    """Pause one renewal after the runtime has captured its prior authority."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self.block_next_renewal = False
        self.renewal_started = asyncio.Event()
        self.release_renewal = asyncio.Event()

    async def renew_work_attempt_execution_claim(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        if self.block_next_renewal:
            self.block_next_renewal = False
            self.renewal_started.set()
            await self.release_renewal.wait()
        return await super().renew_work_attempt_execution_claim(request)


class _RacingWorkAttemptProposalStore(InMemoryTaskStore):
    """Pause a restarted proposal retry after its active-authority lookup."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self.block_next_proposal = False
        self.proposal_started = asyncio.Event()
        self.release_proposal = asyncio.Event()

    async def submit_admitted_completion_proposal(
        self,
        request: AdmittedCompletionProposalRequest,
    ) -> CompletionProposal:
        if self.block_next_proposal:
            self.block_next_proposal = False
            self.proposal_started.set()
            await self.release_proposal.wait()
        return await super().submit_admitted_completion_proposal(request)


class _IneligibleWorkAttemptTransitionStore(InMemoryTaskStore):
    """Return validly shaped authority from a state the runtime must reject."""

    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, *, clock, ownership_clock=None) -> None:
        super().__init__(clock=clock, ownership_clock=ownership_clock)
        self.forge_ineligible_renewal = False
        self.forge_ineligible_recovery = False

    async def renew_work_attempt_execution_claim(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        if not self.forge_ineligible_renewal:
            return await super().renew_work_attempt_execution_claim(request)
        admission = await self.load_work_attempt_admission(request.admission_id)
        assert admission is not None
        return admission.model_copy(update={"state": WorkAttemptAdmissionState.ACTIVE})

    async def claim_work_attempt_recovery(
        self,
        request: WorkAttemptExecutionClaimRequest,
    ) -> WorkAttemptAdmission:
        if not self.forge_ineligible_recovery:
            return await super().claim_work_attempt_recovery(request)
        admission = await self.load_work_attempt_admission(request.admission_id)
        assert admission is not None
        claimed_at = max(self._ownership_clock(), admission.claim.lease_expires_at)
        claim = admission.claim.model_copy(
            update={
                "claim_id": request.claim_id,
                "worker_id": request.worker_id,
                "execution_owner_id": request.execution_owner_id,
                "generation": request.generation,
                "request_sha256": work_attempt_execution_claim_request_sha256(request),
                "claimed_at": claimed_at,
                "lease_expires_at": claimed_at + timedelta(seconds=request.lease_seconds),
            }
        )
        return admission.model_copy(
            update={
                "state": WorkAttemptAdmissionState.RECOVERING,
                "claim": claim,
                "recovery_evidence_sha256": None,
            }
        )


class _BlockFirstWorkAttemptSessionCreation(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.create_started = asyncio.Event()
        self.release_create = asyncio.Event()
        self._block_first_create = True

    async def create(
        self,
        request: RunRequest,
        *,
        identity: SessionIdentity,
        interaction_started_event: Event | None = None,
        interaction_source_messages: list[Message] | None = None,
        checkpoint_transform: CheckpointTransform | None = None,
        **kwargs: Any,
    ) -> Session:
        if self._block_first_create:
            self._block_first_create = False
            self.create_started.set()
            await self.release_create.wait()
        return await super().create(
            request,
            identity=identity,
            interaction_started_event=interaction_started_event,
            interaction_source_messages=interaction_source_messages,
            checkpoint_transform=checkpoint_transform,
            **kwargs,
        )


class _BlockFirstWorkAttemptRecoveryTransition(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.transition_started = asyncio.Event()
        self.release_transition = asyncio.Event()
        self._block_first_transition = True

    async def transition_status_and_checkpoint(
        self,
        session_id: str,
        **kwargs,
    ) -> Session:
        if self._block_first_transition:
            self._block_first_transition = False
            self.transition_started.set()
            await self.release_transition.wait()
        return await super().transition_status_and_checkpoint(session_id, **kwargs)


class _BlockFirstWorkAttemptSettlementFenceMixin:
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fence_committed = asyncio.Event()
        self.release_fence = asyncio.Event()
        self._block_first_fence = True

    async def fence_run_and_transform_checkpoint(
        self,
        session_id: str,
        *,
        statuses: set[SessionStatus],
        checkpoint_transform: CheckpointTransform,
        **kwargs,
    ) -> Session:
        fenced = await super().fence_run_and_transform_checkpoint(
            session_id,
            statuses=statuses,
            checkpoint_transform=checkpoint_transform,
            **kwargs,
        )
        if self._block_first_fence:
            self._block_first_fence = False
            self.fence_committed.set()
            await self.release_fence.wait()
        return fenced


class _BlockFirstWorkAttemptSettlementFence(
    _BlockFirstWorkAttemptSettlementFenceMixin, InMemorySessionStore
):
    supports_completion_result_event_publication_reservations = True
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1


class _BlockFirstSQLiteWorkAttemptSettlementFence(
    _BlockFirstWorkAttemptSettlementFenceMixin, SQLiteSessionStore
):
    supports_completion_result_event_publication_reservations = True
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1


class _BlockFirstPostgresWorkAttemptSettlementFence(
    _BlockFirstWorkAttemptSettlementFenceMixin, PostgresSessionStore
):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1


class _BlockNextWorkAttemptCheckpointLoad(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.load_started = asyncio.Event()
        self.release_load = asyncio.Event()
        self.loads_before_block: int | None = None

    async def load_checkpoint(self, session_id: str) -> dict[str, Any] | None:
        if self.loads_before_block == 0:
            self.loads_before_block = None
            self.load_started.set()
            await self.release_load.wait()
        elif self.loads_before_block is not None:
            self.loads_before_block -= 1
        return await super().load_checkpoint(session_id)


class _FailOnceWorkAttemptRunFenceRelease(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.fail_next_release = False

    async def release_session_invocation(self, command) -> None:
        if self.fail_next_release:
            self.fail_next_release = False
            raise RuntimeError("transient work-attempt run fence release failure")
        await super().release_session_invocation(command)


class _BlockFirstWorkAttemptRunFenceRelease(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.release_started = asyncio.Event()
        self.release_cleanup = asyncio.Event()
        self.release_calls = 0

    async def release_session_invocation(self, command) -> None:
        self.release_calls += 1
        if self.release_calls == 1:
            self.release_started.set()
            await self.release_cleanup.wait()
        await super().release_session_invocation(command)


class _FailWorkAttemptSettlementFence(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    async def fence_run_and_transform_checkpoint(
        self,
        session_id: str,
        *,
        statuses: set[SessionStatus],
        checkpoint_transform: CheckpointTransform,
        **kwargs,
    ) -> Session:
        del session_id, statuses, checkpoint_transform, kwargs
        raise RuntimeError(self._message)


class _BlockFirstWorkAttemptContinuationAdmission(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self) -> None:
        super().__init__()
        self.admission_started = asyncio.Event()
        self.release_admission = asyncio.Event()
        self._block_first_admission = True

    async def admit_session_invocation(self, session_id: str, **kwargs):
        if self._block_first_admission:
            self._block_first_admission = False
            self.admission_started.set()
            await self.release_admission.wait()
        return await super().admit_session_invocation(session_id, **kwargs)


class _CancelFirstWorkAttemptSessionCreation(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    async def create(
        self,
        request: RunRequest,
        *,
        identity: SessionIdentity,
        interaction_started_event: Event | None = None,
        interaction_source_messages: list[Message] | None = None,
        checkpoint_transform: CheckpointTransform | None = None,
        **kwargs: Any,
    ) -> Session:
        del (
            request,
            identity,
            interaction_started_event,
            interaction_source_messages,
            checkpoint_transform,
            kwargs,
        )
        raise asyncio.CancelledError(self._message)


class _FailCancelledWorkAttemptSessionCreation(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message
        self.create_started = asyncio.Event()
        self.release_create = asyncio.Event()

    async def create(
        self,
        request: RunRequest,
        *,
        identity: SessionIdentity,
        interaction_started_event: Event | None = None,
        interaction_source_messages: list[Message] | None = None,
        checkpoint_transform: CheckpointTransform | None = None,
        **kwargs: Any,
    ) -> Session:
        del (
            request,
            identity,
            interaction_started_event,
            interaction_source_messages,
            checkpoint_transform,
            kwargs,
        )
        self.create_started.set()
        await self.release_create.wait()
        raise RuntimeError(self._message)


class _FailWorkAttemptSessionCreation(InMemorySessionStore):
    terminal_interaction_publication_version = 1
    invocation_lifecycle_command_version = 1
    terminal_interaction_publication_version = 1

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    async def create(
        self,
        request: RunRequest,
        *,
        identity: SessionIdentity,
        interaction_started_event: Event | None = None,
        interaction_source_messages: list[Message] | None = None,
        checkpoint_transform: CheckpointTransform | None = None,
        **kwargs: Any,
    ) -> Session:
        del (
            request,
            identity,
            interaction_started_event,
            interaction_source_messages,
            checkpoint_transform,
            kwargs,
        )
        raise RuntimeError(self._message)


def _assert_secret_absent_from_work_attempt_error(error: BaseException, secret: str) -> None:
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        assert secret not in str(current)
        assert secret not in repr(current)
        assert secret not in "".join(traceback_module.format_exception(current))
        traceback = current.__traceback__
        while traceback is not None:
            if is_cayu_source_filename(traceback.tb_frame.f_code.co_filename):
                assert all(
                    secret not in repr(value) for value in traceback.tb_frame.f_locals.values()
                )
            traceback = traceback.tb_next
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def _work_attempt_failure_leaf_types(
    error: BaseException,
) -> tuple[type[BaseException], ...]:
    pending = [error]
    leaves: list[type[BaseException]] = []
    while pending:
        current = pending.pop()
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        else:
            leaves.append(type(current))
    return tuple(leaves)


def _prepare_request(
    *,
    task_id: str,
    session_id: str,
    session_invocation,
    admission_id: str = "admission-1",
    attempt_id: str = "attempt-1",
    claim_id: str = "execution-claim-1",
    worker_id: str = "worker-1",
    task_lease_expires_at: datetime | None = None,
    execution_owner_id: str = "runtime-owner-1",
) -> WorkAttemptAdmissionPrepare:
    return WorkAttemptAdmissionPrepare(
        admission_id=admission_id,
        claim_id=claim_id,
        attempt_id=attempt_id,
        task_id=task_id,
        session_id=session_id,
        interaction_id=f"interaction:{attempt_id}",
        worker_id=worker_id,
        task_lease_expires_at=task_lease_expires_at,
        execution_owner_id=execution_owner_id,
        generation=1,
        lease_seconds=300,
        kind="initial",
        source_request_sha256=_digest("source-request"),
        contract=_contract().reference(),
        session_invocation=session_invocation,
        source_execution_profile_fingerprint=_digest("worker-profile"),
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_admission_run_semantics_are_durable_exact_authority(backend: str, tmp_path) -> None:
    from cayu.runtime.work_attempt_semantics import WorkAttemptRunSemantics
    from cayu.tasks.admission import require_work_attempt_preparation_result

    async def scenario() -> None:
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "semantics.db")
        )
        try:
            contract = _contract()
            await store.publish_work_contract(contract)
            task = await store.create_task(
                TaskCreate(
                    task_id="semantics-task", type="work", work_contract=contract.reference()
                )
            )
            request = _prepare_request(
                task_id=task.id,
                session_id="semantics-session",
                session_invocation=await task_backed_session_invocation(
                    store, task.id, "semantics-session"
                ),
            ).model_copy(update={"run_semantics": WorkAttemptRunSemantics(max_steps=7)})
            assert await store.load_latest_work_attempt_admission(task.id) is None
            prepared = await store.prepare_work_attempt_admission(request)
            assert await store.load_latest_work_attempt_admission(task.id) == prepared
            assert prepared.run_semantics == request.run_semantics
            restored = WorkAttemptAdmission.model_validate_json(prepared.model_dump_json())
            assert require_work_attempt_preparation_result(restored, request) == prepared
            assert await store.prepare_work_attempt_admission(request) == prepared
            conflicting = request.model_copy(
                update={"run_semantics": WorkAttemptRunSemantics(max_steps=8)}
            )
            with pytest.raises(WorkAttemptAdmissionConflict):
                await store.prepare_work_attempt_admission(conflicting)
            with pytest.raises(RuntimeError, match="conflicting authority"):
                require_work_attempt_preparation_result(
                    restored.model_copy(update={"run_semantics": conflicting.run_semantics}),
                    request,
                )
        finally:
            if isinstance(store, SQLiteTaskStore):
                await store.close()

    asyncio.run(scenario())


def test_work_attempt_admission_digest_accepts_pre_lease_receipt() -> None:
    request = _prepare_request(
        task_id="task-1",
        session_id="session-1",
        session_invocation=unattributed_session_invocation_binding("session-1"),
        task_lease_expires_at=datetime(2026, 9, 2, 12, tzinfo=UTC),
    )
    current_sha256 = work_attempt_admission_prepare_sha256(request)
    legacy_sha256 = sha256(
        canonical_durable_json_bytes(
            request.model_dump(
                mode="json",
                warnings=False,
                exclude={"task_lease_expires_at"},
            ),
            "work_attempt_admission",
        )
    ).hexdigest()

    assert current_sha256 != legacy_sha256
    assert work_attempt_admission_prepare_matches_sha256(request, legacy_sha256)


async def _configured_public_initial_admission(
    *,
    prefix: str,
    sessions: SessionStore,
    tasks: TaskStore,
    redactor: SecretRedactor,
    agent_system_prompt: str | None = None,
) -> tuple[CayuApp, RunRequest, WorkAttemptExecutionRequest]:
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        secret_redactor=redactor,
        enable_logging=False,
    )
    app.register_provider(_RecordingProvider(), default=True)
    app.register_agent(
        AgentSpec(
            name="worker",
            model="verified-work-test-model",
            system_prompt=agent_system_prompt,
        )
    )
    contract = _contract(contract_id=f"{prefix}-contract")
    await tasks.publish_work_contract(contract)
    task = await tasks.create_task(
        TaskCreate(
            task_id=f"{prefix}-task",
            type="verified-work",
            work_contract=contract.reference(),
        )
    )
    return (
        app,
        RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id=f"{prefix}-session",
            messages=[Message.text("user", "Admit this exact governed attempt.")],
        ),
        WorkAttemptExecutionRequest(
            admission_id=f"{prefix}-admission",
            claim_id=f"{prefix}-claim",
            attempt_id=f"{prefix}-attempt",
            interaction_id=f"{prefix}-interaction",
            worker_id=f"{prefix}-worker",
            generation=1,
            lease_seconds=300,
        ),
    )


def test_public_initial_admission_applies_configured_max_steps_unless_overridden(
    monkeypatch,
) -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        app = CayuApp(
            config=CayuConfig(run=RunDefaults(max_steps=128)),
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="configured-admission-max-steps")
        await tasks.publish_work_contract(contract)
        task_records = [
            await tasks.create_task(
                TaskCreate(
                    task_id=f"configured-admission-task-{index}",
                    type="verified-work",
                    work_contract=contract.reference(),
                )
            )
            for index in range(2)
        ]

        observed_max_steps: dict[str, int] = {}
        engine_type = type(app._work_attempt_execution)
        original = engine_type.admit_initial_work_attempt

        async def capture_resolved_request(engine, request, *, authority):
            observed_max_steps[request.session_id] = request.max_steps
            return await original(engine, request, authority=authority)

        monkeypatch.setattr(
            engine_type,
            "admit_initial_work_attempt",
            capture_resolved_request,
        )

        async def admit(index: int, *, max_steps: int | None = None) -> WorkAttemptAdmission:
            request_kwargs: dict[str, Any] = {}
            if max_steps is not None:
                request_kwargs["max_steps"] = max_steps
            return await app.admit_work_attempt(
                RunRequest(
                    agent_name="worker",
                    task_id=task_records[index].id,
                    session_id=f"configured-admission-session-{index}",
                    messages=[Message.text("user", f"Perform governed attempt {index}.")],
                    **request_kwargs,
                ),
                execution=WorkAttemptExecutionRequest(
                    admission_id=f"configured-admission-{index}",
                    claim_id=f"configured-admission-claim-{index}",
                    attempt_id=f"configured-admission-attempt-{index}",
                    interaction_id=f"configured-admission-interaction-{index}",
                    worker_id=f"configured-admission-worker-{index}",
                    generation=1,
                    lease_seconds=300,
                ),
            )

        inherited = await admit(0)
        overridden = await admit(1, max_steps=80)
        assert inherited.run_semantics is not None
        assert overridden.run_semantics is not None
        assert inherited.run_semantics.max_steps == 128
        assert overridden.run_semantics.max_steps == 80

        assert observed_max_steps == {
            "configured-admission-session-0": 128,
            "configured-admission-session-1": 80,
        }
        assert inherited.source_execution_profile_fingerprint != (
            overridden.source_execution_profile_fingerprint
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_continuation_admission_reuses_source_profile_across_app_defaults(
    backend: str, monkeypatch, tmp_path, request
) -> None:
    sessions = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "continuation-sessions.sqlite")
    )
    tasks = (
        InMemoryTaskStore()
        if backend == "memory"
        else SQLiteTaskStore(tmp_path / "continuation-tasks.sqlite")
    )
    if backend == "sqlite":

        async def close_stores():
            await tasks.close()
            await sessions.close()

        request.addfinalizer(lambda: asyncio.run(close_stores()))

    async def scenario() -> None:
        source_app = CayuApp(
            config=CayuConfig(run=RunDefaults(max_steps=128)),
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        source_app.register_provider(_RecordingProvider(), default=True)
        source_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="configured-continuation-profile")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="configured-continuation-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        from cayu.budgets.run_limits import RunLimits
        from cayu.context.structured_output import StructuredOutputSpec
        from cayu.providers.retry_policy import RetryPolicy

        first = await source_app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id="configured-continuation-session",
                messages=[Message.text("user", "Produce the first governed result.")],
                limits=RunLimits(max_tool_calls=7),
                retry_policy=RetryPolicy(max_attempts=2),
                structured_output=StructuredOutputSpec(
                    name="Answer", strategy="tool", json_schema={"type": "object"}
                ),
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id="configured-continuation-admission-1",
                claim_id="configured-continuation-claim-1",
                attempt_id="configured-continuation-attempt-1",
                interaction_id="configured-continuation-interaction-1",
                worker_id="configured-continuation-worker-1",
                generation=1,
                lease_seconds=300,
            ),
        )
        deferred = await sessions.load_deferred_interaction_input(first.session_id)
        assert deferred is not None
        await sessions.replace_initial_transcript_messages(
            first.session_id,
            deferred.source_messages,
            deferred.source_messages,
            interaction_id=first.interaction_id,
        )
        proposal = await source_app.submit_work_attempt_proposal(
            WorkAttemptProposalRequest(
                admission_id=first.admission_id,
                claim_id=first.claim.claim_id,
                generation=first.claim.generation,
                proposal=CompletionProposalCreate(
                    proposal_id="configured-continuation-proposal-1",
                    attempt_id=first.attempt_id,
                    result=_result_reference(),
                    evidence_references=(_artifact_evidence(),),
                ),
            )
        )
        first_session = await sessions.load(first.session_id)
        first_checkpoint = await sessions.load_checkpoint(first.session_id)
        first_active_profile = active_invocation_execution_profile_from_checkpoint(first_checkpoint)
        assert first_session is not None
        assert first_active_profile is not None
        settlement = InteractionTransitionSpec(
            event=event_with_runtime_envelope_authority(
                Event(
                    type=EventType.INTERACTION_COMPLETED,
                    session_id=first.session_id,
                    interaction_id=first.interaction_id,
                    agent_name="worker",
                ),
                "session_id",
                "interaction_id",
            ),
            from_statuses=(SessionStatus.RUNNING,),
            to_status=SessionStatus.COMPLETED,
        )
        await source_app._runtime_session_store.apply_invocation_lifecycle_command(
            SettleInvocationCommand(
                session_id=first.session_id,
                expected_session_instance_id=first_session.instance_id,
                expected_run_epoch=first_session.run_epoch,
                expected_active_profile=first_active_profile,
                transition=settlement,
            )
        )
        await source_app._runtime_session_store.apply_invocation_lifecycle_command(
            _release_invocation_command_with_cleanup_authority(
                ReleaseInvocationCommand(
                    session_id=first.session_id,
                    expected_session_instance_id=first_session.instance_id,
                    expected_run_epoch=first_session.run_epoch,
                    expected_active_profile=first_active_profile,
                    settlement_transition=settlement,
                )
            )
        )
        verifier_claim = await _claim_completion_verification(
            tasks,
            CompletionVerificationClaimRequest(
                claim_id="configured-continuation-verifier-claim",
                proposal_id=proposal.proposal_id,
                worker_id="configured-continuation-verifier-worker",
                verifier=contract.verifier,
                verifier_profile_fingerprint=_verifier_profile_fingerprint(contract.verifier),
            ),
        )
        decision = await tasks.record_completion_decision(
            _rejected_decision(
                proposal_id=proposal.proposal_id,
                claim_id=verifier_claim.claim_id,
                worker_id=verifier_claim.worker_id,
                decision_id="configured-continuation-rejected-decision",
            )
        )
        await tasks.apply_completion_decision(
            CompletionDecisionApplicationRequest(
                task_id=task.id,
                decision_id=decision.decision_id,
                idempotency_key="configured-continuation-decision-application",
            )
        )

        replacement_app = CayuApp(
            config=CayuConfig(run=RunDefaults(max_steps=96)),
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement_app.register_provider(_RecordingProvider(), default=True)
        replacement_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        prepare_continuation = tasks.prepare_work_attempt_admission

        async def verify_store_rejects_changed_settings(self, request):
            assert request.run_semantics is not None
            before = await tasks.load_task(task.id)
            conflicting = request.model_copy(
                update={"run_semantics": request.run_semantics.model_copy(update={"max_steps": 96})}
            )
            with pytest.raises(WorkAttemptAdmissionConflict, match="source run settings"):
                await prepare_continuation(conflicting)
            assert await tasks.load_task(task.id) == before
            assert await tasks.load_work_attempt_admission(request.admission_id) is None
            prepared = await prepare_continuation(request)
            assert await tasks.load_latest_work_attempt_admission(task.id) == prepared
            return prepared

        monkeypatch.setattr(
            type(tasks),
            "prepare_work_attempt_admission",
            verify_store_rejects_changed_settings,
        )
        # Admission composes runtime preparation without the turn execution owner.
        monkeypatch.delattr(replacement_app, "_session_engine")
        second = await replacement_app.admit_work_attempt(
            ResumeRequest(
                session_id=first.session_id,
                messages=[Message.text("user", "Address the verifier gaps.")],
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id="configured-continuation-admission-2",
                claim_id="configured-continuation-claim-2",
                attempt_id="configured-continuation-attempt-2",
                interaction_id="configured-continuation-interaction-2",
                worker_id="configured-continuation-worker-2",
                task_id=task.id,
                predecessor_admission_id=first.admission_id,
                generation=1,
                lease_seconds=300,
            ),
        )

        assert second.state is WorkAttemptAdmissionState.ACTIVE
        assert second.source_request is not None
        assert second.source_request.kind == "continuation"
        assert "max_steps" not in second.source_request.fields_set
        assert second.source_request.source_request_sha256 == second.source_request_sha256
        assert WorkAttemptAdmission.model_validate_json(second.model_dump_json()) == second
        assert first.run_semantics is not None
        assert second.run_semantics == first.run_semantics
        assert second.run_semantics.max_steps == 128
        from cayu.runtime._resume_configuration import recorded_admitted_configuration

        resumed_session = await sessions.load(second.session_id)
        configuration = recorded_admitted_configuration(
            await sessions.load_checkpoint(second.session_id), resumed_session
        )
        assert configuration is not None
        assert configuration.max_steps == second.run_semantics.max_steps
        assert configuration.structured_output == second.run_semantics.structured_output
        assert configuration.limits == second.run_semantics.limits
        assert configuration.retry_policy == second.run_semantics.retry_policy
        assert configuration.tool_completion == second.run_semantics.tool_completion
        assert await tasks.load_latest_work_attempt_admission(task.id) == second
        assert second.source_execution_profile_fingerprint == (
            first.source_execution_profile_fingerprint
        )
        second_profile = active_invocation_execution_profile_from_checkpoint(
            await sessions.load_checkpoint(second.session_id)
        )
        assert second_profile is not None
        assert second_profile.profile == first_active_profile.profile

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_execution_claim_identity_is_global_and_immutable(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "claim-identity.db")
        )
        contract = _contract(contract_id=f"claim-identity-{backend}")
        await store.publish_work_contract(contract)
        tasks = [
            await store.create_task(
                TaskCreate(
                    task_id=f"claim-identity-task-{backend}-{index}",
                    type="verified-work",
                    work_contract=contract.reference(),
                )
            )
            for index in range(2)
        ]
        requests = []
        for index, task in enumerate(tasks):
            session_id = f"claim-identity-session-{backend}-{index}"
            requests.append(
                _prepare_request(
                    task_id=task.id,
                    session_id=session_id,
                    session_invocation=await task_backed_session_invocation(
                        store,
                        task.id,
                        session_id,
                    ),
                    admission_id=f"claim-identity-admission-{backend}-{index}",
                    attempt_id=f"claim-identity-attempt-{backend}-{index}",
                    claim_id=f"shared-claim-identity-{backend}",
                    worker_id=f"claim-identity-worker-{backend}-{index}",
                    execution_owner_id=f"claim-identity-owner-{backend}-{index}",
                ).model_copy(update={"contract": contract.reference()})
            )

        await store.prepare_work_attempt_admission(requests[0])
        with pytest.raises(WorkAttemptAdmissionConflict, match="claim identity"):
            await store.prepare_work_attempt_admission(requests[1])
        untouched = await store.load_task(tasks[1].id)
        assert untouched is not None
        assert untouched.status is TaskStatus.PENDING
        assert untouched.session_id is None
        assert untouched.worker_id is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_session_interaction_identity_is_global_and_immutable(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "session-interaction-identity.db")
        )
        contract = _contract(contract_id=f"session-interaction-contract-{backend}")
        await store.publish_work_contract(contract)
        tasks = [
            await store.create_task(
                TaskCreate(
                    task_id=f"session-interaction-task-{backend}-{index}",
                    type="verified-work",
                    work_contract=contract.reference(),
                )
            )
            for index in range(2)
        ]
        session_id = f"shared-session-interaction-session-{backend}"
        requests = [
            _prepare_request(
                task_id=task.id,
                session_id=session_id,
                session_invocation=await task_backed_session_invocation(
                    store,
                    task.id,
                    session_id,
                ),
                admission_id=f"session-interaction-admission-{backend}-{index}",
                attempt_id=f"session-interaction-attempt-{backend}-{index}",
                claim_id=f"session-interaction-claim-{backend}-{index}",
                worker_id=f"session-interaction-worker-{backend}-{index}",
                execution_owner_id=f"session-interaction-owner-{backend}-{index}",
            ).model_copy(
                update={
                    "contract": contract.reference(),
                    "interaction_id": f"shared-session-interaction-{backend}",
                }
            )
            for index, task in enumerate(tasks)
        ]

        await store.prepare_work_attempt_admission(requests[0])
        with pytest.raises(WorkAttemptAdmissionConflict, match="Session interaction"):
            await store.prepare_work_attempt_admission(requests[1])
        untouched = await store.load_task(tasks[1].id)
        assert untouched is not None
        assert untouched.status is TaskStatus.PENDING
        assert untouched.session_id is None
        assert untouched.worker_id is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_one_unreleased_admission_owns_a_session_across_interactions(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        sessions = _BlockFirstWorkAttemptSessionCreation()
        tasks = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "session-admission-owner.db")
        )
        provider = _RecordingProvider()
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id=f"session-admission-owner-{backend}")
        await tasks.publish_work_contract(contract)
        task_records = [
            await tasks.create_task(
                TaskCreate(
                    task_id=f"session-admission-owner-task-{backend}-{index}",
                    type="verified-work",
                    work_contract=contract.reference(),
                )
            )
            for index in range(2)
        ]
        session_id = f"session-admission-owner-session-{backend}"

        def run(index: int) -> RunRequest:
            return RunRequest(
                agent_name="worker",
                task_id=task_records[index].id,
                session_id=session_id,
                messages=[Message.text("user", f"attempt {index}")],
            )

        def execution(index: int) -> WorkAttemptExecutionRequest:
            return WorkAttemptExecutionRequest(
                admission_id=f"session-admission-owner-{backend}-{index}",
                claim_id=f"session-admission-owner-claim-{backend}-{index}",
                attempt_id=f"session-admission-owner-attempt-{backend}-{index}",
                interaction_id=f"session-admission-owner-interaction-{backend}-{index}",
                worker_id=f"session-admission-owner-worker-{backend}-{index}",
                generation=1,
                lease_seconds=300,
            )

        first = asyncio.create_task(app.admit_work_attempt(run(0), execution=execution(0)))
        await asyncio.wait_for(sessions.create_started.wait(), timeout=10)
        with pytest.raises(
            WorkAttemptAdmissionConflict,
            match="Session already has an unreleased",
        ):
            await app.admit_work_attempt(run(1), execution=execution(1))
        sessions.release_create.set()
        admitted = await first
        assert admitted.state is WorkAttemptAdmissionState.ACTIVE
        assert admitted.session_id == session_id
        untouched = await tasks.load_task(task_records[1].id)
        assert untouched is not None
        assert untouched.status is TaskStatus.PENDING
        assert untouched.session_id is None
        assert untouched.worker_id is None
        assert await tasks.load_work_attempt_admission(execution(1).admission_id) is None
        assert provider.requests == []
        if isinstance(tasks, SQLiteTaskStore):
            await tasks.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_admission_keeps_queue_lease_time_separate_from_verified_work_clock(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        verified_now = datetime(2100, 1, 1, tzinfo=UTC)
        ownership_now = [datetime(2026, 8, 31, tzinfo=UTC)]
        store = (
            InMemoryTaskStore(
                clock=lambda: verified_now,
                ownership_clock=lambda: ownership_now[0],
            )
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "admission-queue-clock.db",
                clock=lambda: verified_now,
                ownership_clock=lambda: ownership_now[0],
            )
        )
        contract = _contract(contract_id=f"admission-queue-clock-{backend}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"admission-queue-clock-task-{backend}",
                type="verified-work",
                available_at=datetime(2099, 1, 1, tzinfo=UTC),
                work_contract=contract.reference(),
            )
        )
        worker_id = f"admission-queue-clock-worker-{backend}"
        claimed = await store.claim_task(worker_id)
        assert claimed is not None
        session_id = f"admission-queue-clock-session-{backend}"
        request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"admission-queue-clock-admission-{backend}",
            attempt_id=f"admission-queue-clock-attempt-{backend}",
            claim_id=f"admission-queue-clock-claim-{backend}",
            worker_id=worker_id,
            task_lease_expires_at=claimed.lease_expires_at,
        ).model_copy(update={"contract": contract.reference()})
        prepared = await store.prepare_work_attempt_admission(request)
        assert prepared.claim.claimed_at == ownership_now[0]
        assert prepared.claim.lease_expires_at == ownership_now[0] + timedelta(minutes=5)
        assert prepared.prepared_at == ownership_now[0]

        active = await store.activate_work_attempt_admission(
            WorkAttemptAdmissionActivate(
                admission_id=prepared.admission_id,
                claim_id=prepared.claim.claim_id,
                prepare_request_sha256=prepared.prepare_request_sha256,
                session_evidence_sha256=_digest("store-time-admission-evidence"),
            )
        )
        assert active.attempt is not None
        assert active.attempt.started_at == verified_now

        renewal = WorkAttemptExecutionClaimRequest(
            admission_id=active.admission_id,
            claim_id=active.claim.claim_id,
            worker_id=active.claim.worker_id,
            execution_owner_id=active.claim.execution_owner_id,
            generation=active.claim.generation,
            lease_seconds=300,
        )
        assert await store.renew_work_attempt_execution_claim(renewal) == active

        ownership_now[0] += timedelta(minutes=5, seconds=1)
        expired_proposal_request = AdmittedCompletionProposalRequest(
            admission_id=active.admission_id,
            claim_id=active.claim.claim_id,
            execution_owner_id=active.claim.execution_owner_id,
            generation=active.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id=f"admission-queue-clock-expired-proposal-{backend}",
                attempt_id=active.attempt_id,
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )
        with pytest.raises(WorkAttemptExecutionClaimLost, match="expired"):
            await store.submit_admitted_completion_proposal(expired_proposal_request)
        assert (
            await store.load_completion_proposal(expired_proposal_request.proposal.proposal_id)
            is None
        )

        recovered = await store.claim_work_attempt_recovery(
            renewal.model_copy(
                update={
                    "claim_id": f"admission-queue-clock-recovery-{backend}",
                    "worker_id": f"admission-queue-clock-recovery-worker-{backend}",
                    "execution_owner_id": f"admission-queue-clock-recovery-owner-{backend}",
                    "generation": 2,
                }
            )
        )
        assert recovered.state is WorkAttemptAdmissionState.RECOVERING
        assert recovered.claim.claimed_at == ownership_now[0]
        assert recovered.claim.generation == 2
        recovered = await store.activate_work_attempt_recovery(
            WorkAttemptRecoveryActivate(
                admission_id=recovered.admission_id,
                claim_id=recovered.claim.claim_id,
                generation=recovered.claim.generation,
                recovery_evidence_sha256=_digest(f"admission-queue-clock-recovery-{backend}"),
            )
        )
        proposal = await store.submit_admitted_completion_proposal(
            AdmittedCompletionProposalRequest(
                admission_id=recovered.admission_id,
                claim_id=recovered.claim.claim_id,
                execution_owner_id=recovered.claim.execution_owner_id,
                generation=recovered.claim.generation,
                proposal=CompletionProposalCreate(
                    proposal_id=f"admission-queue-clock-proposal-{backend}",
                    attempt_id=recovered.attempt_id,
                    result=_result_reference(),
                    evidence_references=(_artifact_evidence(),),
                ),
            )
        )
        assert proposal.proposed_at == verified_now
        if isinstance(store, SQLiteTaskStore):
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_admission_rejects_expired_queue_lease_despite_behind_verified_work_clock(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        verified_now = datetime(2000, 1, 1, tzinfo=UTC)
        store = (
            InMemoryTaskStore(clock=lambda: verified_now)
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "expired-admission-queue-clock.db",
                clock=lambda: verified_now,
            )
        )
        contract = _contract(contract_id=f"expired-admission-queue-clock-{backend}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"expired-admission-queue-clock-task-{backend}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        worker_id = f"expired-admission-queue-clock-worker-{backend}"
        claimed = await store.claim_task(worker_id)
        assert claimed is not None
        expired_at = datetime.now(UTC) - timedelta(seconds=1)
        if isinstance(store, InMemoryTaskStore):
            async with store._lock:
                current = store._require_task(task.id)
                store._store_task(current.model_copy(update={"lease_expires_at": expired_at}))
        else:
            async with store._lock:
                with store._connection:
                    store._connection.execute(
                        "UPDATE cayu_tasks SET lease_expires_at = ? WHERE id = ?",
                        (sqlite_records.format_datetime(expired_at), task.id),
                    )
        session_id = f"expired-admission-queue-clock-session-{backend}"
        request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"expired-admission-queue-clock-admission-{backend}",
            attempt_id=f"expired-admission-queue-clock-attempt-{backend}",
            claim_id=f"expired-admission-queue-clock-claim-{backend}",
            worker_id=worker_id,
            task_lease_expires_at=expired_at,
        ).model_copy(update={"contract": contract.reference()})
        with pytest.raises(TaskClaimLost, match="expired"):
            await store.prepare_work_attempt_admission(request)
        untouched = await store.load_task(task.id)
        assert untouched is not None
        assert untouched.worker_id == worker_id
        assert await store.load_work_attempt_admission(request.admission_id) is None
        if isinstance(store, SQLiteTaskStore):
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_admission_rejects_prior_lease_after_same_worker_reclaims_task(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        ownership_now = [datetime(2026, 9, 3, tzinfo=UTC)]
        store = (
            InMemoryTaskStore(ownership_clock=lambda: ownership_now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "admission-same-worker-reclaim.db",
                ownership_clock=lambda: ownership_now[0],
            )
        )
        contract = _contract(contract_id=f"same-worker-reclaim-{backend}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"same-worker-reclaim-task-{backend}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        worker_id = f"same-worker-reclaim-worker-{backend}"
        first_claim = await store.claim_task(worker_id, lease_seconds=1)
        assert first_claim is not None
        session_id = f"same-worker-reclaim-session-{backend}"
        stale_request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"same-worker-reclaim-admission-{backend}",
            attempt_id=f"same-worker-reclaim-attempt-{backend}",
            claim_id=f"same-worker-reclaim-claim-{backend}",
            worker_id=worker_id,
            task_lease_expires_at=first_claim.lease_expires_at,
        ).model_copy(update={"contract": contract.reference()})

        ownership_now[0] += timedelta(seconds=2)
        assert [reclaimed.id for reclaimed in await store.reclaim_expired()] == [task.id]
        successor_claim = await store.claim_task(worker_id, lease_seconds=30)
        assert successor_claim is not None
        assert successor_claim.lease_expires_at != first_claim.lease_expires_at

        with pytest.raises(TaskClaimLost, match="lease"):
            await store.prepare_work_attempt_admission(stale_request)
        assert await store.load_task(task.id) == successor_claim
        assert await store.load_work_attempt_admission(stale_request.admission_id) is None
        if isinstance(store, SQLiteTaskStore):
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_work_attempt_admission_is_exact_and_claim_fenced(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "admission.db")
        )
        contract = _contract()
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id="contract-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        session_id = "contract-session"
        request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
        )

        with pytest.raises(WorkAttemptAdmissionConflict, match="Continuation admission"):
            await store.prepare_work_attempt_admission(
                request.model_copy(
                    update={
                        "kind": "continuation",
                        "predecessor_admission_id": "missing-predecessor-admission",
                    }
                )
            )
        untouched = await store.load_task(task.id)
        assert untouched is not None
        assert untouched.status is TaskStatus.PENDING

        prepared = await store.prepare_work_attempt_admission(request)
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        assert prepared.attempt is None
        assert await store.prepare_work_attempt_admission(request) == prepared
        reserved = await store.load_task(task.id)
        assert reserved is not None
        assert reserved.status is TaskStatus.RUNNING
        assert reserved.session_id == session_id
        assert reserved.session_instance_id == request.session_invocation.session_instance_id
        assert reserved.worker_id == request.worker_id

        with pytest.raises(WorkAttemptAdmissionConflict, match="runtime-owned"):
            await store.begin_work_attempt(
                WorkAttemptCreate(
                    attempt_id="bypass-attempt",
                    task_id=task.id,
                    session_id=session_id,
                    contract=contract.reference(),
                    execution_profile_fingerprint=_digest("worker-profile"),
                    worker_id=request.worker_id,
                )
            )

        with pytest.raises(WorkAttemptAdmissionConflict, match="another request"):
            await store.prepare_work_attempt_admission(
                request.model_copy(update={"interaction_id": "conflicting-interaction"})
            )

        activation = WorkAttemptAdmissionActivate(
            admission_id=request.admission_id,
            claim_id=request.claim_id,
            prepare_request_sha256=prepared.prepare_request_sha256,
            session_evidence_sha256=_digest("session-admission-evidence"),
        )
        admitted = await store.activate_work_attempt_admission(activation)
        assert admitted.state is WorkAttemptAdmissionState.ACTIVE
        assert admitted.attempt is not None
        assert admitted.attempt.ordinal == 1
        assert await store.activate_work_attempt_admission(activation) == admitted

        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.heartbeat(
                task.id,
                request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.release_attached_task_worker(
                task.id,
                request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.pause_task(task.id, reason="ordinary-pause")
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.block_task(task.id, reason="ordinary-block")
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.mark_task_needs_attention(task.id, reason="ordinary-attention")
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.resume_task(task.id)
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.cancel_task(task.id)
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.complete_task(
                task.id,
                _task_result(),
                worker_id=request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.fail_task(
                task.id,
                {"message": "ordinary worker failure"},
                worker_id=request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.terminalize_task(
                TaskTerminalizationRequest(
                    task_id=task.id,
                    worker_id=request.worker_id,
                    idempotency_key="ordinary-terminalization",
                    kind=TaskTerminalKind.FAILED,
                    error={"message": "stale failure"},
                )
            )

        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.submit_admitted_completion_proposal(
                AdmittedCompletionProposalRequest(
                    admission_id=admitted.admission_id,
                    claim_id=admitted.claim.claim_id,
                    execution_owner_id="conflicting-runtime-owner",
                    generation=admitted.claim.generation,
                    proposal=CompletionProposalCreate(
                        proposal_id="wrong-owner-proposal",
                        attempt_id=admitted.attempt_id,
                        result=_result_reference(),
                        evidence_references=(_artifact_evidence(),),
                    ),
                )
            )

        renewal = WorkAttemptExecutionClaimRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            worker_id=admitted.claim.worker_id,
            execution_owner_id=admitted.claim.execution_owner_id,
            generation=admitted.claim.generation,
            lease_seconds=301,
        )
        renewed = await store.renew_work_attempt_execution_claim(renewal)
        assert renewed.claim.claimed_at == admitted.claim.claimed_at
        assert renewed.claim.lease_expires_at >= admitted.claim.lease_expires_at

        proposal_request = AdmittedCompletionProposalRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            execution_owner_id=admitted.claim.execution_owner_id,
            generation=admitted.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id="proposal-1",
                attempt_id=admitted.attempt_id,
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )
        proposal = await store.submit_admitted_completion_proposal(proposal_request)
        assert proposal.attempt_id == admitted.attempt_id
        assert await store.submit_admitted_completion_proposal(proposal_request) == proposal
        with pytest.raises(WorkCompletionConflict, match="proposal replay"):
            await store.submit_admitted_completion_proposal(
                proposal_request.model_copy(
                    update={
                        "proposal": proposal_request.proposal.model_copy(
                            update={"result": _result_reference("changed")}
                        )
                    }
                )
            )
        released = await store.load_work_attempt_admission(admitted.admission_id)
        assert released is not None
        assert released.state is WorkAttemptAdmissionState.RELEASED
        released_task = await store.load_task(task.id)
        assert released_task is not None
        assert released_task.session_instance_id == request.session_invocation.session_instance_id
        assert released_task.worker_id is None
        assert released_task.lease_expires_at is None

        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.complete_task(task.id, _task_result())
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.fail_task(task.id, {"message": "stale failure"})
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.cancel_task(task.id, {"message": "stale cancellation"})
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.pause_task(task.id, reason="stale pause")
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.block_task(task.id, reason="stale block")
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.mark_task_needs_attention(task.id, reason="stale attention")
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.resume_task(task.id)
        with pytest.raises(TaskClaimLost):
            await store.complete_task(
                task.id,
                _task_result(),
                worker_id=request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(TaskClaimLost):
            await store.fail_task(
                task.id,
                {"message": "stale worker failure"},
                worker_id=request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.terminalize_task(
                TaskTerminalizationRequest(
                    task_id=task.id,
                    worker_id=request.worker_id,
                    idempotency_key="post-proposal-terminalization",
                    kind=TaskTerminalKind.FAILED,
                    error={"message": "stale terminalization"},
                )
            )
        with pytest.raises(TaskClaimLost):
            await store.heartbeat(
                task.id,
                request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(TaskClaimLost):
            await store.release_task(
                task.id,
                request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        with pytest.raises(TaskClaimLost):
            await store.release_attached_task_worker(
                task.id,
                request.worker_id,
                lease_expires_at=reserved.lease_expires_at,
            )
        assert await store.load_task(task.id) == released_task
        assert await store.submit_admitted_completion_proposal(proposal_request) == proposal

        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.renew_work_attempt_execution_claim(renewal)

    asyncio.run(scenario())


def test_public_admission_persists_incarnation_through_result_resolution() -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="result-incarnation",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        contract = _contract(contract_id="result-incarnation-contract")

        admitted = await app.admit_work_attempt(run, execution=execution)
        session = await sessions.load(admitted.session_id)
        task = await tasks.load_task(admitted.task_id)
        assert session is not None
        assert task is not None
        assert task.session_instance_id == session.instance_id
        assert task.session_instance_id == admitted.session_invocation.session_instance_id

        proposal = await app.submit_work_attempt_proposal(
            WorkAttemptProposalRequest(
                admission_id=admitted.admission_id,
                claim_id=admitted.claim.claim_id,
                generation=admitted.claim.generation,
                proposal=CompletionProposalCreate(
                    proposal_id="result-incarnation-proposal",
                    attempt_id=admitted.attempt_id,
                    result=_result_reference(),
                    evidence_references=(_artifact_evidence(),),
                ),
            )
        )
        verifier_claim = await _claim_completion_verification(
            tasks,
            CompletionVerificationClaimRequest(
                claim_id="result-incarnation-verifier-claim",
                proposal_id=proposal.proposal_id,
                worker_id="result-incarnation-verifier-worker",
                verifier=contract.verifier,
                verifier_profile_fingerprint=_verifier_profile_fingerprint(contract.verifier),
            ),
        )
        decision = await tasks.record_completion_decision(
            _accepted_decision(
                proposal_id=proposal.proposal_id,
                claim_id=verifier_claim.claim_id,
                worker_id=verifier_claim.worker_id,
            ).model_copy(update={"decision_id": "result-incarnation-decision"})
        )
        app.register_completion_result_resolver(
            contract.result_resolver,
            _AdmissionResultResolver(),
        )

        completed = await app.resolve_completion_result(
            CompletionResultResolutionRequest(
                task_id=task.id,
                decision_id=decision.decision_id,
                idempotency_key="result-incarnation-resolution",
            )
        )

        assert completed.status is TaskStatus.COMPLETED
        assert completed.result == _task_result()
        assert completed.session_instance_id == session.instance_id

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("phase", ["prepare", "active-replay"])
def test_admission_activation_rejects_task_session_incarnation_drift(
    backend: str,
    phase: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / f"incarnation-drift-{phase}.db")
        )
        contract = _contract(contract_id=f"incarnation-drift-{backend}-{phase}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"incarnation-drift-task-{backend}-{phase}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        session_id = f"incarnation-drift-session-{backend}-{phase}"
        request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"incarnation-drift-admission-{backend}-{phase}",
            attempt_id=f"incarnation-drift-attempt-{backend}-{phase}",
            claim_id=f"incarnation-drift-claim-{backend}-{phase}",
        ).model_copy(update={"contract": contract.reference()})
        prepared = await store.prepare_work_attempt_admission(request)
        activation = WorkAttemptAdmissionActivate(
            admission_id=prepared.admission_id,
            claim_id=prepared.claim.claim_id,
            prepare_request_sha256=prepared.prepare_request_sha256,
            session_evidence_sha256=_digest(f"incarnation-drift-evidence-{phase}"),
        )
        if phase == "active-replay":
            assert (
                await store.activate_work_attempt_admission(activation)
            ).state is WorkAttemptAdmissionState.ACTIVE

        attached = await store.load_task(task.id)
        assert attached is not None
        drifted = attached.model_copy(
            update={"session_instance_id": "00000000-0000-4000-8000-000000000099"}
        )
        if isinstance(store, InMemoryTaskStore):
            store._store_task(drifted)
        else:
            with store._connection:
                store._connection.execute(
                    "UPDATE cayu_tasks SET session_instance_id = ? WHERE id = ?",
                    (drifted.session_instance_id, task.id),
                )

        with pytest.raises(
            WorkAttemptExecutionClaimLost,
            match="exact task-session authority",
        ):
            await store.activate_work_attempt_admission(activation)

        unchanged = await store.load_work_attempt_admission(prepared.admission_id)
        assert unchanged is not None
        assert unchanged.state is (
            WorkAttemptAdmissionState.PREPARING
            if phase == "prepare"
            else WorkAttemptAdmissionState.ACTIVE
        )
        if isinstance(store, SQLiteTaskStore):
            await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_cancelled_admission_waiter_cannot_publish_delayed_authority(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        store = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "cancelled-admission.db")
        )
        contract = _contract(contract_id=f"cancelled-admission-{backend}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"cancelled-admission-task-{backend}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        session_id = f"cancelled-admission-session-{backend}"
        request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"cancelled-admission-{backend}",
            attempt_id=f"cancelled-attempt-{backend}",
            claim_id=f"cancelled-claim-{backend}",
        ).model_copy(update={"contract": contract.reference()})

        await store._lock.acquire()
        pending = asyncio.create_task(store.prepare_work_attempt_admission(request))
        await asyncio.sleep(0)
        pending.cancel()
        assert pending.cancelling() == 1
        store._lock.release()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert pending.cancelled()
        assert await store.load_work_attempt_admission(request.admission_id) is None
        unchanged = await store.load_task(task.id)
        assert unchanged is not None
        assert unchanged.status is TaskStatus.PENDING
        assert unchanged.worker_id is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_expired_preparation_owner_is_replaced_before_publication(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "prepared-replacement.db",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        contract = _contract(contract_id=f"prepared-replacement-{backend}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"prepared-replacement-task-{backend}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        session_id = f"prepared-replacement-session-{backend}"
        prepare = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"prepared-replacement-admission-{backend}",
            attempt_id=f"prepared-replacement-attempt-{backend}",
            claim_id=f"prepared-replacement-claim-1-{backend}",
        ).model_copy(
            update={
                "contract": contract.reference(),
                "lease_seconds": 1,
            }
        )
        prepared = await store.prepare_work_attempt_admission(prepare)
        now[0] += timedelta(seconds=2)
        with pytest.raises(WorkAttemptExecutionClaimLost, match="expired"):
            await store.claim_work_attempt_recovery(
                WorkAttemptExecutionClaimRequest(
                    admission_id=prepared.admission_id,
                    claim_id=prepared.claim.claim_id,
                    worker_id=prepared.claim.worker_id,
                    execution_owner_id=prepared.claim.execution_owner_id,
                    generation=prepared.claim.generation,
                    lease_seconds=1,
                )
            )
        with pytest.raises(WorkAttemptAdmissionConflict, match="claim identity"):
            await store.claim_work_attempt_recovery(
                WorkAttemptExecutionClaimRequest(
                    admission_id=prepared.admission_id,
                    claim_id=prepared.claim.claim_id,
                    worker_id=f"prepared-replacement-worker-reused-{backend}",
                    execution_owner_id=f"prepared-replacement-owner-reused-{backend}",
                    generation=2,
                    lease_seconds=300,
                )
            )
        replacement_request = WorkAttemptExecutionClaimRequest(
            admission_id=prepared.admission_id,
            claim_id=f"prepared-replacement-claim-2-{backend}",
            worker_id=f"prepared-replacement-worker-2-{backend}",
            execution_owner_id=f"prepared-replacement-owner-2-{backend}",
            generation=2,
            lease_seconds=300,
        )
        replaced = await store.claim_work_attempt_recovery(replacement_request)
        assert replaced.state is WorkAttemptAdmissionState.PREPARING
        assert replaced.attempt is None
        assert replaced.claim.generation == 2
        assert await store.claim_work_attempt_recovery(replacement_request) == replaced
        active = await store.activate_work_attempt_admission(
            WorkAttemptAdmissionActivate(
                admission_id=replaced.admission_id,
                claim_id=replaced.claim.claim_id,
                prepare_request_sha256=replaced.prepare_request_sha256,
                session_evidence_sha256=_digest(f"prepared-replacement-evidence-{backend}"),
            )
        )
        assert active.state is WorkAttemptAdmissionState.ACTIVE
        assert active.attempt is not None

    asyncio.run(scenario())


@pytest.mark.parametrize("ordinary_operation", ["heartbeat", "cancel"])
def test_sqlite_ordinary_task_mutation_cannot_cross_admission_publication(
    ordinary_operation: str,
    tmp_path,
) -> None:
    path = tmp_path / f"sqlite-admission-race-{ordinary_operation}.db"

    async def scenario() -> None:
        store = SQLiteTaskStore(path)
        contract = _contract(contract_id=f"sqlite-race-{ordinary_operation}")
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id=f"sqlite-race-task-{ordinary_operation}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        worker_id = f"sqlite-race-worker-{ordinary_operation}"
        claimed = await store.claim_task(worker_id)
        assert claimed is not None
        assert claimed.id == task.id
        session_id = f"sqlite-race-session-{ordinary_operation}"
        prepare = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id=f"sqlite-race-admission-{ordinary_operation}",
            attempt_id=f"sqlite-race-attempt-{ordinary_operation}",
            claim_id=f"sqlite-race-claim-{ordinary_operation}",
            worker_id=worker_id,
            task_lease_expires_at=claimed.lease_expires_at,
            execution_owner_id=f"sqlite-race-owner-{ordinary_operation}",
        ).model_copy(update={"contract": contract.reference()})

        publication_done = ThreadEvent()
        publication_started = False
        publication_errors: list[BaseException] = []
        published: list[WorkAttemptAdmission] = []
        publication_thread: Thread | None = None

        def publish_admission() -> None:
            async def publish() -> None:
                competing = SQLiteTaskStore(path, schema_mode=SchemaMode.VALIDATE)
                try:
                    published.append(await competing.prepare_work_attempt_admission(prepare))
                except BaseException as exc:
                    publication_errors.append(exc)
                finally:
                    await competing.close()

            try:
                asyncio.run(publish())
            finally:
                publication_done.set()

        expected_update_fragment = (
            "SET lease_expires_at" if ordinary_operation == "heartbeat" else "SET status_reason ="
        )

        def interleave_after_ordinary_preflight(statement: str) -> None:
            nonlocal publication_started, publication_thread
            normalized = " ".join(statement.split())
            if (
                publication_started
                or not normalized.startswith("UPDATE cayu_tasks")
                or expected_update_fragment not in normalized
            ):
                return
            publication_started = True
            publication_thread = Thread(target=publish_admission, daemon=True)
            publication_thread.start()

        if ordinary_operation == "heartbeat":
            store._connection.set_trace_callback(interleave_after_ordinary_preflight)
            try:
                renewed = await store.heartbeat(
                    task.id,
                    worker_id,
                    lease_expires_at=claimed.lease_expires_at,
                )
                assert renewed.worker_id == worker_id
            finally:
                store._connection.set_trace_callback(None)
                if publication_thread is not None:
                    publication_thread.join(timeout=10)
        else:
            publication_started = True
            publication_thread = Thread(target=publish_admission, daemon=True)
            publication_thread.start()
            assert await asyncio.to_thread(publication_done.wait, 10)
            with pytest.raises(WorkAttemptExecutionClaimLost):
                await store.cancel_task(task.id)
            if publication_thread is not None:
                publication_thread.join(timeout=10)

        assert publication_started
        durable_task = await store.load_task(task.id)
        assert durable_task is not None
        if ordinary_operation == "heartbeat":
            assert len(publication_errors) == 1
            assert isinstance(publication_errors[0], TaskClaimLost)
            assert published == []
            assert durable_task.status is TaskStatus.CLAIMED
            assert durable_task.session_id is None
            assert durable_task.worker_id == worker_id
            assert durable_task.lease_expires_at != claimed.lease_expires_at
        else:
            assert publication_errors == []
            assert len(published) == 1
            admission = published[0]
            assert admission.state is WorkAttemptAdmissionState.PREPARING
            assert durable_task.status is TaskStatus.RUNNING
            assert durable_task.session_id == admission.session_id
            assert durable_task.worker_id == admission.claim.worker_id
            assert durable_task.lease_expires_at == admission.claim.lease_expires_at
        await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_work_attempt_recovery_requires_expiry_and_positive_activation(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "recovery-admission.db",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        contract = _contract()
        await store.publish_work_contract(contract)
        task = await store.create_task(
            TaskCreate(
                task_id="recover-contract-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        session_id = "recover-contract-session"
        request = _prepare_request(
            task_id=task.id,
            session_id=session_id,
            session_invocation=await task_backed_session_invocation(
                store,
                task.id,
                session_id,
            ),
            admission_id="recover-admission",
            attempt_id="recover-attempt",
            claim_id="recover-claim-1",
        )
        prepared = await store.prepare_work_attempt_admission(request)
        active = await store.activate_work_attempt_admission(
            WorkAttemptAdmissionActivate(
                admission_id=request.admission_id,
                claim_id=request.claim_id,
                prepare_request_sha256=prepared.prepare_request_sha256,
                session_evidence_sha256=_digest("initial-session-evidence"),
            )
        )
        replacement_request = WorkAttemptExecutionClaimRequest(
            admission_id=active.admission_id,
            claim_id="recover-claim-2",
            worker_id="worker-2",
            execution_owner_id="runtime-owner-2",
            generation=2,
            lease_seconds=1,
        )
        with pytest.raises(WorkAttemptExecutionClaimLost, match="still owns"):
            await store.claim_work_attempt_recovery(replacement_request)

        now[0] += timedelta(seconds=301)
        recovering = await store.claim_work_attempt_recovery(replacement_request)
        assert recovering.state is WorkAttemptAdmissionState.RECOVERING
        assert recovering.attempt == active.attempt
        assert recovering.interaction_id == active.interaction_id
        now[0] += timedelta(seconds=2)
        with pytest.raises(WorkAttemptExecutionClaimLost, match="recovery claim expired"):
            await store.claim_work_attempt_recovery(replacement_request)
        final_replacement_request = WorkAttemptExecutionClaimRequest(
            admission_id=active.admission_id,
            claim_id="recover-claim-3",
            worker_id="worker-3",
            execution_owner_id="runtime-owner-3",
            generation=3,
            lease_seconds=300,
        )
        recovering = await store.claim_work_attempt_recovery(final_replacement_request)
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await store.activate_work_attempt_recovery(
                WorkAttemptRecoveryActivate(
                    admission_id=recovering.admission_id,
                    claim_id="recover-claim-2",
                    generation=2,
                    recovery_evidence_sha256=_digest("stale-session-recovery"),
                )
            )

        recovery_activation = WorkAttemptRecoveryActivate(
            admission_id=recovering.admission_id,
            claim_id=recovering.claim.claim_id,
            generation=3,
            recovery_evidence_sha256=_digest("quiescent-session-recovery"),
        )
        recovered = await store.activate_work_attempt_recovery(recovery_activation)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 3
        assert recovered.attempt_id == active.attempt_id

        attached = await store.load_task(task.id)
        assert attached is not None
        drifted_session_instance_id = "00000000-0000-4000-8000-000000000099"
        if isinstance(store, InMemoryTaskStore):
            store._store_task(
                attached.model_copy(update={"session_instance_id": drifted_session_instance_id})
            )
        else:
            with store._connection:
                store._connection.execute(
                    "UPDATE cayu_tasks SET session_instance_id = ? WHERE id = ?",
                    (drifted_session_instance_id, task.id),
                )
        with pytest.raises(
            WorkAttemptExecutionClaimLost,
            match="exact task-session authority",
        ):
            await store.activate_work_attempt_recovery(recovery_activation)
        if isinstance(store, InMemoryTaskStore):
            store._store_task(attached)
        else:
            with store._connection:
                store._connection.execute(
                    "UPDATE cayu_tasks SET session_instance_id = ? WHERE id = ?",
                    (attached.session_instance_id, task.id),
                )

        recovered_proposal_request = AdmittedCompletionProposalRequest(
            admission_id=recovered.admission_id,
            claim_id=recovered.claim.claim_id,
            execution_owner_id=recovered.claim.execution_owner_id,
            generation=recovered.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id=f"recovered-proposal-{backend}",
                attempt_id=recovered.attempt_id,
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )
        recovered_proposal = await store.submit_admitted_completion_proposal(
            recovered_proposal_request
        )
        assert (
            await store.submit_admitted_completion_proposal(recovered_proposal_request)
            == recovered_proposal
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["prepare", "activation"])
def test_public_admission_rejects_conflicting_extension_receipts(fault: str) -> None:
    async def scenario() -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = InMemorySessionStore()
        tasks = _ConflictingWorkAttemptResultStore(clock=lambda: now, ownership_clock=lambda: now)
        setattr(tasks, f"forge_{fault}", True)
        sink = InMemoryEventSink()
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id=f"conflicting-{fault}-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id=f"conflicting-{fault}-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id=f"conflicting-{fault}-session",
            messages=[Message.text("user", "Prepare exact governed work.")],
        )
        execution = WorkAttemptExecutionRequest(
            admission_id=f"conflicting-{fault}-admission",
            claim_id=f"conflicting-{fault}-claim",
            attempt_id=f"conflicting-{fault}-attempt",
            interaction_id=f"conflicting-{fault}-interaction",
            worker_id=f"conflicting-{fault}-worker",
            generation=1,
            lease_seconds=300,
        )

        with pytest.raises(RuntimeError, match="returned conflicting authority"):
            await app.admit_work_attempt(run, execution=execution)

        durable = await tasks.load_work_attempt_admission(execution.admission_id)
        assert durable is not None
        if fault == "prepare":
            assert durable.prepare_request_sha256 != _digest("forged-prepare-result")
        else:
            assert durable.source_request_sha256 != _digest("forged-activation-result")
        assert durable.state is (
            WorkAttemptAdmissionState.PREPARING
            if fault == "prepare"
            else WorkAttemptAdmissionState.ACTIVE
        )
        setattr(tasks, f"forge_{fault}", False)
        admitted = await app.admit_work_attempt(run, execution=execution)
        assert admitted == await tasks.load_work_attempt_admission(execution.admission_id)
        assert admitted.state is WorkAttemptAdmissionState.ACTIVE
        assert len(sink.events) == 1

    asyncio.run(scenario())


def test_public_renewal_and_proposal_reject_conflicting_extension_receipts() -> None:
    async def scenario() -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = InMemorySessionStore()
        tasks = _ConflictingWorkAttemptResultStore(clock=lambda: now, ownership_clock=lambda: now)
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="conflicting-public-result-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="conflicting-public-result-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        admitted = await app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id="conflicting-public-result-session",
                messages=[Message.text("user", "Produce the governed result.")],
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id="conflicting-public-result-admission",
                claim_id="conflicting-public-result-claim",
                attempt_id="conflicting-public-result-attempt",
                interaction_id="conflicting-public-result-interaction",
                worker_id="conflicting-public-result-worker",
                generation=1,
                lease_seconds=300,
            ),
        )

        renewal = WorkAttemptClaimRenewalRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            worker_id=admitted.claim.worker_id,
            generation=admitted.claim.generation,
            lease_seconds=301,
        )
        tasks.forge_renewal_lease = True
        # The claim model now rejects an expiry inconsistent with its durable
        # renewal evidence before the outer response comparison.
        with pytest.raises(RuntimeError, match="invalid work-attempt authority"):
            await app.renew_work_attempt_claim(renewal)
        tasks.forge_renewal_lease = False
        tasks.forge_renewal = True
        with pytest.raises(RuntimeError, match="returned conflicting authority"):
            await app.renew_work_attempt_claim(renewal)
        durable_renewal = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert durable_renewal is not None
        tasks.forge_renewal = False
        assert await app.renew_work_attempt_claim(renewal) == durable_renewal

        proposal_request = WorkAttemptProposalRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            generation=admitted.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id="conflicting-public-result-proposal",
                attempt_id=admitted.attempt_id,
                result=_result_reference("expected-result"),
                evidence_references=(_artifact_evidence(),),
            ),
        )
        tasks.forge_proposal = True
        with pytest.raises(RuntimeError, match="conflicting completion proposal"):
            await app.submit_work_attempt_proposal(proposal_request)
        tasks.forge_proposal = False
        proposal = await app.submit_work_attempt_proposal(proposal_request)
        assert proposal.result == proposal_request.proposal.result
        assert proposal.evidence_references == proposal_request.proposal.evidence_references

    asyncio.run(scenario())


def test_public_renewal_accepts_a_concurrent_extension_past_its_stale_snapshot() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _RacingWorkAttemptRenewalStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        app, run, execution = await _configured_public_initial_admission(
            prefix="concurrent-renewal",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)
        renewal = WorkAttemptClaimRenewalRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            worker_id=admitted.claim.worker_id,
            generation=admitted.claim.generation,
            lease_seconds=2,
        )

        tasks.block_next_renewal = True
        stale_renewal = asyncio.create_task(app.renew_work_attempt_claim(renewal))
        await tasks.renewal_started.wait()
        now[0] += timedelta(milliseconds=500)
        first = await app.renew_work_attempt_claim(renewal)
        now[0] += timedelta(seconds=1)
        tasks.release_renewal.set()
        second = await stale_renewal

        durable = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert durable is not None
        assert first.claim.lease_expires_at < second.claim.lease_expires_at
        assert second == durable

    asyncio.run(scenario())


def test_restarted_proposal_retry_replays_when_release_wins_after_lookup() -> None:
    async def scenario() -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = InMemorySessionStore()
        tasks = _RacingWorkAttemptProposalStore(clock=lambda: now, ownership_clock=lambda: now)
        owner_app, run, execution = await _configured_public_initial_admission(
            prefix="concurrent-proposal-replay",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        admitted = await owner_app.admit_work_attempt(run, execution=execution)
        restarted_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        proposal_request = WorkAttemptProposalRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            generation=admitted.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id="concurrent-proposal-replay-proposal",
                attempt_id=admitted.attempt_id,
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )

        tasks.block_next_proposal = True
        stale_retry = asyncio.create_task(
            restarted_app.submit_work_attempt_proposal(proposal_request)
        )
        await tasks.proposal_started.wait()
        winner = await owner_app.submit_work_attempt_proposal(proposal_request)
        tasks.release_proposal.set()
        replay = await stale_retry

        assert replay == winner
        released = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert released is not None
        assert released.state is WorkAttemptAdmissionState.RELEASED

    asyncio.run(scenario())


def test_malformed_public_work_attempt_requests_are_secret_safe_across_diagnostics(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "malformed-public-work-attempt-secret"

    async def scenario() -> list[BaseException]:
        app = CayuApp(
            secret_redactor=SecretRedactor(secret),
            enable_logging=False,
        )
        run = RunRequest(
            agent_name="worker",
            task_id="malformed-public-task",
            session_id="malformed-public-session",
            messages=[Message.text("user", "Validate this request.")],
        )
        execution = WorkAttemptExecutionRequest(
            admission_id="malformed-public-admission",
            claim_id="malformed-public-claim",
            attempt_id="malformed-public-attempt",
            interaction_id="malformed-public-interaction",
            worker_id="malformed-public-worker",
            generation=1,
            lease_seconds=300,
        )
        renewal = WorkAttemptClaimRenewalRequest(
            admission_id="malformed-public-admission",
            claim_id="malformed-public-claim",
            worker_id="malformed-public-worker",
            generation=1,
            lease_seconds=300,
        )
        recovery = WorkAttemptRecoveryRequest(
            admission_id="malformed-public-admission",
            claim_id="malformed-public-recovery-claim",
            worker_id="malformed-public-recovery-worker",
            generation=2,
            lease_seconds=300,
        )
        proposal = WorkAttemptProposalRequest(
            admission_id="malformed-public-admission",
            claim_id="malformed-public-claim",
            generation=1,
            proposal=CompletionProposalCreate(
                proposal_id="malformed-public-proposal",
                attempt_id="malformed-public-attempt",
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )

        errors: list[BaseException] = []
        cases = (
            (run.model_copy(), execution.model_copy()),
            (run.model_copy(), execution.model_copy()),
        )
        object.__setattr__(cases[0][0], "messages", [secret])
        object.__setattr__(cases[1][1], "generation", secret)
        object.__setattr__(renewal, "generation", secret)
        object.__setattr__(recovery, "generation", secret)
        object.__setattr__(proposal, "generation", secret)
        operations = (
            app.admit_work_attempt(cases[0][0], execution=cases[0][1]),
            app.admit_work_attempt(cases[1][0], execution=cases[1][1]),
            app.renew_work_attempt_claim(renewal),
            app.recover_work_attempt(recovery),
            app.submit_work_attempt_proposal(proposal),
        )
        for operation in operations:
            try:
                await operation
            except (TypeError, ValueError, RuntimeError) as error:
                errors.append(error)
            else:  # pragma: no cover - safety assertion
                raise AssertionError("Malformed work-attempt request was accepted.")
        return errors

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        errors = asyncio.run(scenario())

    assert len(errors) == 5
    for error in errors:
        _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


@pytest.mark.parametrize("result_kind", ["task", "session", "checkpoint"])
def test_secret_bearing_work_attempt_store_results_are_diagnostic_safe(
    result_kind: str,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = f"secret-bearing-{result_kind}-result"

    async def scenario() -> BaseException:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = (
            _SecretBearingSessionCreationResult(secret)
            if result_kind == "session"
            else (
                _SecretBearingCheckpointResult(secret)
                if result_kind == "checkpoint"
                else InMemorySessionStore()
            )
        )
        tasks = (
            _SecretBearingTaskResultStore(secret, clock=lambda: now, ownership_clock=lambda: now)
            if result_kind == "task"
            else InMemoryTaskStore(clock=lambda: now, ownership_clock=lambda: now)
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix=f"secret-bearing-{result_kind}",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        if isinstance(tasks, _SecretBearingTaskResultStore):
            tasks.forge_task_result = True
        with pytest.raises(RuntimeError) as captured:
            await app.admit_work_attempt(run, execution=execution)
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_work_attempt_receipt_structure_does_not_conflict_with_equal_secret() -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="receipt-structure-secret-collision",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor("command_identity"),
        )
        admitted = await app.admit_work_attempt(run, execution=execution)
        assert admitted.state is WorkAttemptAdmissionState.ACTIVE
        assert await sessions.load(admitted.session_id) is not None

    asyncio.run(scenario())


def test_malformed_receipt_identity_is_diagnostic_safe_through_public_admission(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "malformed-receipt-provider-secret"

    async def scenario() -> BaseException:
        sessions = _MalformedReceiptIdentityCheckpointResult(secret)
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="malformed-receipt-identity",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        with pytest.raises(RuntimeError) as captured:
            await app.admit_work_attempt(run, execution=execution)
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_secret_bearing_historical_claim_is_diagnostic_safe_through_recovery(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "secret-bearing-historical-claim-result"

    async def scenario() -> BaseException:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _SecretBearingHistoricalClaimStore(
            secret, clock=lambda: now[0], ownership_clock=lambda: now[0]
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix="secret-bearing-historical-claim",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)
        await sessions.update_status(admitted.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(admitted.session_id)
        now[0] += timedelta(seconds=2)
        with pytest.raises(RuntimeError, match="pre-mutation recovery activation failure"):
            await app.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id="secret-bearing-historical-claim-2",
                    worker_id="secret-bearing-historical-worker-2",
                    generation=2,
                    lease_seconds=1,
                )
            )

        now[0] += timedelta(seconds=2)
        tasks.forge_historical_claim = True
        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            secret_redactor=SecretRedactor(secret),
            enable_logging=False,
        )
        with pytest.raises(WorkAttemptRecoveryRequired) as captured:
            await replacement.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id="secret-bearing-historical-claim-3",
                    worker_id="secret-bearing-historical-worker-3",
                    generation=3,
                    lease_seconds=300,
                )
            )
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_public_admission_exact_retry_accepts_concurrent_activation() -> None:
    async def scenario() -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = InMemorySessionStore()
        tasks = _RacingWorkAttemptClaimStore(clock=lambda: now, ownership_clock=lambda: now)
        app, run, execution = await _configured_public_initial_admission(
            prefix="concurrent-admission-replay",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        tasks.lose_next_prepare_ack = True
        with pytest.raises(RuntimeError, match="preparation acknowledgement loss"):
            await app.admit_work_attempt(run, execution=execution)

        tasks.block_next_claim = True
        stale_retry = asyncio.create_task(app.admit_work_attempt(run, execution=execution))
        await tasks.claim_started.wait()
        try:
            winner = await app.admit_work_attempt(run, execution=execution)
        finally:
            tasks.release_claim.set()
        replay = await stale_retry

        assert winner.state is WorkAttemptAdmissionState.ACTIVE
        assert replay == winner
        assert replay == await tasks.load_work_attempt_admission(execution.admission_id)

    asyncio.run(scenario())


def test_public_recovery_exact_retry_accepts_concurrent_activation() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _RacingWorkAttemptClaimStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        app, run, execution = await _configured_public_initial_admission(
            prefix="concurrent-recovery-replay",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)
        await sessions.update_status(admitted.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(admitted.session_id)
        now[0] += timedelta(seconds=2)
        recovery = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="concurrent-recovery-replay-claim-2",
            worker_id="concurrent-recovery-replay-worker-2",
            generation=2,
            lease_seconds=300,
        )

        tasks.block_next_claim = True
        stale_retry = asyncio.create_task(app.recover_work_attempt(recovery))
        await tasks.claim_started.wait()
        try:
            winner = await app.recover_work_attempt(recovery)
        finally:
            tasks.release_claim.set()
        replay = await stale_retry

        assert winner.state is WorkAttemptAdmissionState.ACTIVE
        assert replay == winner
        assert replay == await tasks.load_work_attempt_admission(admitted.admission_id)

    asyncio.run(scenario())


def test_public_claim_mutations_reject_released_extension_authority() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _IneligibleWorkAttemptTransitionStore(
            clock=lambda: now[0], ownership_clock=lambda: now[0]
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix="released-extension-authority",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)
        await app.submit_work_attempt_proposal(
            WorkAttemptProposalRequest(
                admission_id=admitted.admission_id,
                claim_id=admitted.claim.claim_id,
                generation=admitted.claim.generation,
                proposal=CompletionProposalCreate(
                    proposal_id="released-extension-authority-proposal",
                    attempt_id=admitted.attempt_id,
                    result=_result_reference(),
                    evidence_references=(_artifact_evidence(),),
                ),
            )
        )
        released = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert released is not None
        assert released.state is WorkAttemptAdmissionState.RELEASED
        source_session = await sessions.load(admitted.session_id)
        assert source_session is not None

        tasks.forge_ineligible_renewal = True
        with pytest.raises(RuntimeError, match="conflicting authority"):
            await app.renew_work_attempt_claim(
                WorkAttemptClaimRenewalRequest(
                    admission_id=admitted.admission_id,
                    claim_id=admitted.claim.claim_id,
                    worker_id=admitted.claim.worker_id,
                    generation=admitted.claim.generation,
                    lease_seconds=300,
                )
            )
        tasks.forge_ineligible_renewal = False

        now[0] += timedelta(seconds=2)
        tasks.forge_ineligible_recovery = True
        with pytest.raises(RuntimeError, match="conflicting authority"):
            await app.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id="released-extension-authority-claim-2",
                    worker_id="released-extension-authority-worker-2",
                    generation=2,
                    lease_seconds=300,
                )
            )

        assert await tasks.load_work_attempt_admission(admitted.admission_id) == released
        current_session = await sessions.load(admitted.session_id)
        assert current_session is not None
        assert current_session.status is source_session.status
        assert current_session.run_epoch == source_session.run_epoch

    asyncio.run(scenario())


def test_conflicting_extension_result_is_secret_safe_across_diagnostics(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = _digest("secret-bearing-work-attempt-result")

    async def scenario() -> BaseException:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        sessions = InMemorySessionStore()
        tasks = _ConflictingWorkAttemptResultStore(clock=lambda: now, ownership_clock=lambda: now)
        tasks.forge_prepare_sha256 = secret
        app, run, execution = await _configured_public_initial_admission(
            prefix="secret-extension-result",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        with pytest.raises(RuntimeError, match="conflicting authority") as captured:
            await app.admit_work_attempt(run, execution=execution)
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_session_authority_read_failure_is_detached_and_secret_safe(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "work-attempt-session-read-secret"

    async def scenario() -> BaseException:
        sessions = _FailWorkAttemptDeferredInputRead(secret)
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="failed-session-authority-read",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        with pytest.raises(RuntimeError) as captured:
            await app.admit_work_attempt(run, execution=execution)
        prepared = await tasks.load_work_attempt_admission(execution.admission_id)
        assert prepared is not None
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        assert await sessions.load(run.session_id) is not None
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_partial_task_store_capability_fails_before_any_admission_mutation() -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = _PartialWorkAttemptTaskStore()
        app = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        with pytest.raises(NotImplementedError, match="complete work-attempt admission contract"):
            await app.admit_work_attempt(
                RunRequest(
                    agent_name="worker",
                    task_id="partial-capability-task",
                    session_id="partial-capability-session",
                    messages=[Message.text("user", "Do not partially mutate admission state.")],
                ),
                execution=WorkAttemptExecutionRequest(
                    admission_id="partial-capability-admission",
                    claim_id="partial-capability-claim",
                    attempt_id="partial-capability-attempt",
                    interaction_id="partial-capability-interaction",
                    worker_id="partial-capability-worker",
                    generation=1,
                    lease_seconds=300,
                ),
            )
        assert tasks.prepare_calls == 0
        assert await sessions.load("partial-capability-session") is None

    asyncio.run(scenario())


def test_cancelled_interaction_fanout_settles_before_exact_retry_returns() -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore()
        sink = _BlockingWorkAttemptEventSink()
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="cancelled-fanout-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="cancelled-fanout-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id="cancelled-fanout-session",
            messages=[Message.text("user", "Deliver admission before returning authority.")],
        )
        execution = WorkAttemptExecutionRequest(
            admission_id="cancelled-fanout-admission",
            claim_id="cancelled-fanout-claim",
            attempt_id="cancelled-fanout-attempt",
            interaction_id="cancelled-fanout-interaction",
            worker_id="cancelled-fanout-worker",
            generation=1,
            lease_seconds=300,
        )
        owner = asyncio.create_task(app.admit_work_attempt(run, execution=execution))
        await sink.started.wait()
        owner.cancel("cancel while interaction event delivery is in flight")
        assert owner.cancelling() == 1
        await asyncio.sleep(0)
        assert not owner.done()

        retry = asyncio.create_task(app.admit_work_attempt(run, execution=execution))
        await asyncio.sleep(0.05)
        assert not retry.done()
        assert sink.events == []

        sink.release.set()
        replay = await retry
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert owner.cancelled()
        assert owner.cancelling() == 1
        assert replay.state is WorkAttemptAdmissionState.ACTIVE
        assert len(sink.events) == 1
        records = await sessions.query_events(
            EventQuery(
                session_id=replay.session_id,
                interaction_id=replay.interaction_id,
                event_type=EventType.INTERACTION_STARTED,
                limit=2,
            )
        )
        assert len(records) == 1
        delivered = await sessions.get_persisted_event_side_effect_delivery(
            session_id=records[0].event.session_id,
            event_id=records[0].event.id,
        )
        assert delivered is not None
        assert delivered.status.value == "delivered"

    asyncio.run(scenario())


def test_public_handoff_keeps_initial_replay_and_recovery_claims_live() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        renewed = asyncio.Event()

        class ObservedRenewalStore(InMemoryTaskStore):
            verified_work_mutations_are_cancellation_quiescent = True

            async def renew_work_attempt_execution_claim(self, request):
                result = await super().renew_work_attempt_execution_claim(request)
                renewed.set()
                return result

        sessions = _LeaseAdvancingWorkAttemptSessionStore(now, renewed)
        tasks = ObservedRenewalStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        sink = InMemoryEventSink()
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="live-handoff-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="live-handoff-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id="live-handoff-session",
            messages=[Message.text("user", "Keep the admission lease live during delivery.")],
        )
        execution = WorkAttemptExecutionRequest(
            admission_id="live-handoff-admission",
            claim_id="live-handoff-claim-1",
            attempt_id="live-handoff-attempt",
            interaction_id="live-handoff-interaction",
            worker_id="live-handoff-worker-1",
            generation=1,
            lease_seconds=1,
        )

        sessions.delay_next_handoff = True
        admitted = await app.admit_work_attempt(run, execution=execution)
        assert admitted.state is WorkAttemptAdmissionState.ACTIVE
        assert admitted.claim.lease_expires_at > now[0]
        assert len(sink.events) == 1

        sessions.delay_next_handoff = True
        replay = await app.admit_work_attempt(run, execution=execution)
        assert replay.state is WorkAttemptAdmissionState.ACTIVE
        assert replay.claim.lease_expires_at > now[0]
        assert replay.claim.lease_expires_at > admitted.claim.lease_expires_at
        assert len(sink.events) == 1

        await sessions.update_status(replay.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(replay.session_id)
        now[0] = replay.claim.lease_expires_at + timedelta(microseconds=1)
        sessions.delay_next_handoff = True
        recovered = await app.recover_work_attempt(
            WorkAttemptRecoveryRequest(
                admission_id=replay.admission_id,
                claim_id="live-handoff-claim-2",
                worker_id="live-handoff-worker-2",
                generation=2,
                lease_seconds=1,
            )
        )
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 2
        assert recovered.claim.lease_expires_at > now[0]
        assert len(sink.events) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_public_initial_admission_activates_authority_before_any_provider_work(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = (
            InMemoryTaskStore()
            if backend == "memory"
            else SQLiteTaskStore(tmp_path / "public-admission.db")
        )
        provider = _RecordingProvider()
        sink = InMemoryEventSink()
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract()
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="public-admission-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        opaque_loop_policy = LoopPolicy()
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id="public-admission-session",
            messages=[Message.text("user", "Perform the governed work.")],
            loop_policies=(opaque_loop_policy,),
        )
        execution = WorkAttemptExecutionRequest(
            admission_id="public-admission",
            claim_id="public-admission-claim",
            attempt_id="public-admission-attempt",
            interaction_id="public-admission-interaction",
            worker_id="public-admission-worker",
            generation=1,
            lease_seconds=300,
        )

        with pytest.raises(ValueError, match="requires RunRequest.task_id"):
            await app.admit_work_attempt(
                run.model_copy(update={"task_id": None}),
                execution=execution,
            )
        with pytest.raises(ValueError, match="caller-stable RunRequest.session_id"):
            await app.admit_work_attempt(
                run.model_copy(update={"session_id": None}),
                execution=execution,
            )
        assert await tasks.load_work_attempt_admission(execution.admission_id) is None
        assert provider.requests == []

        admitted = await app.admit_work_attempt(run, execution=execution)
        assert admitted.state is WorkAttemptAdmissionState.ACTIVE
        assert admitted.attempt is not None
        assert admitted.task_id == task.id
        assert admitted.session_id == run.session_id
        assert admitted.interaction_id == execution.interaction_id
        assert provider.requests == []
        session = await sessions.load(admitted.session_id)
        assert session is not None
        assert session.status.value == "running"
        assert session.run_epoch == 1
        assert len(sink.events) == 1
        assert sink.events[0].type is EventType.INTERACTION_STARTED
        assert sink.events[0].interaction_id == admitted.interaction_id

        deferred = await sessions.load_deferred_interaction_input(admitted.session_id)
        assert deferred is not None
        await sessions.replace_initial_transcript_messages(
            admitted.session_id,
            deferred.source_messages,
            deferred.source_messages,
            interaction_id=admitted.interaction_id,
        )

        renewed = await app.renew_work_attempt_claim(
            WorkAttemptClaimRenewalRequest(
                admission_id=admitted.admission_id,
                claim_id=admitted.claim.claim_id,
                worker_id=admitted.claim.worker_id,
                generation=admitted.claim.generation,
                lease_seconds=301,
            )
        )
        assert renewed.claim.claimed_at == admitted.claim.claimed_at
        assert renewed.claim.request_sha256 == admitted.claim.request_sha256
        assert renewed.claim.lease_expires_at >= admitted.claim.lease_expires_at

        replay = await app.admit_work_attempt(run, execution=execution)
        assert replay == renewed
        assert len(sink.events) == 1
        assert provider.requests == []
        with pytest.raises(WorkCompletionConflict, match="identity conflicts"):
            await app.admit_work_attempt(
                run.model_copy(update={"loop_policies": (LoopPolicy(),)}),
                execution=execution,
            )
        assert provider.requests == []
        with pytest.raises(WorkCompletionConflict, match="conflicts"):
            await app.admit_work_attempt(
                run.model_copy(
                    update={"messages": [Message.text("user", "Conflicting governed work.")]}
                ),
                execution=execution,
            )
        proposal_request = WorkAttemptProposalRequest(
            admission_id=admitted.admission_id,
            claim_id=admitted.claim.claim_id,
            generation=admitted.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id=f"public-admission-proposal-{backend}",
                attempt_id=admitted.attempt_id,
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )
        proposal = await app.submit_work_attempt_proposal(proposal_request)
        restarted_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        assert await restarted_app.submit_work_attempt_proposal(proposal_request) == proposal
        await sessions.update_status(admitted.session_id, SessionStatus.COMPLETED)
        await sessions.release_run_fence(admitted.session_id)
        with pytest.raises(TaskCompletionDecisionRequired):
            _ = [
                event
                async for event in app.fork_session(
                    ForkSessionRequest(
                        source_session_id=admitted.session_id,
                        session_id=f"public-admission-fork-{backend}",
                    )
                )
            ]
        assert await sessions.load(f"public-admission-fork-{backend}") is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("fault", "generation"),
    [
        ("early_replacement", 2),
        ("overlong_replacement", 2),
        ("skipped_generation", 3),
        ("premature_activation", 2),
    ],
)
def test_public_recovery_rejects_conflicting_extension_claim_authority(
    fault: str,
    generation: int,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _ConflictingWorkAttemptResultStore(
            clock=lambda: now[0], ownership_clock=lambda: now[0]
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix=f"conflicting-recovery-{fault}",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)
        source_session = await sessions.load(admitted.session_id)
        assert source_session is not None
        now[0] += timedelta(seconds=2)
        tasks.forge_recovery = fault

        expected_failure = (
            "immutable session authority"
            if fault == "premature_activation"
            else "conflicting replacement authority"
        )
        with pytest.raises(RuntimeError, match=expected_failure):
            await app.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id=f"conflicting-recovery-{fault}-claim-2",
                    worker_id=f"conflicting-recovery-{fault}-worker-2",
                    generation=generation,
                    lease_seconds=300,
                )
            )

        current_session = await sessions.load(admitted.session_id)
        assert current_session is not None
        assert current_session.status is source_session.status
        assert current_session.run_epoch == source_session.run_epoch

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("phase", ["preparing", "recovering"])
def test_public_renewal_keeps_pending_admission_phase_owned(backend, phase, tmp_path, monkeypatch):
    async def scenario():
        sessions = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "renew-phase-sessions.sqlite")
        )
        # Leases pass when the test says so: with real ones, a slow machine loses a claim
        # before it can renew it.
        now = [datetime.now(UTC)]

        def clock():
            return now[0]

        tasks = (
            InMemoryTaskStore(clock=clock, ownership_clock=clock)
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "renew-phase-tasks.sqlite", clock=clock, ownership_clock=clock
            )
        )
        committed, release = asyncio.Event(), asyncio.Event()
        operation = None
        try:
            app, run, execution = await _configured_public_initial_admission(
                prefix=f"renew-phase-{phase}-{backend}",
                sessions=sessions,
                tasks=tasks,
                redactor=SecretRedactor(),
            )
            execution = execution.model_copy(update={"lease_seconds": 1})
            if phase == "recovering":
                initial = await app.admit_work_attempt(run, execution=execution)
                now[0] = initial.claim.lease_expires_at + timedelta(milliseconds=1)
                selected = WorkAttemptRecoveryRequest(
                    admission_id=initial.admission_id,
                    claim_id=f"{phase}-claim",
                    worker_id="replacement",
                    generation=2,
                    lease_seconds=1,
                )
                method = "claim_work_attempt_recovery"

                def factory():
                    return app.recover_work_attempt(selected)
            else:
                selected = execution
                method = "prepare_work_attempt_admission"

                def factory():
                    return app.admit_work_attempt(run, execution=execution)

            original = getattr(type(tasks), method)

            async def pause_after_commit(store, request):
                result = await original(store, request)
                if request.claim_id == selected.claim_id:
                    committed.set()
                    await release.wait()
                return result

            with monkeypatch.context() as patch:
                patch.setattr(type(tasks), method, pause_after_commit)
                operation = asyncio.create_task(factory())
                await asyncio.wait_for(committed.wait(), 10)
                before = await tasks.load_work_attempt_admission(selected.admission_id)
                assert before.state is WorkAttemptAdmissionState(phase)
                renewal = WorkAttemptClaimRenewalRequest(
                    admission_id=selected.admission_id,
                    claim_id=selected.claim_id,
                    worker_id=selected.worker_id,
                    generation=selected.generation,
                    lease_seconds=10,
                )
                renewed = await app.renew_work_attempt_claim(renewal)
                assert renewed.state is WorkAttemptAdmissionState(phase)
                assert renewed.claim.request_sha256 == before.claim.request_sha256
                assert renewed.claim.claimed_at == before.claim.claimed_at
                assert renewed.claim.renewal is not None
                assert renewed.claim.renewal.lease_seconds == 10
                now[0] = before.claim.lease_expires_at + timedelta(milliseconds=1)
                assert not operation.done()
                with pytest.raises(WorkAttemptExecutionClaimLost):
                    await tasks.claim_work_attempt_recovery(
                        WorkAttemptExecutionClaimRequest(
                            admission_id=selected.admission_id,
                            claim_id="competing-claim",
                            worker_id="competitor",
                            execution_owner_id="competing-process",
                            generation=selected.generation + 1,
                            lease_seconds=10,
                        )
                    )
                release.set()
                active = await asyncio.wait_for(operation, 10)
                assert active.state is WorkAttemptAdmissionState.ACTIVE
                assert active.claim.generation == selected.generation
                assert active.claim.claim_id == selected.claim_id
                assert active.claim.lease_expires_at >= renewed.claim.lease_expires_at
                assert (
                    await tasks.load_task(active.task_id)
                ).lease_expires_at == active.claim.lease_expires_at
                assert active.claim.renewal is not None
            if backend == "sqlite":
                await tasks.close()
                tasks = SQLiteTaskStore(
                    tmp_path / "renew-phase-tasks.sqlite", clock=clock, ownership_clock=clock
                )
                assert await tasks.load_work_attempt_admission(active.admission_id) == active
        finally:
            release.set()
            if operation is not None and not operation.done():
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
            if backend == "sqlite":
                await tasks.close()
                await sessions.close()

    asyncio.run(scenario())


def test_acknowledged_recovery_ownership_is_runtime_bound_and_not_serializable():
    import pickle
    from dataclasses import FrozenInstanceError

    from cayu.runtime._work_attempt_invocation import WorkAttemptRecoveryOwnership

    async def scenario():
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        source, run, execution = await _configured_public_initial_admission(
            prefix="owned-recovery", sessions=sessions, tasks=tasks, redactor=SecretRedactor()
        )
        admitted = await source.admit_work_attempt(run, execution=execution)
        now[0] += timedelta(seconds=301)
        replacement = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        ownership = await replacement._claim_work_attempt_recovery(
            WorkAttemptRecoveryRequest(
                admission_id=admitted.admission_id,
                claim_id="replacement-claim",
                worker_id="replacement",
                generation=2,
                lease_seconds=300,
            )
        )
        before = await tasks.load_work_attempt_admission(admitted.admission_id)
        checkpoint = await sessions.load_checkpoint(admitted.session_id)
        with pytest.raises(TypeError, match="runtime claim owner"):
            WorkAttemptRecoveryOwnership(tasks, ownership.admission, ownership.request)
        with pytest.raises(TypeError, match="acknowledged runtime ownership"):
            await replacement._recover_claimed_work_attempt(ownership.admission)
        with pytest.raises(WorkAttemptExecutionClaimLost, match="another runtime"):
            await source._recover_claimed_work_attempt(ownership)
        replacement._task_store = InMemoryTaskStore()
        try:
            with pytest.raises(WorkAttemptExecutionClaimLost, match="another runtime"):
                await replacement._recover_claimed_work_attempt(ownership)
        finally:
            replacement._task_store = tasks
        with pytest.raises(TypeError, match="no serialization form"):
            pickle.dumps(ownership)
        with pytest.raises(FrozenInstanceError):
            ownership.store = tasks
        assert copy.copy(ownership) is copy.deepcopy(ownership) is ownership
        detached = ownership.admission
        object.__setattr__(detached.claim, "worker_id", "forged")
        assert ownership.admission == before
        assert await tasks.load_work_attempt_admission(admitted.admission_id) == before
        assert await sessions.load_checkpoint(admitted.session_id) == checkpoint
        active = await replacement._recover_claimed_work_attempt(ownership)
        assert active.state is WorkAttemptAdmissionState.ACTIVE
        assert active.claim.worker_id == "replacement"
        assert active.claim.generation == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_public_first_crash_recovery_needs_no_direct_store_mutation(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions: SessionStore = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "first-crash-sessions.sqlite")
        )
        tasks: TaskStore = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "first-crash-tasks.sqlite",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix=f"first-crash-{backend}",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
            agent_system_prompt="Preserve this exact governed system context.",
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)
        source_session = await sessions.load(admitted.session_id)
        assert source_session is not None
        assert source_session.status is SessionStatus.RUNNING
        deferred = await sessions.load_deferred_interaction_input(admitted.session_id)
        assert deferred is not None
        assert deferred.initial_transcript_messages == [
            Message.text("system", "Preserve this exact governed system context."),
            *run.messages,
        ]
        with pytest.raises(RuntimeError, match="authenticated projection"):
            await sessions.replace_initial_transcript_messages(
                admitted.session_id,
                run.messages,
                [Message.text("system", "Forged replacement."), *run.messages],
                interaction_id=admitted.interaction_id,
            )
        assert await sessions.load_transcript(admitted.session_id) == []

        now[0] += timedelta(seconds=2)
        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(
            AgentSpec(
                name="worker",
                model="verified-work-test-model",
                system_prompt="Preserve this exact governed system context.",
            )
        )
        recovered = await replacement.recover_work_attempt(
            WorkAttemptRecoveryRequest(
                admission_id=admitted.admission_id,
                claim_id=f"first-crash-{backend}-claim-2",
                worker_id=f"first-crash-{backend}-worker-2",
                generation=2,
                lease_seconds=300,
            )
        )

        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 2
        assert recovered.attempt == admitted.attempt
        recovered_session = await sessions.load(admitted.session_id)
        assert recovered_session is not None
        assert recovered_session.status is SessionStatus.RUNNING
        assert recovered_session.run_epoch == source_session.run_epoch + 3
        recovered_checkpoint = await sessions.load_checkpoint(admitted.session_id)
        assert recovered_checkpoint is not None
        assert invocation_terminal_decision_from_checkpoint(recovered_checkpoint) is None
        assert settled_invocation_terminal_decision_from_checkpoint(recovered_checkpoint) is None
        assert "initial_transcript_pending" not in recovered_checkpoint
        assert await sessions.load_deferred_interaction_input(admitted.session_id) is None
        assert await sessions.load_transcript(admitted.session_id) == [
            Message.text("system", "Preserve this exact governed system context."),
            *run.messages,
        ]
        lifecycle = await sessions.query_events(
            EventQuery(session_id=admitted.session_id, limit=100)
        )
        assert sum(record.event.type is EventType.INTERACTION_STARTED for record in lifecycle) == 1
        assert not any(
            record.event.type
            in {
                EventType.INTERACTION_COMPLETED,
                EventType.INTERACTION_FAILED,
                EventType.INTERACTION_INTERRUPTED,
            }
            for record in lifecycle
        )
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await app.submit_work_attempt_proposal(
                WorkAttemptProposalRequest(
                    admission_id=admitted.admission_id,
                    claim_id=admitted.claim.claim_id,
                    generation=admitted.claim.generation,
                    proposal=CompletionProposalCreate(
                        proposal_id=f"first-crash-{backend}-stale-proposal",
                        attempt_id=admitted.attempt_id,
                        result=_result_reference(),
                        evidence_references=(_artifact_evidence(),),
                    ),
                )
            )

        if backend == "sqlite":
            await sessions.close()
            await tasks.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_public_work_attempt_recovery_rejects_deleted_v4_lifecycle_authority_before_claim(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions: SessionStore = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "v4-work-recovery-sessions.sqlite")
        )
        tasks: TaskStore = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "v4-work-recovery-tasks.sqlite",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix=f"v4-work-recovery-{backend}",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await app.admit_work_attempt(run, execution=execution)

        def delete_v4_lifecycle_roots(_session, current):
            assert current is not None
            updated = dict(current)
            updated[CHECKPOINT_SCHEMA_VERSION_KEY] = 4
            updated.pop(ACTIVE_INVOCATION_EXECUTION_PROFILE_CHECKPOINT_KEY, None)
            updated.pop(INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY, None)
            return updated

        with checkpoint_preservation._invocation_lifecycle_authority_mutation_scope():
            await sessions.transform_checkpoint(
                admitted.session_id,
                delete_v4_lifecycle_roots,
            )

        admission_before = await tasks.load_work_attempt_admission(admitted.admission_id)
        session_before = await sessions.load(admitted.session_id)
        checkpoint_before = await sessions.load_checkpoint(admitted.session_id)
        events_before = await sessions.load_events(admitted.session_id)
        now[0] += timedelta(seconds=2)

        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        with pytest.raises(
            WorkAttemptRecoveryRequired,
            match="lost durable invocation profile authority",
        ):
            await replacement.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id=f"v4-work-recovery-{backend}-claim-2",
                    worker_id=f"v4-work-recovery-{backend}-worker-2",
                    generation=2,
                    lease_seconds=300,
                )
            )

        assert await tasks.load_work_attempt_admission(admitted.admission_id) == admission_before
        assert await sessions.load(admitted.session_id) == session_before
        assert await sessions.load_checkpoint(admitted.session_id) == checkpoint_before
        assert await sessions.load_events(admitted.session_id) == events_before

        if backend == "sqlite":
            await sessions.close()
            await tasks.close()

    asyncio.run(scenario())


def test_migrated_source_only_session_input_keeps_recovery_fenced(tmp_path) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        session_path = tmp_path / "migrated-source-only-session.sqlite"
        task_path = tmp_path / "migrated-source-only-task.sqlite"
        sessions = SQLiteSessionStore(session_path)
        tasks = SQLiteTaskStore(task_path, clock=lambda: now[0], ownership_clock=lambda: now[0])
        source, run, execution = await _configured_public_initial_admission(
            prefix="migrated-source-only",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
            agent_system_prompt="Authenticated prefix that revision 61 did not retain.",
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await source.admit_work_attempt(run, execution=execution)
        source_session = await sessions.load(admitted.session_id)
        assert source_session is not None
        await sessions.close()
        await tasks.close()

        session_connection = sqlite3.connect(session_path)
        try:
            payload = json.loads(
                session_connection.execute(
                    "SELECT source_messages_json FROM cayu_deferred_interaction_inputs "
                    "WHERE session_id = ?",
                    (admitted.session_id,),
                ).fetchone()[0]
            )
            session_connection.execute(
                "UPDATE cayu_deferred_interaction_inputs SET source_messages_json = ? "
                "WHERE session_id = ?",
                (
                    sqlite_records.json_dumps(payload["source_messages"]),
                    admitted.session_id,
                ),
            )
            session_connection.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 62")
            session_connection.execute("PRAGMA user_version = 61")
            session_connection.commit()
        finally:
            session_connection.close()

        # Exercise missing session-side transcript provenance with a supported
        # task database. Revision 84 rejects populated pre-worker task admission
        # history before runtime recovery; that migration rejection has separate
        # coverage in test_work_attempt_lifecycle.
        migrated_sessions = SQLiteSessionStore(
            session_path,
            schema_mode=SchemaMode.MIGRATE,
        )
        migrated_tasks = SQLiteTaskStore(
            task_path,
            clock=lambda: now[0],
            ownership_clock=lambda: now[0],
            schema_mode=SchemaMode.MIGRATE,
        )
        try:
            now[0] += timedelta(seconds=2)
            replacement = CayuApp(
                session_store=migrated_sessions,
                task_store=migrated_tasks,
                enable_logging=False,
            )
            replacement.register_provider(_RecordingProvider(), default=True)
            replacement.register_agent(
                AgentSpec(
                    name="worker",
                    model="verified-work-test-model",
                    system_prompt=("Authenticated prefix that revision 61 did not retain."),
                )
            )
            recovery = WorkAttemptRecoveryRequest(
                admission_id=admitted.admission_id,
                claim_id="migrated-source-only-claim-2",
                worker_id="migrated-source-only-worker-2",
                generation=2,
                lease_seconds=300,
            )
            for _attempt in range(2):
                with pytest.raises(
                    WorkAttemptRecoveryRequired,
                    match="authenticated complete initial transcript",
                ):
                    await replacement.recover_work_attempt(recovery)

            fenced = await migrated_tasks.load_work_attempt_admission(admitted.admission_id)
            assert fenced is not None
            assert fenced.state is WorkAttemptAdmissionState.RECOVERING
            current_session = await migrated_sessions.load(admitted.session_id)
            assert current_session is not None
            assert current_session.status is SessionStatus.RUNNING
            assert current_session.run_epoch == source_session.run_epoch
            deferred = await migrated_sessions.load_deferred_interaction_input(admitted.session_id)
            assert deferred is not None
            assert deferred.initial_transcript_messages is None
            assert await migrated_sessions.load_transcript(admitted.session_id) == []
        finally:
            await migrated_sessions.close()
            await migrated_tasks.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_first_crash_settlement_rejects_a_claim_that_expires_before_handoff(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = _BlockNextWorkAttemptCheckpointLoad()
        tasks: TaskStore = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "expired-settlement-claim.sqlite",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        source_app, run, execution = await _configured_public_initial_admission(
            prefix=f"expired-settlement-claim-{backend}",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await source_app.admit_work_attempt(run, execution=execution)
        source_session = await sessions.load(admitted.session_id)
        assert source_session is not None
        now[0] += timedelta(seconds=2)

        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        generation_two = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id=f"expired-settlement-claim-{backend}-claim-2",
            worker_id=f"expired-settlement-claim-{backend}-worker-2",
            generation=2,
            lease_seconds=1,
        )
        # The first read is the pre-claim migration preflight. Block the second,
        # post-claim snapshot so the claim itself expires during the handoff.
        sessions.loads_before_block = 1
        pending = asyncio.create_task(replacement.recover_work_attempt(generation_two))
        await asyncio.wait_for(sessions.load_started.wait(), timeout=10)
        now[0] += timedelta(seconds=2)
        sessions.release_load.set()
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await pending

        assert await sessions.load(admitted.session_id) == source_session
        expired = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert expired is not None
        assert expired.state is WorkAttemptAdmissionState.RECOVERING
        assert expired.claim.generation == 2
        recovered = await replacement.recover_work_attempt(
            WorkAttemptRecoveryRequest(
                admission_id=admitted.admission_id,
                claim_id=f"expired-settlement-claim-{backend}-claim-3",
                worker_id=f"expired-settlement-claim-{backend}-worker-3",
                generation=3,
                lease_seconds=300,
            )
        )
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 3

        if backend == "sqlite":
            await tasks.close()

    asyncio.run(scenario())


def test_first_crash_settlement_cleanup_failure_is_exactly_retryable() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = _FailOnceWorkAttemptRunFenceRelease()
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        source_app, run, execution = await _configured_public_initial_admission(
            prefix="retry-first-crash-cleanup",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await source_app.admit_work_attempt(run, execution=execution)
        now[0] += timedelta(seconds=2)
        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        recovery = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="retry-first-crash-cleanup-claim-2",
            worker_id="retry-first-crash-cleanup-worker-2",
            generation=2,
            lease_seconds=300,
        )

        sessions.fail_next_release = True
        with pytest.raises(RuntimeError, match="run fence release failure"):
            await replacement.recover_work_attempt(recovery)
        interrupted = await sessions.load(admitted.session_id)
        assert interrupted is not None
        assert interrupted.status is SessionStatus.INTERRUPTED
        recovering = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert recovering is not None
        assert recovering.state is WorkAttemptAdmissionState.RECOVERING

        recovered = await replacement.recover_work_attempt(recovery)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim == recovering.claim
        current = await sessions.load(admitted.session_id)
        assert current is not None
        assert current.status is SessionStatus.RUNNING

    asyncio.run(scenario())


def test_concurrent_exact_first_crash_retry_is_bounded_until_cleanup_settles() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = _BlockFirstWorkAttemptRunFenceRelease()
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        source_app, run, execution = await _configured_public_initial_admission(
            prefix="concurrent-first-crash-retry",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await source_app.admit_work_attempt(run, execution=execution)
        now[0] += timedelta(seconds=2)
        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        recovery = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="concurrent-first-crash-retry-claim-2",
            worker_id="concurrent-first-crash-retry-worker-2",
            generation=2,
            lease_seconds=300,
        )

        owner = asyncio.create_task(replacement.recover_work_attempt(recovery))
        await asyncio.wait_for(sessions.release_started.wait(), timeout=10)
        with pytest.raises(
            WorkAttemptRecoveryRequired,
            match="still owned by another recovery",
        ):
            await asyncio.wait_for(replacement.recover_work_attempt(recovery), timeout=10)
        assert sessions.release_calls == 1
        assert not owner.done()

        sessions.release_cleanup.set()
        recovered = await owner
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert await replacement.recover_work_attempt(recovery) == recovered
        assert sessions.release_calls == 1

    asyncio.run(scenario())


def test_first_crash_settlement_extension_failure_is_diagnostic_safe(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "secret-bearing-work-attempt-settlement-failure"

    async def scenario() -> BaseException:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = _FailWorkAttemptSettlementFence(secret)
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        source_app, run, execution = await _configured_public_initial_admission(
            prefix="secret-settlement-failure",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await source_app.admit_work_attempt(run, execution=execution)
        now[0] += timedelta(seconds=2)
        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            secret_redactor=SecretRedactor(secret),
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        with pytest.raises(RuntimeError) as captured:
            await replacement.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id="secret-settlement-failure-claim-2",
                    worker_id="secret-settlement-failure-worker-2",
                    generation=2,
                    lease_seconds=300,
                )
            )
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_cancelled_first_crash_settlement_is_quiescent_and_exactly_retryable(
    backend: str,
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = (
            _BlockFirstWorkAttemptSettlementFence()
            if backend == "memory"
            else _BlockFirstSQLiteWorkAttemptSettlementFence(tmp_path / "cancelled-sessions.sqlite")
            if backend == "sqlite"
            else _BlockFirstPostgresWorkAttemptSettlementFence(
                postgres_dsn, schema_mode=SchemaMode.CREATE
            )
        )
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        source_app, run, execution = await _configured_public_initial_admission(
            prefix="cancelled-first-crash",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        execution = execution.model_copy(update={"lease_seconds": 1})
        admitted = await source_app.admit_work_attempt(run, execution=execution)
        now[0] += timedelta(seconds=2)
        replacement = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        recovery = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="cancelled-first-crash-claim-2",
            worker_id="cancelled-first-crash-worker-2",
            generation=2,
            lease_seconds=300,
        )

        pending = asyncio.create_task(replacement.recover_work_attempt(recovery))
        await asyncio.wait_for(sessions.fence_committed.wait(), timeout=10)
        pending.cancel("stop after predecessor settlement fence committed")
        assert pending.cancelling() == 1
        await asyncio.sleep(0)
        assert not pending.done()
        sessions.release_fence.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert pending.cancelled()

        recovering = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert recovering is not None
        assert recovering.state is WorkAttemptAdmissionState.RECOVERING
        recovered = await replacement.recover_work_attempt(recovery)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim == recovering.claim
        lifecycle = await sessions.query_events(
            EventQuery(session_id=admitted.session_id, limit=100)
        )
        assert not any(
            record.event.type
            in {
                EventType.INTERACTION_COMPLETED,
                EventType.INTERACTION_FAILED,
                EventType.INTERACTION_INTERRUPTED,
            }
            for record in lifecycle
        )

        if backend != "memory":
            await sessions.close()

    asyncio.run(scenario())


def test_public_recovery_fences_stale_generation_and_replays_exact_receipt() -> None:
    async def scenario() -> None:
        # Task-store lease time is intentionally behind the independently-owned
        # session-store clock. Recovery authority must not compare these clocks.
        now = [datetime(2020, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _LoseFirstRecoveryActivationAcknowledgement(
            clock=lambda: now[0], ownership_clock=lambda: now[0]
        )
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="recovery-admission-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="recovery-admission-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        first = await app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id="recovery-admission-session",
                messages=[Message.text("user", "Continue after a worker crash.")],
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id="recovery-admission",
                claim_id="recovery-admission-claim-1",
                attempt_id="recovery-admission-attempt",
                interaction_id="recovery-admission-interaction",
                worker_id="recovery-admission-worker-1",
                generation=1,
                lease_seconds=1,
            ),
        )
        prior_epoch = (await sessions.load(first.session_id)).run_epoch
        now[0] += timedelta(seconds=2)
        recovery_request = WorkAttemptRecoveryRequest(
            admission_id=first.admission_id,
            claim_id="recovery-admission-claim-2",
            worker_id="recovery-admission-worker-2",
            generation=2,
            lease_seconds=300,
        )
        restarted_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        restarted_app.register_provider(_RecordingProvider(), default=True)
        restarted_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        failed_recovery = asyncio.create_task(restarted_app.recover_work_attempt(recovery_request))
        with pytest.raises(RuntimeError, match="recovery activation acknowledgement loss"):
            await failed_recovery
        committed = await tasks.load_work_attempt_admission(first.admission_id)
        assert committed is not None
        assert committed.state is WorkAttemptAdmissionState.ACTIVE
        committed_epoch = (await sessions.load(first.session_id)).run_epoch
        recovered = await restarted_app.recover_work_attempt(recovery_request)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 2
        assert recovered.attempt == first.attempt
        recovered_session = await sessions.load(first.session_id)
        assert recovered_session is not None
        assert recovered_session.status is SessionStatus.RUNNING
        assert recovered_session.run_epoch == prior_epoch + 3
        assert recovered_session.run_epoch == committed_epoch
        recovered_checkpoint = await sessions.load_checkpoint(first.session_id)
        assert recovered_checkpoint is not None
        lifecycle_receipts = recovered_checkpoint[INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY][
            "receipts"
        ]
        assert any(
            receipt["command_identity"]
            == (
                f"rebind:{first.session_id}:{recovered_session.instance_id}:"
                f"{recovered_session.run_epoch}"
            )
            for receipt in lifecycle_receipts
        )
        assert await sessions.load_deferred_interaction_input(first.session_id) is None
        assert await restarted_app.recover_work_attempt(recovery_request) == recovered

        with pytest.raises(WorkAttemptExecutionClaimLost):
            await app.submit_work_attempt_proposal(
                WorkAttemptProposalRequest(
                    admission_id=first.admission_id,
                    claim_id=first.claim.claim_id,
                    generation=first.claim.generation,
                    proposal=CompletionProposalCreate(
                        proposal_id="stale-recovery-proposal",
                        attempt_id=first.attempt_id,
                        result=_result_reference(),
                        evidence_references=(_artifact_evidence(),),
                    ),
                )
            )
        await sessions.release_run_fence(first.session_id)
        assert (await sessions.load(first.session_id)).run_epoch == recovered_session.run_epoch + 1

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_recovery_reconciles_predecessor_session_transition_after_activation_crash(
    backend: str,
    tmp_path,
) -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = (
            _FailFirstRecoveryActivationBeforeMutation(
                clock=lambda: now[0], ownership_clock=lambda: now[0]
            )
            if backend == "memory"
            else _FailFirstSQLiteRecoveryActivationBeforeMutation(
                tmp_path / "predecessor-recovery.db",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        first_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        first_app.register_provider(_RecordingProvider(), default=True)
        first_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id=f"predecessor-recovery-{backend}")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id=f"predecessor-recovery-task-{backend}",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        admitted = await first_app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id=f"predecessor-recovery-session-{backend}",
                messages=[Message.text("user", "Recover an interrupted activation.")],
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id=f"predecessor-recovery-admission-{backend}",
                claim_id=f"predecessor-recovery-claim-1-{backend}",
                attempt_id=f"predecessor-recovery-attempt-{backend}",
                interaction_id=f"predecessor-recovery-interaction-{backend}",
                worker_id=f"predecessor-recovery-worker-1-{backend}",
                generation=1,
                lease_seconds=1,
            ),
        )
        await sessions.update_status(admitted.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(admitted.session_id)
        now[0] += timedelta(seconds=2)
        generation_two = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id=f"predecessor-recovery-claim-2-{backend}",
            worker_id=f"predecessor-recovery-worker-2-{backend}",
            generation=2,
            lease_seconds=1,
        )
        with pytest.raises(RuntimeError, match="pre-mutation recovery activation failure"):
            await first_app.recover_work_attempt(generation_two)
        interrupted_activation = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert interrupted_activation is not None
        assert interrupted_activation.state is WorkAttemptAdmissionState.RECOVERING
        assert interrupted_activation.claim.generation == 2
        transitioned_session = await sessions.load(admitted.session_id)
        assert transitioned_session is not None
        assert transitioned_session.status is SessionStatus.RUNNING

        now[0] += timedelta(seconds=2)
        replacement_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement_app.register_provider(_RecordingProvider(), default=True)
        replacement_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        recovered = await replacement_app.recover_work_attempt(
            WorkAttemptRecoveryRequest(
                admission_id=admitted.admission_id,
                claim_id=f"predecessor-recovery-claim-3-{backend}",
                worker_id=f"predecessor-recovery-worker-3-{backend}",
                generation=3,
                lease_seconds=300,
            )
        )
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 3
        assert recovered.attempt == admitted.attempt
        recovered_session = await sessions.load(admitted.session_id)
        assert recovered_session is not None
        assert recovered_session.status is SessionStatus.RUNNING
        assert recovered_session.run_epoch == transitioned_session.run_epoch + 1
        durable_task = await tasks.load_task(task.id)
        assert durable_task is not None
        assert durable_task.worker_id == recovered.claim.worker_id
        assert durable_task.lease_expires_at == recovered.claim.lease_expires_at
        with pytest.raises(WorkAttemptExecutionClaimLost):
            await first_app.submit_work_attempt_proposal(
                WorkAttemptProposalRequest(
                    admission_id=admitted.admission_id,
                    claim_id=generation_two.claim_id,
                    generation=generation_two.generation,
                    proposal=CompletionProposalCreate(
                        proposal_id=f"stale-predecessor-proposal-{backend}",
                        attempt_id=admitted.attempt_id,
                        result=_result_reference(),
                        evidence_references=(_artifact_evidence(),),
                    ),
                )
            )
        if isinstance(tasks, SQLiteTaskStore):
            await tasks.close()

    asyncio.run(scenario())


def test_public_recovery_rejects_session_mutation_after_claim_under_reverse_clock_skew() -> None:
    async def scenario() -> None:
        # This task-store clock is intentionally ahead of the session store.
        # The concurrent session mutation below would evade the former
        # last_activity_at > claimed_at comparison.
        now = [datetime(2100, 1, 1, tzinfo=UTC)]
        sessions = _BlockFirstWorkAttemptRecoveryTransition()
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="recovery-session-snapshot-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="recovery-session-snapshot-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        admitted = await app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id="recovery-session-snapshot-session",
                messages=[Message.text("user", "Recover only an unchanged session.")],
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id="recovery-session-snapshot-admission",
                claim_id="recovery-session-snapshot-claim-1",
                attempt_id="recovery-session-snapshot-attempt",
                interaction_id="recovery-session-snapshot-interaction",
                worker_id="recovery-session-snapshot-worker-1",
                generation=1,
                lease_seconds=1,
            ),
        )
        await sessions.update_status(admitted.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(admitted.session_id)
        now[0] += timedelta(seconds=2)
        recovery = asyncio.create_task(
            app.recover_work_attempt(
                WorkAttemptRecoveryRequest(
                    admission_id=admitted.admission_id,
                    claim_id="recovery-session-snapshot-claim-2",
                    worker_id="recovery-session-snapshot-worker-2",
                    generation=2,
                    lease_seconds=300,
                )
            )
        )
        await asyncio.wait_for(sessions.transition_started.wait(), timeout=10)

        # Deliver the competing mutation through the real store entrance while
        # recovery is paused after its post-claim read and before its atomic CAS.
        await sessions.update_status(admitted.session_id, SessionStatus.INTERRUPTED)
        sessions.release_transition.set()
        with pytest.raises(
            WorkAttemptRecoveryRequired,
            match="changed after recovery was claimed",
        ):
            await recovery

        durable_session = await sessions.load(admitted.session_id)
        assert durable_session is not None
        assert durable_session.status is SessionStatus.INTERRUPTED
        recovering = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert recovering is not None
        assert recovering.state is WorkAttemptAdmissionState.RECOVERING
        assert recovering.claim.generation == 2

    asyncio.run(scenario())


def test_cancelled_recovery_waits_for_dispatched_session_mutation_and_reconciles() -> None:
    async def scenario() -> None:
        now = [datetime.now(UTC)]
        sessions = _BlockFirstWorkAttemptRecoveryTransition()
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="cancelled-recovery-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="cancelled-recovery-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        admitted = await app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id="cancelled-recovery-session",
                messages=[Message.text("user", "Recover after the old worker settles.")],
            ),
            execution=WorkAttemptExecutionRequest(
                admission_id="cancelled-recovery-admission",
                claim_id="cancelled-recovery-claim-1",
                attempt_id="cancelled-recovery-attempt",
                interaction_id="cancelled-recovery-interaction",
                worker_id="cancelled-recovery-worker-1",
                generation=1,
                lease_seconds=1,
            ),
        )
        await sessions.update_status(admitted.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(admitted.session_id)
        now[0] += timedelta(seconds=2)
        recovery_request = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="cancelled-recovery-claim-2",
            worker_id="cancelled-recovery-worker-2",
            generation=2,
            lease_seconds=300,
        )
        pending = asyncio.create_task(app.recover_work_attempt(recovery_request))
        await sessions.transition_started.wait()
        pending.cancel()
        assert pending.cancelling() == 1
        await asyncio.sleep(0)
        assert not pending.done()
        sessions.release_transition.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert pending.cancelled()

        recovering = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert recovering is not None
        assert recovering.state is WorkAttemptAdmissionState.RECOVERING
        recovered_session = await sessions.load(admitted.session_id)
        assert recovered_session is not None
        assert recovered_session.status is SessionStatus.RUNNING

        recovered = await app.recover_work_attempt(recovery_request)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim == recovering.claim
        assert (await sessions.load(admitted.session_id)).run_epoch == recovered_session.run_epoch

    asyncio.run(scenario())


def test_admission_activation_acknowledgement_loss_rebuilds_local_fences() -> None:
    async def scenario() -> None:
        sessions = InMemorySessionStore()
        tasks = _LoseFirstAdmissionActivationAcknowledgement()
        provider = _RecordingProvider()
        sink = InMemoryEventSink()
        contract = _contract(contract_id="activation-ack-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="activation-ack-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id="activation-ack-session",
            messages=[Message.text("user", "Reconcile activation acknowledgement loss.")],
        )
        execution = WorkAttemptExecutionRequest(
            admission_id="activation-ack-admission",
            claim_id="activation-ack-claim",
            attempt_id="activation-ack-attempt",
            interaction_id="activation-ack-interaction",
            worker_id="activation-ack-worker",
            generation=1,
            lease_seconds=300,
        )

        failed_admission = asyncio.create_task(app.admit_work_attempt(run, execution=execution))
        with pytest.raises(RuntimeError, match="activation acknowledgement loss"):
            await failed_admission
        committed = await tasks.load_work_attempt_admission(execution.admission_id)
        assert committed is not None
        assert committed.state is WorkAttemptAdmissionState.ACTIVE
        assert sink.events == []
        committed_session = await sessions.load(run.session_id)
        assert committed_session is not None

        replay = await app.admit_work_attempt(run, execution=execution)
        assert replay == committed
        assert len(sink.events) == 1
        assert sink.events[0].type is EventType.INTERACTION_STARTED
        assert sink.events[0].interaction_id == committed.interaction_id
        assert provider.requests == []
        await sessions.release_run_fence(run.session_id)
        released_session = await sessions.load(run.session_id)
        assert released_session is not None
        assert released_session.run_epoch == committed_session.run_epoch + 1

    asyncio.run(scenario())


def test_recovery_completes_interaction_fanout_after_activation_acknowledgement_loss() -> None:
    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = InMemorySessionStore()
        tasks = _LoseFirstAdmissionActivationAcknowledgement(
            clock=lambda: now[0], ownership_clock=lambda: now[0]
        )
        sink = InMemoryEventSink()
        contract = _contract(contract_id="recovery-fanout-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="recovery-fanout-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        app.register_provider(_RecordingProvider(), default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        execution = WorkAttemptExecutionRequest(
            admission_id="recovery-fanout-admission",
            claim_id="recovery-fanout-claim-1",
            attempt_id="recovery-fanout-attempt",
            interaction_id="recovery-fanout-interaction",
            worker_id="recovery-fanout-worker-1",
            generation=1,
            lease_seconds=1,
        )
        with pytest.raises(RuntimeError, match="activation acknowledgement loss"):
            await app.admit_work_attempt(
                RunRequest(
                    agent_name="worker",
                    task_id=task.id,
                    session_id="recovery-fanout-session",
                    messages=[Message.text("user", "Recover the interaction handoff.")],
                ),
                execution=execution,
            )
        committed = await tasks.load_work_attempt_admission(execution.admission_id)
        assert committed is not None
        assert committed.state is WorkAttemptAdmissionState.ACTIVE
        assert sink.events == []

        await sessions.update_status(committed.session_id, SessionStatus.INTERRUPTED)
        await sessions.release_run_fence(committed.session_id)
        now[0] += timedelta(seconds=2)
        recovered_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            enable_logging=False,
        )
        recovery = WorkAttemptRecoveryRequest(
            admission_id=committed.admission_id,
            claim_id="recovery-fanout-claim-2",
            worker_id="recovery-fanout-worker-2",
            generation=2,
            lease_seconds=300,
        )
        recovered = await recovered_app.recover_work_attempt(recovery)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim.generation == 2
        assert len(sink.events) == 1
        assert sink.events[0].type is EventType.INTERACTION_STARTED
        assert sink.events[0].interaction_id == recovered.interaction_id
        assert await recovered_app.recover_work_attempt(recovery) == recovered
        assert len(sink.events) == 1

    asyncio.run(scenario())


def test_prepared_admission_is_reclaimed_after_process_acknowledgement_loss() -> None:
    async def scenario() -> None:
        now = [datetime.now(UTC)]
        sessions = InMemorySessionStore()
        tasks = _LoseFirstAdmissionPreparationAcknowledgement(
            clock=lambda: now[0], ownership_clock=lambda: now[0]
        )
        contract = _contract(contract_id="prepared-recovery-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="prepared-recovery-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id="prepared-recovery-session",
            messages=[Message.text("user", "Recover the exact prepared attempt.")],
        )

        first_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        first_app.register_provider(_RecordingProvider(), default=True)
        first_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        with pytest.raises(RuntimeError, match="acknowledgement loss"):
            await first_app.admit_work_attempt(
                run,
                execution=WorkAttemptExecutionRequest(
                    admission_id="prepared-recovery-admission",
                    claim_id="prepared-recovery-claim-1",
                    attempt_id="prepared-recovery-attempt",
                    interaction_id="prepared-recovery-interaction",
                    worker_id="prepared-recovery-worker-1",
                    generation=1,
                    lease_seconds=1,
                ),
            )
        prepared = await tasks.load_work_attempt_admission("prepared-recovery-admission")
        assert prepared is not None
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        assert await sessions.load(run.session_id) is None

        now[0] += timedelta(seconds=2)
        replacement_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement_app.register_provider(_RecordingProvider(), default=True)
        replacement_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        active = await replacement_app.admit_work_attempt(
            run,
            execution=WorkAttemptExecutionRequest(
                admission_id="prepared-recovery-admission",
                claim_id="prepared-recovery-claim-2",
                attempt_id="prepared-recovery-attempt",
                interaction_id="prepared-recovery-interaction",
                worker_id="prepared-recovery-worker-2",
                generation=2,
                lease_seconds=300,
            ),
        )
        assert active.state is WorkAttemptAdmissionState.ACTIVE
        assert active.claim.generation == 2
        assert active.claim.claim_id == "prepared-recovery-claim-2"
        assert active.attempt is not None
        assert (await sessions.load(run.session_id)).status is SessionStatus.RUNNING
        current_task = await tasks.load_task(task.id)
        assert current_task is not None
        assert current_task.worker_id == "prepared-recovery-worker-2"

    asyncio.run(scenario())


def test_child_only_session_cancellation_is_a_safe_operational_failure(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "child-session-cancellation-secret"

    async def scenario() -> BaseException:
        sessions = _CancelFirstWorkAttemptSessionCreation(secret)
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="child-session-cancellation",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        run = run.model_copy(update={"messages": [Message.text("user", f"Keep {secret} private.")]})
        session_id = run.session_id
        assert session_id is not None
        owner = asyncio.create_task(app.admit_work_attempt(run, execution=execution))
        with pytest.raises(RuntimeError, match="cancelled without caller cancellation") as captured:
            await owner
        assert not owner.cancelled()
        assert owner.cancelling() == 0
        assert await sessions.load(session_id) is None
        prepared = await tasks.load_work_attempt_admission(execution.admission_id)
        assert prepared is not None
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_caller_cancellation_detaches_failed_session_mutation_evidence(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "cancelled-session-failure-secret"

    async def scenario() -> tuple[asyncio.CancelledError, asyncio.Task[WorkAttemptAdmission]]:
        sessions = _FailCancelledWorkAttemptSessionCreation(secret)
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="cancelled-session-failure",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        run = run.model_copy(update={"messages": [Message.text("user", f"Keep {secret} private.")]})
        session_id = run.session_id
        assert session_id is not None
        owner = asyncio.create_task(app.admit_work_attempt(run, execution=execution))
        await sessions.create_started.wait()
        owner.cancel("stop waiting for the failed session mutation")
        assert owner.cancelling() == 1
        await asyncio.sleep(0)
        assert not owner.done()
        sessions.release_create.set()
        with pytest.raises(asyncio.CancelledError) as captured:
            await owner
        assert owner.cancelled()
        assert owner.cancelling() == 1
        assert isinstance(captured.value.__cause__, RuntimeError)
        assert await sessions.load(session_id) is None
        prepared = await tasks.load_work_attempt_admission(execution.admission_id)
        assert prepared is not None
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        return captured.value, owner

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        cancellation, _owner = asyncio.run(scenario())

    _assert_secret_absent_from_work_attempt_error(cancellation, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_session_creation_failure_detaches_request_and_extension_secrets(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request_secret = "session-create-request-payload-secret"
    extension_secret = "session-create-extension-failure-secret"

    async def scenario() -> BaseException:
        sessions = _FailWorkAttemptSessionCreation(extension_secret)
        tasks = InMemoryTaskStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="failed-session-create",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor([request_secret, extension_secret]),
        )
        run = run.model_copy(
            update={"messages": [Message.text("user", f"Keep {request_secret} private.")]}
        )
        session_id = run.session_id
        assert session_id is not None
        with pytest.raises(RuntimeError) as captured:
            await app.admit_work_attempt(run, execution=execution)
        assert await sessions.load(session_id) is None
        prepared = await tasks.load_work_attempt_admission(execution.admission_id)
        assert prepared is not None
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    for secret in (request_secret, extension_secret):
        _assert_secret_absent_from_work_attempt_error(error, secret)
        assert secret not in caplog.text
    captured = capsys.readouterr()
    assert request_secret not in captured.out
    assert request_secret not in captured.err
    assert extension_secret not in captured.out
    assert extension_secret not in captured.err
    assert all(
        request_secret not in str(item.message) and extension_secret not in str(item.message)
        for item in caught_warnings
    )


@pytest.mark.parametrize(
    "failure_type",
    (
        WorkAttemptAdmissionConflict,
        WorkAttemptExecutionClaimLost,
        WorkAttemptRecoveryRequired,
    ),
)
def test_grouped_admission_failure_fallback_preserves_public_classification(
    failure_type: type[Exception],
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = f"| {failure_type.__name__}: token"

    class GroupedAdmissionFailureStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def prepare_work_attempt_admission(
            self,
            request: WorkAttemptAdmissionPrepare,
        ) -> WorkAttemptAdmission:
            del request
            raise ExceptionGroup(
                "grouped admission failure",
                [failure_type("token")],
            )

    async def scenario() -> BaseExceptionGroup:
        sessions = InMemorySessionStore()
        tasks = GroupedAdmissionFailureStore()
        app, run, execution = await _configured_public_initial_admission(
            prefix="grouped-admission-failure",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(secret),
        )
        session_id = run.session_id
        assert session_id is not None
        with pytest.raises(BaseExceptionGroup) as captured:
            await app.admit_work_attempt(run, execution=execution)
        assert await sessions.load(session_id) is None
        assert await tasks.load_work_attempt_admission(execution.admission_id) is None
        return captured.value

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        error = asyncio.run(scenario())

    assert _work_attempt_failure_leaf_types(error) == (failure_type,)
    _assert_secret_absent_from_work_attempt_error(error, secret)
    captured = capsys.readouterr()
    assert secret not in caplog.text
    assert secret not in captured.out
    assert secret not in captured.err
    assert all(secret not in str(item.message) for item in caught_warnings)


def test_cancelled_public_preparation_is_quiescent_and_reclaimable() -> None:
    async def scenario() -> None:
        now = [datetime.now(UTC)]
        sessions = _BlockFirstWorkAttemptSessionCreation()
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        contract = _contract(contract_id="cancelled-preparation-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="cancelled-preparation-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        provider = _RecordingProvider()
        first_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        first_app.register_provider(provider, default=True)
        first_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        run = RunRequest(
            agent_name="worker",
            task_id=task.id,
            session_id="cancelled-preparation-session",
            messages=[Message.text("user", "Cancel before session publication.")],
        )
        pending = asyncio.create_task(
            first_app.admit_work_attempt(
                run,
                execution=WorkAttemptExecutionRequest(
                    admission_id="cancelled-preparation-admission",
                    claim_id="cancelled-preparation-claim-1",
                    attempt_id="cancelled-preparation-attempt",
                    interaction_id="cancelled-preparation-interaction",
                    worker_id="cancelled-preparation-worker-1",
                    generation=1,
                    lease_seconds=1,
                ),
            )
        )
        await sessions.create_started.wait()
        pending.cancel()
        assert pending.cancelling() == 1
        await asyncio.sleep(0)
        assert not pending.done()
        sessions.release_create.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert pending.cancelled()
        assert provider.requests == []
        committed_session = await sessions.load(run.session_id)
        assert committed_session is not None
        assert committed_session.status is SessionStatus.RUNNING
        prepared = await tasks.load_work_attempt_admission("cancelled-preparation-admission")
        assert prepared is not None
        assert prepared.state is WorkAttemptAdmissionState.PREPARING
        assert prepared.claim.generation == 1

        now[0] += timedelta(seconds=2)
        replacement_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        replacement_app.register_provider(provider, default=True)
        replacement_app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        active = await replacement_app.admit_work_attempt(
            run,
            execution=WorkAttemptExecutionRequest(
                admission_id="cancelled-preparation-admission",
                claim_id="cancelled-preparation-claim-2",
                attempt_id="cancelled-preparation-attempt",
                interaction_id="cancelled-preparation-interaction",
                worker_id="cancelled-preparation-worker-2",
                generation=2,
                lease_seconds=300,
            ),
        )
        assert active.state is WorkAttemptAdmissionState.ACTIVE
        assert active.claim.generation == 2
        assert (await sessions.load(run.session_id)).status is SessionStatus.RUNNING
        assert provider.requests == []

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_public_rejected_continue_admission_preserves_contract_and_adds_interaction(
    backend: str,
    tmp_path,
) -> None:
    request_secret = f"continuation-request-payload-secret-{backend}"

    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = _BlockFirstWorkAttemptContinuationAdmission()
        tasks = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend == "memory"
            else SQLiteTaskStore(
                tmp_path / "continuation-admission.db",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        provider = _RecordingProvider()
        sink = InMemoryEventSink()
        app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            event_sinks=(sink,),
            secret_redactor=SecretRedactor(request_secret),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        contract = _contract(contract_id="continuation-admission-contract")
        await tasks.publish_work_contract(contract)
        task = await tasks.create_task(
            TaskCreate(
                task_id="continuation-admission-task",
                type="verified-work",
                work_contract=contract.reference(),
            )
        )
        first_execution = WorkAttemptExecutionRequest(
            admission_id="continuation-admission-1",
            claim_id="continuation-execution-claim-1",
            attempt_id="continuation-attempt-1",
            interaction_id="continuation-interaction-1",
            worker_id="continuation-worker-1",
            generation=1,
            lease_seconds=1,
        )
        first = await app.admit_work_attempt(
            RunRequest(
                agent_name="worker",
                task_id=task.id,
                session_id="continuation-admission-session",
                messages=[Message.text("user", "Create the first result.")],
            ),
            execution=first_execution,
        )
        now[0] += timedelta(seconds=2)
        first = await app.recover_work_attempt(
            WorkAttemptRecoveryRequest(
                admission_id=first.admission_id,
                claim_id="continuation-execution-claim-1-recovered",
                worker_id="continuation-worker-1-recovered",
                generation=2,
                lease_seconds=300,
            )
        )
        first_checkpoint = await sessions.load_checkpoint(first.session_id)
        assert first_checkpoint is not None
        assert "initial_transcript_pending" not in first_checkpoint
        assert WORK_ATTEMPT_RECOVERY_CHECKPOINT_KEY in first_checkpoint
        first_proposal_request = WorkAttemptProposalRequest(
            admission_id=first.admission_id,
            claim_id=first.claim.claim_id,
            generation=first.claim.generation,
            proposal=CompletionProposalCreate(
                proposal_id="continuation-proposal-1",
                attempt_id=first.attempt_id,
                result=_result_reference(),
                evidence_references=(_artifact_evidence(),),
            ),
        )
        proposal = await app.submit_work_attempt_proposal(first_proposal_request)
        assert await sessions.load_deferred_interaction_input(first.session_id) is None
        first_session = await sessions.load(first.session_id)
        first_checkpoint = await sessions.load_checkpoint(first.session_id)
        first_active_profile = active_invocation_execution_profile_from_checkpoint(first_checkpoint)
        assert first_session is not None
        assert first_active_profile is not None
        first_terminal_event = event_with_runtime_envelope_authority(
            Event(
                type=EventType.INTERACTION_COMPLETED,
                session_id=first.session_id,
                interaction_id=first.interaction_id,
                agent_name="worker",
            ),
            "session_id",
            "interaction_id",
        )
        first_settlement = InteractionTransitionSpec(
            event=first_terminal_event,
            from_statuses=(SessionStatus.RUNNING,),
            to_status=SessionStatus.COMPLETED,
        )
        await app._runtime_session_store.apply_invocation_lifecycle_command(
            SettleInvocationCommand(
                session_id=first.session_id,
                expected_session_instance_id=first_session.instance_id,
                expected_run_epoch=first_session.run_epoch,
                expected_active_profile=first_active_profile,
                transition=first_settlement,
            )
        )
        await app._runtime_session_store.apply_invocation_lifecycle_command(
            _release_invocation_command_with_cleanup_authority(
                ReleaseInvocationCommand(
                    session_id=first.session_id,
                    expected_session_instance_id=first_session.instance_id,
                    expected_run_epoch=first_session.run_epoch,
                    expected_active_profile=first_active_profile,
                    settlement_transition=first_settlement,
                )
            )
        )
        verifier_claim = await _claim_completion_verification(
            tasks,
            CompletionVerificationClaimRequest(
                claim_id="continuation-verifier-claim",
                proposal_id=proposal.proposal_id,
                worker_id="continuation-verifier-worker",
                verifier=contract.verifier,
                verifier_profile_fingerprint=_verifier_profile_fingerprint(contract.verifier),
            ),
        )
        large_evidence = tuple(
            WorkEvidenceReference(
                kind="artifact.version",
                reference_id=f"large-evidence:{index:03d}:" + ("x" * 1800),
                requirement_id="artifact",
                version=str(index),
                digest=_digest(f"large-evidence-{index}"),
            )
            for index in range(220)
        )
        decision = await tasks.record_completion_decision(
            _rejected_decision(
                proposal_id=proposal.proposal_id,
                claim_id=verifier_claim.claim_id,
                worker_id=verifier_claim.worker_id,
                decision_id="continuation-rejected-decision",
            ).model_copy(
                update={
                    "evidence_references": (
                        _artifact_evidence(),
                        *large_evidence,
                    )
                }
            )
        )
        decision_bytes = canonical_durable_json_bytes(
            decision.model_dump(mode="json", warnings=False),
            "large_continuation_decision",
        )
        assert 128 * 1024 < len(decision_bytes) <= WORK_COMPLETION_DECISION_MAX_BYTES
        await tasks.apply_completion_decision(
            CompletionDecisionApplicationRequest(
                task_id=task.id,
                decision_id=decision.decision_id,
                idempotency_key="continuation-rejected-application",
            )
        )
        sibling_task = await app.create_task(
            TaskCreate(
                task_id=f"continuation-sibling-task-{backend}",
                type="verified-work",
                session_id=first.session_id,
                work_contract=contract.reference(),
            )
        )
        sibling_task = await tasks.start_task(
            sibling_task.id,
            session_id=first.session_id,
            session_invocation=await stored_session_invocation(sessions, first.session_id),
        )
        assert sibling_task.status is TaskStatus.RUNNING
        with pytest.raises(WorkAttemptAdmissionConflict, match="permanently governed"):
            await tasks.begin_work_attempt(
                WorkAttemptCreate(
                    attempt_id="continuation-direct-bypass-attempt",
                    task_id=task.id,
                    session_id=first.session_id,
                    contract=contract.reference(),
                    execution_profile_fingerprint=first.source_execution_profile_fingerprint,
                    worker_id=None,
                )
            )
        assert await tasks.load_work_attempt("continuation-direct-bypass-attempt") is None

        second_execution = WorkAttemptExecutionRequest(
            admission_id="continuation-admission-2",
            claim_id="continuation-execution-claim-2",
            attempt_id="continuation-attempt-2",
            interaction_id="continuation-interaction-2",
            worker_id="continuation-worker-2",
            task_id=task.id,
            predecessor_admission_id=first.admission_id,
            generation=1,
            lease_seconds=1,
        )
        continuation_request = ResumeRequest(
            session_id=first.session_id,
            messages=[
                Message.text(
                    "user",
                    f"Resolve the reported gaps while keeping {request_secret} private.",
                )
            ],
        )
        continuation_checkpoint = await sessions.load_checkpoint(first.session_id)
        assert continuation_checkpoint is not None
        foreign_checkpoint = {
            **continuation_checkpoint,
            WORK_ATTEMPT_RECOVERY_CHECKPOINT_KEY: {
                "admission_id": "foreign-recovery-admission",
                "claim_id": "foreign-recovery-claim",
                "generation": 1,
                "request_sha256": _digest("foreign-recovery-request"),
            },
        }
        await sessions.checkpoint(first.session_id, foreign_checkpoint)
        with pytest.raises(
            WorkAttemptRecoveryRequired,
            match="belongs to another predecessor",
        ):
            await app.admit_work_attempt(
                continuation_request,
                execution=second_execution,
            )
        assert await tasks.load_work_attempt_admission(second_execution.admission_id) is None
        malformed_checkpoint = {
            **continuation_checkpoint,
            WORK_ATTEMPT_RECOVERY_CHECKPOINT_KEY: {
                "admission_id": first.admission_id,
            },
        }
        await sessions.checkpoint(first.session_id, malformed_checkpoint)
        with pytest.raises(
            WorkAttemptRecoveryRequired,
            match="malformed durable authority",
        ):
            await app.admit_work_attempt(
                continuation_request,
                execution=second_execution,
            )
        assert await tasks.load_work_attempt_admission(second_execution.admission_id) is None
        await sessions.checkpoint(first.session_id, continuation_checkpoint)
        wrong_selection = second_execution.model_copy(
            update={
                "admission_id": "continuation-wrong-task-admission",
                "claim_id": "continuation-wrong-task-claim",
                "attempt_id": "continuation-wrong-task-attempt",
                "interaction_id": "continuation-wrong-task-interaction",
                "task_id": sibling_task.id,
            }
        )
        with pytest.raises(
            WorkAttemptAdmissionConflict,
            match="released task-session authority",
        ):
            await app.admit_work_attempt(
                continuation_request,
                execution=wrong_selection,
            )
        assert await tasks.load_work_attempt_admission(wrong_selection.admission_id) is None
        missing_predecessor = second_execution.model_copy(
            update={
                "admission_id": "continuation-missing-predecessor-admission",
                "claim_id": "continuation-missing-predecessor-claim",
                "attempt_id": "continuation-missing-predecessor-attempt",
                "interaction_id": "continuation-missing-predecessor-interaction",
                "predecessor_admission_id": "missing-predecessor-admission",
            }
        )
        with pytest.raises(
            WorkAttemptAdmissionConflict,
            match="predecessor admission is missing",
        ):
            await app.admit_work_attempt(
                continuation_request,
                execution=missing_predecessor,
            )
        assert await tasks.load_work_attempt_admission(missing_predecessor.admission_id) is None
        pending_continuation = asyncio.create_task(
            app.admit_work_attempt(
                continuation_request,
                execution=second_execution,
            )
        )
        await sessions.admission_started.wait()
        pending_continuation.cancel()
        assert pending_continuation.cancelling() == 1
        await asyncio.sleep(0)
        assert not pending_continuation.done()
        sessions.release_admission.set()
        with pytest.raises(asyncio.CancelledError) as captured_cancellation:
            await pending_continuation
        assert pending_continuation.cancelled()
        _assert_secret_absent_from_work_attempt_error(
            captured_cancellation.value,
            request_secret,
        )
        prepared_continuation = await tasks.load_work_attempt_admission(
            second_execution.admission_id
        )
        assert prepared_continuation is not None
        assert prepared_continuation.state is WorkAttemptAdmissionState.PREPARING

        second = await app.admit_work_attempt(continuation_request, execution=second_execution)
        assert second.state is WorkAttemptAdmissionState.ACTIVE
        assert second.attempt is not None
        assert second.attempt.ordinal == 2
        assert second.session_id == first.session_id
        assert second.interaction_id != first.interaction_id
        assert second.contract == first.contract == contract.reference()
        assert second.continuation is not None
        assert second.continuation.decision == decision
        assert second.continuation.gaps == decision.gaps
        second_checkpoint = await sessions.load_checkpoint(second.session_id)
        assert second_checkpoint is not None
        assert WORK_ATTEMPT_RECOVERY_CHECKPOINT_KEY not in second_checkpoint
        assert [
            event.interaction_id
            for event in sink.events
            if event.type is EventType.INTERACTION_STARTED
        ] == [
            first.interaction_id,
            second.interaction_id,
        ]
        await sessions.update_status(second.session_id, SessionStatus.RUNNING)
        assert (
            await app.admit_work_attempt(continuation_request, execution=second_execution) == second
        )
        assert sum(event.type is EventType.INTERACTION_STARTED for event in sink.events) == 2
        assert provider.requests == []
        now[0] += timedelta(seconds=2)
        recovered_second = await app.recover_work_attempt(
            WorkAttemptRecoveryRequest(
                admission_id=second.admission_id,
                claim_id="continuation-execution-claim-2-recovered",
                worker_id="continuation-worker-2-recovered",
                generation=2,
                lease_seconds=300,
            )
        )
        assert recovered_second.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered_second.claim.generation == 2
        assert recovered_second.attempt == second.attempt
        restarted_app = CayuApp(
            session_store=sessions,
            task_store=tasks,
            enable_logging=False,
        )
        assert await restarted_app.submit_work_attempt_proposal(first_proposal_request) == proposal
        with pytest.raises(ValueError, match="accepts new messages only"):
            await app.admit_work_attempt(
                continuation_request.model_copy(update={"loop_policies": (LoopPolicy(),)}),
                execution=second_execution,
            )
        assert provider.requests == []
        if backend == "sqlite":
            await tasks.close()
            connection = sqlite3.connect(tmp_path / "continuation-admission.db")
            try:
                payload = json.loads(
                    connection.execute(
                        "SELECT admission_json FROM cayu_work_attempt_admissions "
                        "WHERE admission_id = ?",
                        (second.admission_id,),
                    ).fetchone()[0]
                )
                payload["continuation"].pop("prior_admission_id")
                connection.execute(
                    "UPDATE cayu_work_attempt_admissions SET admission_json = ? "
                    "WHERE admission_id = ?",
                    (sqlite_records.json_dumps(payload), second.admission_id),
                )
                connection.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 62")
                connection.execute("PRAGMA user_version = 61")
                connection.commit()
            finally:
                connection.close()
            # Pre-worker task histories no longer gain reconstructed executable
            # authority by migration. Reject before rewriting the old evidence.
            with pytest.raises(RuntimeError, match="revision 84 cannot reconstruct"):
                SQLiteTaskStore(
                    tmp_path / "continuation-admission.db",
                    schema_mode=SchemaMode.MIGRATE,
                )
            with sqlite3.connect(tmp_path / "continuation-admission.db") as connection:
                assert connection.execute("PRAGMA user_version").fetchone()[0] == 61
                retained = json.loads(
                    connection.execute(
                        "SELECT admission_json FROM cayu_work_attempt_admissions WHERE admission_id = ?",
                        (second.admission_id,),
                    ).fetchone()[0]
                )
                assert retained == payload

    asyncio.run(scenario())


def test_sqlite_revision_61_migrates_and_validates_admission_authority(
    tmp_path,
) -> None:
    path = tmp_path / "revision-61-work-attempt.sqlite"

    async def create() -> None:
        store = SQLiteTaskStore(path)
        try:
            await store.create_task(TaskCreate(task_id="pre-61-task", type="ordinary"))
        finally:
            await store.close()

    asyncio.run(create())
    connection = sqlite3.connect(path)
    try:
        connection.execute("DROP TABLE cayu_work_attempt_execution_claims")
        connection.execute("DROP TABLE cayu_work_attempt_admissions")
        connection.execute("DELETE FROM cayu_schema_migrations WHERE revision >= 61")
        connection.execute("PRAGMA user_version = 60")
        connection.commit()
    finally:
        connection.close()

    async def migrate() -> None:
        store = SQLiteTaskStore(path, schema_mode=SchemaMode.MIGRATE)
        try:
            assert await store.load_task("pre-61-task") is not None
        finally:
            await store.close()

    asyncio.run(migrate())
    connection = sqlite3.connect(path)
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN (?, ?)",
                (
                    "cayu_work_attempt_admissions",
                    "cayu_work_attempt_execution_claims",
                ),
            )
        }
        assert tables == {
            "cayu_work_attempt_admissions",
            "cayu_work_attempt_execution_claims",
        }
        connection.execute("DROP INDEX idx_cayu_work_attempt_claim_current")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(RuntimeError, match="work-attempt admission schema"):
        SQLiteTaskStore(path, schema_mode=SchemaMode.VALIDATE)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_work_attempt_recovery_honors_durable_interruption_decision(
    backend: str,
    tmp_path,
    request: pytest.FixtureRequest,
) -> None:
    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "decided-sessions.sqlite")
            if backend == "sqlite"
            else PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        )
        tasks = (
            InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
            if backend != "sqlite"
            else SQLiteTaskStore(
                tmp_path / "decided-tasks.sqlite",
                clock=lambda: now[0],
                ownership_clock=lambda: now[0],
            )
        )
        app, run, execution = await _configured_public_initial_admission(
            prefix="decided-recovery",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        admitted = await app.admit_work_attempt(
            run, execution=execution.model_copy(update={"lease_seconds": 1})
        )
        payload = {
            "interruption_type": "runtime_interrupted",
            "interruption_request_id": "decided-recovery-interruption",
        }
        interrupted = await app._runtime_session_store.transition_status_and_checkpoint(
            admitted.session_id,
            from_statuses={SessionStatus.RUNNING},
            to_status=SessionStatus.INTERRUPTING,
            checkpoint_transform=lambda _session, checkpoint: {
                **(checkpoint or {}),
                "pending_session_interrupt": payload,
            },
        )
        decision = await app._session_finalization.ensure_interruption_terminal_decision(
            session=interrupted,
            terminal_payload=payload,
            interruption_request_id=payload["interruption_request_id"],
        )
        assert decision is not None
        now[0] += timedelta(seconds=2)
        replacement = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        recovery = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="decided-recovery-claim-2",
            worker_id="decided-recovery-worker-2",
            generation=2,
            lease_seconds=300,
        )
        # Both the elected winner and an already-published winner must survive
        # the exact retry; neither may be turned into a running interaction.
        for _ in range(2):
            with pytest.raises(WorkAttemptRecoveryRequired, match="durable terminal decision"):
                await replacement.recover_work_attempt(recovery)
            session = await sessions.load(admitted.session_id)
            assert session is not None and session.status is SessionStatus.INTERRUPTED
            checkpoint = await sessions.load_checkpoint(admitted.session_id)
            assert invocation_terminal_decision_from_checkpoint(checkpoint) is None
            assert settled_invocation_terminal_decision_from_checkpoint(checkpoint) == decision
            events = await sessions.query_events(
                EventQuery(session_id=admitted.session_id, limit=100)
            )
            assert [
                r.event.id for r in events if r.event.type is EventType.INTERACTION_INTERRUPTED
            ] == [decision.interaction_event_id]
            assert [
                r.event.id for r in events if r.event.type is EventType.SESSION_INTERRUPTED
            ] == [decision.terminal_event_id]
            current = await tasks.load_work_attempt_admission(admitted.admission_id)
            assert current is not None and current.state is WorkAttemptAdmissionState.RECOVERING
        if backend != "memory":
            await sessions.close()
            if backend == "sqlite":
                await tasks.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_work_attempt_recovery_retries_after_session_only_interruption(
    backend: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        sessions = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "partial-interruption.sqlite")
            if backend == "sqlite"
            else PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        )
        tasks = InMemoryTaskStore(clock=lambda: now[0], ownership_clock=lambda: now[0])
        app, run, execution = await _configured_public_initial_admission(
            prefix="partial-interruption",
            sessions=sessions,
            tasks=tasks,
            redactor=SecretRedactor(),
        )
        admitted = await app.admit_work_attempt(
            run, execution=execution.model_copy(update={"lease_seconds": 1})
        )
        now[0] += timedelta(seconds=2)
        replacement = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        replacement.register_provider(_RecordingProvider(), default=True)
        replacement.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        engine = replacement._session_engine
        transition = (
            engine._session_finalization._transition_status_under_terminal_finalization_claim
        )
        fail_once = True

        async def fail_after_status(**kwargs):
            nonlocal fail_once
            result = await transition(**kwargs)
            if fail_once:
                fail_once = False
                raise RuntimeError("lost after session-only interruption")
            return result

        monkeypatch.setattr(
            engine._session_finalization,
            "_transition_status_under_terminal_finalization_claim",
            fail_after_status,
        )
        recovery = WorkAttemptRecoveryRequest(
            admission_id=admitted.admission_id,
            claim_id="partial-interruption-claim-2",
            worker_id="partial-interruption-worker-2",
            generation=2,
            lease_seconds=300,
        )
        with pytest.raises(RuntimeError, match="lost after session-only interruption"):
            await replacement.recover_work_attempt(recovery)
        interrupted = await sessions.load(admitted.session_id)
        assert interrupted is not None and interrupted.status is SessionStatus.INTERRUPTED
        recovering = await tasks.load_work_attempt_admission(admitted.admission_id)
        assert recovering is not None and recovering.state is WorkAttemptAdmissionState.RECOVERING
        recovered = await replacement.recover_work_attempt(recovery)
        assert recovered.state is WorkAttemptAdmissionState.ACTIVE
        assert recovered.claim == recovering.claim
        events = await sessions.query_events(EventQuery(session_id=admitted.session_id, limit=100))
        assert sum(r.event.type is EventType.INTERACTION_STARTED for r in events) == 1
        assert not any(
            r.event.type
            in {
                EventType.INTERACTION_INTERRUPTED,
                EventType.INTERACTION_FAILED,
                EventType.INTERACTION_COMPLETED,
            }
            for r in events
        )
        checkpoint = await sessions.load_checkpoint(admitted.session_id)
        assert invocation_terminal_decision_from_checkpoint(checkpoint) is None
        assert settled_invocation_terminal_decision_from_checkpoint(checkpoint) is None
        if backend != "memory":
            await sessions.close()

    asyncio.run(scenario())
