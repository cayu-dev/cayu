"""Authenticated owner facade. No model, session or delivery dispatcher is held."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Annotated, NamedTuple, TypeVar

from pydantic import Field, StrictInt

from cayu.collaboration._clarification_commands import (
    ClarificationCloseCommand,
    ClarificationCloseReceipt,
    ClarificationOpenCommand,
    ClarificationOpenReceipt,
)
from cayu.collaboration._clarification_state import ClarificationQuestionState
from cayu.collaboration._contracts import (
    MAX_ENVELOPE_BYTES,
    CollaborationConflict,
    CollaborationContractError,
    ContractValue,
    ExactConflict,
    ExactLookup,
    ExactMatch,
    ExactNotFound,
    ExactUnavailable,
    InitiatorBinding,
    ObjectRef,
    OperationRef,
)
from cayu.collaboration._coordinator import ParticipantCoordinator
from cayu.collaboration._diagnostics import STORE_BUSY, is_store_contention, safe_failure
from cayu.collaboration._mandate_validation import (
    MandateInput,
    MandateUse,
    validate_mandate_resolution,
)
from cayu.collaboration._ownership import _MutationOwners, _MutationScope
from cayu.collaboration._preparation import contract_bytes, prepare_contract, require_exact_contract
from cayu.collaboration._request_arbitration import (
    admit_in_transaction,
    outcome_in_transaction,
    progress_in_transaction,
    register_observation_in_transaction,
    unstarted_responsibility_is_local,
)
from cayu.collaboration._request_store import (
    accept_in_transaction,
    control_in_transaction,
    observation_operation,
    require_request_absence,
    require_request_event,
    retained_request,
)
from cayu.collaboration._request_text import read_text
from cayu.collaboration.access import (
    CollaborationAccessContext,
    CollaborationAccessDenied,
    CollaborationAccessGrant,
)
from cayu.collaboration.base import REQUEST_FAMILY, _key, _Repository, _stored_mode
from cayu.collaboration.clarifications import MAX_CLARIFICATION_POLICIES, ClarificationPolicy
from cayu.collaboration.exports import (
    RequestExportCapacityExceeded,
    SessionExportCapacityExceeded,
    SessionExportContended,
)
from cayu.collaboration.lifecycle import (
    CollaborationHistoryUnavailable,
    CollaborationNamespaceRetired,
)
from cayu.collaboration.mandates import (
    MandateAccessContext,
    MandateDenied,
    MandateResolution,
    MandateResolver,
    ResourceSelector,
    ResourceSelectorOwner,
)
from cayu.collaboration.participants import (
    CollaborationCapacityExceeded,
    CollaborationNotInitialized,
    CollaborationStoreBusy,
    CollaborationUnavailable,
    ParticipantAlias,
    ParticipantRef,
)
from cayu.collaboration.request_access import (
    PreparedAdmissionRegistration,
    RequestReceivingAuthorization,
    RequestReceivingOwner,
    RequestRegistration,
)
from cayu.collaboration.requests import (
    CollaborationRequest,
    RequestAdmissionCommand,
    RequestAdmissionReceipt,
    RequestAlias,
    RequestCommand,
    RequestControl,
    RequestControlCommand,
    RequestControlReceipt,
    RequestDueCursor,
    RequestDuePage,
    RequestEvent,
    RequestObservation,
    RequestObservationPage,
    RequestObservationReceipt,
    RequestOutcomeCommand,
    RequestOutcomeReceipt,
    RequestProgressCommand,
    RequestProgressReceipt,
    RequestReceipt,
    RequestSnapshot,
    RequestTooLarge,
    require_request_text,
)
from cayu.sessions._external_content import ExternalContentRef
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.budgets.binding import BudgetBinding
    from cayu.sessions.store import SessionStore

T = TypeVar("T")

_REQUEST_ERRORS = (
    CollaborationAccessDenied,
    CollaborationConflict,
    CollaborationContractError,
    CollaborationCapacityExceeded,
    CollaborationNotInitialized,
    CollaborationNamespaceRetired,
    CollaborationHistoryUnavailable,
    CollaborationUnavailable,
)


def _safe_request_failure(error: BaseException, redactor: SecretRedactor) -> BaseException:
    """Copy causal evidence before any public classification can discard it."""
    seen: set[int] = set()

    def copy(value: BaseException, depth: int) -> BaseException | None:
        if id(value) in seen:
            return None
        if len(seen) >= 64 or depth >= 16:
            return RuntimeError("Additional request failure evidence withheld.")
        seen.add(id(value))
        if isinstance(value, BaseExceptionGroup):
            children = []
            for child in value.exceptions:
                detached = copy(child, depth + 1)
                if detached is not None:
                    children.append(detached)
                if len(seen) >= 64:
                    break
            result = (
                BaseExceptionGroup("Request dependency failures.", children)
                if children
                else RuntimeError("Shared request failure already represented.")
            )
        else:
            result = safe_failure(value, redactor=redactor)
        if value.__cause__ is not None:
            result.__cause__ = copy(value.__cause__, depth + 1)
        if value.__context__ is not None:
            result.__context__ = copy(value.__context__, depth + 1)
        result.__suppress_context__ = value.__suppress_context__
        return result

    result = copy(error, 0)
    assert result is not None
    return result


class _Submission(ContractValue):
    request: (
        CollaborationRequest
        | RequestCommand
        | RequestControl
        | RequestControlCommand
        | RequestAdmissionCommand
    )
    context: MandateAccessContext
    # Only the submitted request's own text can need this much.
    max_input_bytes = MAX_ENVELOPE_BYTES + CollaborationRequest.max_input_bytes
    observation: RequestObservation | None = None
    content: ExternalContentRef | None = None
    allow_retention: bool = False
    clarification: ClarificationOpenCommand | ClarificationCloseCommand | None = None


class _DueQuery(ContractValue):
    context: MandateAccessContext
    cursor: RequestDueCursor
    limit: Annotated[StrictInt, Field(ge=1, le=64)]


class _ReceivingSubmission(ContractValue):
    command: RequestAdmissionCommand | RequestProgressCommand | RequestOutcomeCommand
    context: MandateAccessContext


class RequestObservationRead(NamedTuple):
    """Source-owned observation and the snapshot read at its same frontier.

    This is intentionally an internal result.  A consumer must not combine a
    coverage page with a separately fetched snapshot: publication between
    those reads could make evidence appear covered when it was not.
    """

    page: RequestObservationPage
    snapshot: RequestSnapshot


def _initiator(context: MandateAccessContext) -> InitiatorBinding:
    participant = context.participant
    return InitiatorBinding(
        issuer=context.issuer,
        principal=context.principal,
        mandate=context.mandate,
        participant=None
        if participant is None
        else ObjectRef(
            owner=participant.owner,
            kind="participant",
            object_id=participant.participant_id,
            incarnation=participant.incarnation,
        ),
        invocation_id=None,
        interaction_id=None,
    )


class RequestCoordinator:
    def __init__(
        self,
        *,
        participants: ParticipantCoordinator,
        registration: RequestRegistration | None,
        redactor: SecretRedactor,
        prepared_sessions: SessionStore | None = None,
        resolve_prepared_budget: Callable[..., Awaitable[BudgetBinding]] | None = None,
        read_prepared_budget: Callable[[BudgetBinding], Awaitable[None]] | None = None,
        read_producer_budget: Callable[..., Awaitable[object]] | None = None,
    ):
        self._participants = participants
        self._registration = registration
        self._redactor = redactor
        # Share the store's mutation ownership through an application-scoped view:
        # closing this application's requests must not close the shared store. Without
        # a request registration it still covers participant and wait operations.
        self._owners: _MutationOwners | _MutationScope = (
            participants._store._owners.scope(participants._registration.observation_timeout_s)
            if participants._store is not None and participants._registration is not None
            else _MutationOwners()
        )
        self._resource_owners = {}
        self._resolver_ref = None
        self._receiving_ref = None
        self._clarification_policies: dict[ObjectRef, ClarificationPolicy] = {}
        self._planning_policies = {}
        self._planning_readers = {}
        if registration is not None:
            if (
                type(registration) is not RequestRegistration
                or not isinstance(registration.mandates, MandateResolver)
                or type(registration.max_ttl_ms) is not int
                or not 1 <= registration.max_ttl_ms <= 2**53 - 1
                or type(registration.resource_owners) is not tuple
                or len(registration.resource_owners) > 32
                or type(registration.clarification_policies) is not tuple
                or len(registration.clarification_policies) > MAX_CLARIFICATION_POLICIES
                or type(registration.planning_policies) is not tuple
                or len(registration.planning_policies) > 32
                or type(registration.planning_readers) is not tuple
                or len(registration.planning_readers) > 32
            ):
                raise CollaborationContractError("Invalid request owner registration.")
            self._resolver_ref = prepare_contract(
                ObjectRef, registration.mandates.ref, redactor=redactor
            )
            for owner in registration.resource_owners:
                if (
                    not isinstance(owner, ResourceSelectorOwner)
                    or owner.owner in self._resource_owners
                ):
                    raise CollaborationContractError("Invalid request resource owner registration.")
                self._resource_owners[owner.owner] = owner
            if registration.prepared_admission is not None:
                from cayu.collaboration._recipient_admission_receiver import (
                    RecipientAdmissionReceivingOwner,
                )

                if (
                    type(registration.prepared_admission) is not PreparedAdmissionRegistration
                    or prepared_sessions is None
                ):
                    raise CollaborationContractError(
                        "Prepared admission dependencies are unavailable."
                    )
                registration = replace(
                    registration,
                    prepared_admission=PreparedAdmissionRegistration(
                        receiver=prepare_contract(
                            ObjectRef, registration.prepared_admission.receiver, redactor=redactor
                        )
                    ),
                    receiving_owner=RecipientAdmissionReceivingOwner(
                        ref=registration.prepared_admission.receiver,
                        sessions=prepared_sessions,
                        mandates=registration.mandates,
                        resolve_budget=resolve_prepared_budget,
                        read_budget=read_prepared_budget,
                        read_producer_budget=read_producer_budget,
                        now_ms=self._prepared_owner_time,
                        read_admission=self._prepared_read_admission,
                        delegate=registration.receiving_owner,
                        redactor=redactor,
                        resource_owners=self._resource_owners,
                    ),
                )
                self._registration = registration
            for candidate in registration.clarification_policies:
                policy = prepare_contract(ClarificationPolicy, candidate, redactor=redactor)
                if (
                    policy.reference.revision is None
                    or policy.reference.owner.application_scope
                    != self._resolver_ref.owner.application_scope
                    or policy.reference in self._clarification_policies
                ):
                    raise CollaborationContractError("Invalid clarification policy registration.")
                self._clarification_policies[policy.reference] = policy
            from cayu.collaboration.planning import (
                ConfiguredRequestPlanningPolicy,
                planning_policy_commitment,
            )

            for candidate in registration.planning_policies:
                policy = prepare_contract(
                    ConfiguredRequestPlanningPolicy, candidate, redactor=redactor
                )
                planning_policy_commitment(policy, redactor=redactor)
                from cayu.artifacts.resources import LocalArtifactResourceOwner
                from cayu.collaboration.planning import RequestPlanningFork, RequestPlanningFresh
                from cayu.collaboration.recipient_preparation import ForkRecipientPreparation

                for proposal in (policy.default, *(rule.proposal for rule in policy.rules)):
                    if isinstance(proposal, (RequestPlanningFresh, RequestPlanningFork)):
                        base = proposal.preparation
                        if isinstance(base, ForkRecipientPreparation):
                            base = base.base
                        if type(base.request_json) is not str:
                            # Only a plan's own copy names a prompt kept beside its request.
                            raise CollaborationContractError(
                                "A registered planning policy requires its complete prompts."
                            )
                        for resource in proposal.resources:
                            source = self._resource_owners.get(resource.acquisition.source)
                            destination = self._resource_owners.get(resource.transfer.destination)
                            if (
                                type(source) is not LocalArtifactResourceOwner
                                or type(destination) is not LocalArtifactResourceOwner
                            ):
                                raise CollaborationContractError(
                                    "Planning resource owners are not qualified."
                                )
                            source._validate_planning_registration(
                                resource.acquisition, resource.acquisition_permit
                            )
                            destination._validate_planning_registration(
                                resource.transfer, resource.transfer_permit, source=source
                            )
                if (
                    policy.reference.owner.application_scope
                    != self._resolver_ref.owner.application_scope
                    or policy.reference in self._planning_policies
                ):
                    raise CollaborationContractError("Invalid planning policy registration.")
                self._planning_policies[policy.reference] = policy
            from cayu.collaboration.request_access import (
                RequestAdmissionReader,
                RequestPlanningAdmissionReader,
            )

            for candidate in registration.planning_readers:
                if type(candidate) is not RequestPlanningAdmissionReader or not isinstance(
                    candidate.reader, RequestAdmissionReader
                ):
                    raise CollaborationContractError("Invalid planning prerequisite reader.")
                ref = prepare_contract(ObjectRef, candidate.reference, redactor=redactor)
                if (
                    ref.revision is None
                    or ref.owner.application_scope != self._resolver_ref.owner.application_scope
                    or ref in self._planning_readers
                ):
                    raise CollaborationContractError(
                        "Invalid planning prerequisite reader identity."
                    )
                self._planning_readers[ref] = candidate.reader
            if registration.receiving_owner is not None:
                if not isinstance(registration.receiving_owner, RequestReceivingOwner):
                    raise CollaborationContractError("Invalid receiving owner registration.")
                self._receiving_ref = prepare_contract(
                    ObjectRef, registration.receiving_owner.ref, redactor=redactor
                )
                if self._receiving_ref.revision is None:
                    raise CollaborationContractError("Receiving owner must have a pinned revision.")

    async def _prepared_owner_time(self) -> int:
        store, initialized = self._participants._ready()
        async with store._transaction(initialized.binding.application_scope, write=False) as tx:
            return await tx.now_ms()

    async def _prepared_read_admission(
        self, expected: RequestCommand
    ) -> tuple[RequestSnapshot, RequestAdmissionReceipt]:
        """Private receiving read under the already-held request control authorization."""
        store, initialized = self._participants._ready()
        async with store._transaction(initialized.binding.application_scope, write=False) as tx:
            prior = await retained_request(
                store, tx, initialized, expected.intent.request, expected.initiator, self._redactor
            )
            if prior is None or prior.admission_operation is None:
                raise CollaborationUnavailable("Retained admission is unavailable.")
            require_exact_contract(expected, prior.receipt.expected, redactor=self._redactor)
            operation = prior.admission_operation
            receipt = prepare_contract(
                RequestAdmissionReceipt,
                await tx.get(
                    "operations",
                    (operation.namespace_incarnation, operation.generation, operation.caller_key),
                ),
                redactor=self._redactor,
            )
            return prior, receipt

    def _require_clarification_policy(self, candidate: ClarificationPolicy) -> ClarificationPolicy:
        """Use a frozen explicit registration, never a caller-selected allowance.

        Historical commitments remain evidence after a registration changes;
        this check admits only new work under the currently registered policy.
        It must not be used to prevent settlement of older responsibility.
        """
        policy = prepare_contract(ClarificationPolicy, candidate, redactor=self._redactor)
        registered = self._clarification_policies.get(policy.reference)
        if registered is None:
            raise CollaborationAccessDenied("No matching clarification policy is registered.")
        require_exact_contract(registered, policy, redactor=self._redactor)
        return prepare_contract(ClarificationPolicy, registered, redactor=self._redactor)

    @property
    def owners(self) -> _MutationOwners | _MutationScope:
        """This application's collaboration mutation owners."""

        return self._owners

    async def close(self, *, timeout_s: float | None = None) -> None:
        await self._owners.drain(timeout_s=timeout_s)

    async def _dependency(self, operation: Callable[[], Awaitable[T]]) -> T:
        task = asyncio.current_task()
        baseline = 0 if task is None else task.cancelling()
        try:
            return await operation()
        except asyncio.CancelledError as error:
            if task is not None and task.cancelling() > baseline:
                raise
            # Snapshot before the retained task's cancelled state loses the
            # dependency's causal graph. This is not observer cancellation.
            failure = RuntimeError("Request dependency cancelled; reconcile exact state.")
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        # Leave the handler before raising: raw dependency context is private.
        raise failure

    async def _observe(self, operation: Awaitable[T]) -> T:
        from cayu.collaboration._preparation_progress import PreparationReadFailure

        failure: BaseException
        try:
            result = await operation
        except asyncio.CancelledError as error:
            failure = asyncio.CancelledError(
                "Request observation cancelled; reconcile exact state."
            )
            if error.__cause__ is not None:
                failure.__cause__ = _safe_request_failure(error.__cause__, self._redactor)
        except MandateDenied as error:
            failure = CollaborationAccessDenied("Request authority was denied.")
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except SessionExportCapacityExceeded as error:
            failure = RequestExportCapacityExceeded(error.reason)
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except SessionExportContended as error:
            failure = SessionExportContended()
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except CollaborationStoreBusy as error:
            failure = CollaborationStoreBusy(STORE_BUSY)
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except RequestTooLarge as error:
            failure = RequestTooLarge(error.reason, size=error.size, limit=error.limit)
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except _REQUEST_ERRORS as error:
            kind = next(kind for kind in _REQUEST_ERRORS if isinstance(error, kind))
            failure = kind("Request owner refused the operation; reconcile exact state.")
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except BaseExceptionGroup as error:
            fatal = error.subgroup(
                lambda value: (
                    not isinstance(value, (Exception, asyncio.CancelledError, BaseExceptionGroup))
                )
            )
            if fatal is not None:
                raise
            failure = CollaborationUnavailable("Request dependency failed; reconcile exact state.")
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        except Exception as error:
            failure = (
                CollaborationStoreBusy(STORE_BUSY)
                if is_store_contention(error)
                else CollaborationUnavailable("Request dependency failed; reconcile exact state.")
            )
            failure.__cause__ = _safe_request_failure(error, self._redactor)
        else:
            if type(result) is PreparationReadFailure:
                # A typed no-mutation result still crosses the public diagnostic
                # boundary. Reuse the same classification and detached evidence
                # as raised failures; keep the original private to its owner.
                async def rejected():
                    raise result.error

                try:
                    await self._observe(rejected())
                except Exception as error:
                    return PreparationReadFailure(error)
            return result
        raise failure

    async def due(
        self,
        *,
        context: MandateAccessContext,
        cursor: RequestDueCursor | None = None,
        limit: int = 32,
        wait_for_settlement: bool = False,
    ) -> RequestDuePage:
        value = prepare_contract(
            _DueQuery,
            {
                "context": context,
                "cursor": RequestDueCursor(after=0) if cursor is None else cursor,
                "limit": limit,
            },
            redactor=self._redactor,
        )

        async def owned():
            return await self._dependency(lambda: self._due(value))

        return await self._observe(
            self._owners.run(
                owned,
                key=("request_due_observation", object()),
                wait_for_settlement=wait_for_settlement,
                expectation=contract_bytes(value, redactor=self._redactor),
                redactor=self._redactor,
                failure_snapshot=lambda error: _safe_request_failure(error, self._redactor),
            )
        )

    def prepared_receiver_ref(self) -> ObjectRef:
        registration = self._registration
        if (
            registration is None
            or registration.prepared_admission is None
            or self._receiving_ref is None
        ):
            raise CollaborationUnavailable("Prepared recipient admission is not registered.")
        return prepare_contract(ObjectRef, self._receiving_ref, redactor=self._redactor)

    async def _due(self, query: _DueQuery) -> RequestDuePage:
        store, initialized = self._participants._ready()
        self._participants._capability(store, initialized, mutation=False, family=REQUEST_FAMILY)
        registration = self._registration
        resolver_ref = self._resolver_ref
        if registration is None or resolver_ref is None:
            raise CollaborationNotInitialized("No collaboration request owner is registered.")
        _, grant = self._participants._authorize(
            CollaborationAccessContext(principal=query.context.principal), "request_readback"
        )
        # Due inspection is a scope-wide maintenance API, not participant discovery.
        self._participants._require_refs(grant, (), create=True)
        require_exact_contract(
            resolver_ref,
            prepare_contract(ObjectRef, registration.mandates.ref, redactor=self._redactor),
            redactor=self._redactor,
        )
        async with registration.mandates.acquire(query.context) as raw:
            resolution = prepare_contract(MandateResolution, raw, redactor=self._redactor)
            async with store._transaction(initialized.binding.application_scope, write=False) as tx:
                now = await tx.now_ms()
            await asyncio.to_thread(
                partial(
                    validate_mandate_resolution,
                    resolution,
                    context=query.context,
                    resolver=resolver_ref,
                    use=MandateUse(
                        audience=initialized.owner,
                        scope=initialized.binding.application_scope,
                        actions=("readback",),
                        resources=(),
                        inputs=(),
                    ),
                    now_ms=now,
                    resource_owners=self._resource_owners,
                    redactor=self._redactor,
                )
            )
            async with store._transaction(initialized.binding.application_scope, write=False) as tx:
                await store._anchor(tx, initialized, self._redactor)
                now = await tx.now_ms()
                rows = await tx.scan_due_requests(
                    after=query.cursor.after, now_ms=now, limit=query.limit
                )
                records = []
                previous = query.cursor.after
                for raw in rows:
                    record = prepare_contract(RequestSnapshot, raw, redactor=self._redactor)
                    if (
                        record.state != "open"
                        or record.receipt.event.sequence <= previous
                        or record.next_due_at_ms > now
                    ):
                        raise CollaborationUnavailable("Due index conflicts with request evidence.")
                    expected = record.receipt.expected
                    exact = await retained_request(
                        store,
                        tx,
                        initialized,
                        expected.intent.request,
                        expected.initiator,
                        self._redactor,
                    )
                    if exact != record:
                        raise CollaborationUnavailable("Due request contradicts its acceptance.")
                    records.append(record)
                    previous = record.receipt.event.sequence
                if await tx.now_ms() >= min(
                    resolution.principal.expires_at_ms,
                    *(item.expires_at_ms for item in resolution.chain.entries),
                ):
                    raise CollaborationAccessDenied("Inspection authority expired during readback.")
            return self._participants._page(
                RequestDuePage,
                "items",
                tuple(records),
                lambda item: {"after": item.receipt.event.sequence},
                query.limit,
                evidence={"observed_at_ms": now},
            )

    async def accept(
        self, request: CollaborationRequest, *, context: MandateAccessContext
    ) -> RequestReceipt:
        if type(request) is CollaborationRequest:
            require_request_text(request.content)
        value = prepare_contract(
            _Submission, {"request": request, "context": context}, redactor=self._redactor
        )
        if not isinstance(value.request, CollaborationRequest):
            raise CollaborationContractError("Expected original request intent.")
        result = await self._run(value, mode="accept")
        assert isinstance(result, RequestSnapshot)
        return result.receipt

    async def inspect(
        self, expected: RequestCommand, *, context: MandateAccessContext, wait_for_settlement=False
    ) -> RequestSnapshot | None:
        value = prepare_contract(
            _Submission, {"request": expected, "context": context}, redactor=self._redactor
        )
        if not isinstance(value.request, RequestCommand):
            raise CollaborationContractError("Expected the complete accepted command.")
        result = await self._run(value, mode="inspect", wait_for_settlement=wait_for_settlement)
        assert result is None or isinstance(result, RequestSnapshot)
        return result

    async def read_text(
        self,
        expected: RequestCommand,
        *,
        context: MandateAccessContext,
        content: ExternalContentRef | None = None,
    ) -> str:
        """The request's complete text, or one its plans name, under inspection's checks."""
        value = prepare_contract(
            _Submission,
            {"request": expected, "context": context, "content": content},
            redactor=self._redactor,
        )
        if not isinstance(value.request, RequestCommand):
            raise CollaborationContractError("Expected the complete accepted command.")
        result = await self._run(value, mode="read_text")
        assert type(result) is str
        return result

    async def planning_text(self, expected: RequestCommand, content: ExternalContentRef) -> str:
        """Private read for a native owner that already holds its planning authority."""
        store, initialized = self._participants._ready()
        async with store._transaction(initialized.binding.application_scope, write=False) as tx:
            return await read_text(tx, expected.operation, content, redactor=self._redactor)

    async def close_clarification(
        self, command: ClarificationCloseCommand, *, context: MandateAccessContext
    ) -> ClarificationCloseReceipt:
        command = prepare_contract(ClarificationCloseCommand, command, redactor=self._redactor)
        value = prepare_contract(
            _Submission,
            {"request": command.expected, "clarification": command, "context": context},
            redactor=self._redactor,
        )
        require_exact_contract(
            command.initiator, _initiator(value.context), redactor=self._redactor
        )
        return await self._run(value, mode="close_clarification")

    async def lookup_clarification(
        self,
        expected: ClarificationOpenCommand | ClarificationCloseCommand,
        *,
        context: MandateAccessContext,
    ) -> ExactLookup[ClarificationOpenReceipt | ClarificationCloseReceipt]:
        return await self._lookup_clarification(expected, context=context, include_state=False)

    async def inspect_clarification(
        self, expected: ClarificationOpenCommand, *, context: MandateAccessContext
    ) -> ExactLookup[ClarificationQuestionState]:
        expected = prepare_contract(ClarificationOpenCommand, expected, redactor=self._redactor)
        return await self._lookup_clarification(expected, context=context, include_state=True)

    async def _lookup_clarification(
        self,
        expected: ClarificationOpenCommand | ClarificationCloseCommand,
        *,
        context: MandateAccessContext,
        include_state: bool,
    ):
        schema = (
            ClarificationCloseCommand
            if isinstance(expected, ClarificationCloseCommand)
            else ClarificationOpenCommand
        )
        expected = prepare_contract(schema, expected, redactor=self._redactor)
        value = prepare_contract(
            _Submission,
            {"request": expected.expected, "clarification": expected, "context": context},
            redactor=self._redactor,
        )
        try:
            return await self._run(
                value, mode="inspect_clarification" if include_state else "lookup_clarification"
            )
        except (CollaborationUnavailable, CollaborationContractError):
            return ExactUnavailable()

    async def lookup(
        self,
        expected: RequestCommand | RequestControlCommand,
        *,
        context: MandateAccessContext,
        wait_for_settlement=False,
    ) -> ExactLookup[RequestReceipt | RequestControlReceipt]:
        # Authorization failures remain denials; only qualified readback failure
        # becomes the fourth exact-lookup alternative.
        schema = (
            RequestControlCommand if isinstance(expected, RequestControlCommand) else RequestCommand
        )
        expected = prepare_contract(schema, expected, redactor=self._redactor)
        context = prepare_contract(MandateAccessContext, context, redactor=self._redactor)
        try:
            if isinstance(expected, RequestControlCommand):
                result = await self._run(
                    prepare_contract(
                        _Submission,
                        {"request": expected, "context": context},
                        redactor=self._redactor,
                    ),
                    mode="lookup_control",
                    wait_for_settlement=wait_for_settlement,
                )
                return (
                    ExactNotFound()
                    if result is None
                    else ExactMatch[RequestControlReceipt](receipt=result)
                )
            result = await self.inspect(
                expected, context=context, wait_for_settlement=wait_for_settlement
            )
        except CollaborationConflict:
            return ExactConflict()
        except (CollaborationUnavailable, CollaborationContractError):
            return ExactUnavailable()
        return (
            ExactNotFound()
            if result is None
            else ExactMatch[RequestReceipt](receipt=result.receipt)
        )

    async def lookup_control_intent(
        self, request: RequestControl, *, context: MandateAccessContext
    ):
        """Read an exact control using the same owner-minted authority tuple.

        This is readback only: absence cannot dispatch control or settle its
        responsibility. The ordinary lookup retains current access checks.
        """
        request = prepare_contract(RequestControl, request, redactor=self._redactor)
        context = prepare_contract(MandateAccessContext, context, redactor=self._redactor)
        _, initialized = self._participants._ready()
        command = prepare_contract(
            RequestControlCommand,
            {
                "operation": request.operation,
                "kind": request.kind,
                "source": initialized.owner,
                "destination": initialized.owner,
                "initiator": _initiator(context),
                "intent": request,
            },
            redactor=self._redactor,
        )
        return await self.lookup(command, context=context, wait_for_settlement=True)

    async def control(
        self, request: RequestControl, *, context: MandateAccessContext, wait_for_settlement=False
    ) -> RequestControlReceipt:
        value = prepare_contract(
            _Submission, {"request": request, "context": context}, redactor=self._redactor
        )
        if not isinstance(value.request, RequestControl):
            raise CollaborationContractError("Expected a request control.")
        result = await self._run(value, mode="control", wait_for_settlement=wait_for_settlement)
        assert isinstance(result, RequestControlReceipt)
        return result

    async def _reconcile_producer_control(self, receipt: RequestControlReceipt):
        """Close native launch after source election, before acknowledging control."""
        from cayu.collaboration._producer_store import (
            acknowledge_native_exclusion,
            read_request_output,
        )
        from cayu.collaboration._recipient_admission_receiver import (
            RecipientAdmissionReceivingOwner,
        )

        store, initialized = self._participants._ready()
        async with store._transaction(initialized.owner.application_scope, write=False) as tx:
            record = await read_request_output(
                tx, receipt.expected.intent.expected, redactor=self._redactor
            )
            if record is not None and record.cleanup_ack is not None:
                from cayu.collaboration._producer_cleanup_finalization import read_finalization
                from cayu.collaboration._producer_contracts import (
                    ProducerAdmittedCleanup,
                    ProducerCleanupRecord,
                )

                final = await read_finalization(tx, record, redactor=self._redactor)
                if final is None or not (
                    (
                        isinstance(record.cleanup, ProducerAdmittedCleanup)
                        and record.cleanup.evidence.terminal_kind == "closure"
                        and record.cleanup.evidence.terminal == receipt.expected.operation
                    )
                    or (
                        isinstance(record.cleanup, ProducerCleanupRecord)
                        and record.cleanup.exclusion.control_operation == receipt.expected.operation
                    )
                ):
                    raise CollaborationUnavailable("Producer closure finalization conflicts.")
                # This source acceptance includes the exact native cleanup ACK.
                # Replay must not address a deleted or reused public session ID.
                return receipt
        if record is None:
            return receipt
        registration = self._registration
        receiver = None if registration is None else registration.receiving_owner
        if type(receiver) is not RecipientAdmissionReceivingOwner:
            raise CollaborationUnavailable("Producer closure requires its registered native owner.")
        from cayu.collaboration._producer_contracts import ProducerCleanupRecord
        from cayu.runtime._producer_output_store import NativeProducerAdmissionWon

        try:
            # Source acceptance already authenticates exclusion. Repeating the
            # native exclusion after a lost cleanup ACK would address a deleted
            # or reused public session ID instead of its independent ACK record.
            exclusion = (
                record.cleanup.exclusion
                if isinstance(record.cleanup, ProducerCleanupRecord)
                else await receiver._exclude_producer_after_control(record, receipt)
            )
        except NativeProducerAdmissionWon:
            # Closure is durable, but a won launch cannot be described as an
            # inert exclusion. This qualified request-only capability requires
            # stop, not continued execution under an inferred independent duty.
            # Stop acceptance settles neither the output permit nor accounting.
            from cayu.collaboration._producer_disposition import _service_native_stop

            await _service_native_stop(receiver, record, receipt, redactor=self._redactor)
            return receipt
        # No source transaction is held over this foreign owner call. If native
        # dispatch already won, source closure remains durable with pending stop
        # responsibility; no inert settlement is fabricated.
        async with store._transaction(initialized.owner.application_scope, write=True) as tx:
            cleanup = await acknowledge_native_exclusion(
                store, tx, initialized, record.command, receipt, exclusion, redactor=self._redactor
            )
            acknowledged = await read_request_output(
                tx, receipt.expected.intent.expected, redactor=self._redactor
            )
            if acknowledged is None:
                raise CollaborationUnavailable("Producer cleanup acknowledgement is unavailable.")
        native = await receiver._acknowledge_producer_cleanup(acknowledged, receipt, cleanup)
        from cayu.collaboration._producer_cleanup_finalization import (
            _received_native_cleanup,
            finalize_cleanup,
        )

        authority = _received_native_cleanup(record.command, native, self._redactor)
        async with store._transaction(initialized.owner.application_scope, write=True) as tx:
            await finalize_cleanup(
                store,
                tx,
                initialized,
                record.command,
                native,
                authority=authority,
                redactor=self._redactor,
            )
        return receipt

    async def admit(
        self, command: RequestAdmissionCommand, *, context: MandateAccessContext
    ) -> RequestAdmissionReceipt:
        return await self._trusted_mutation(
            command, context=context, operation=admit_in_transaction
        )

    async def lookup_admission(
        self,
        expected: RequestAdmissionCommand,
        *,
        context: MandateAccessContext,
        wait_for_settlement=False,
    ) -> ExactLookup[RequestAdmissionReceipt]:
        value = prepare_contract(
            _Submission, {"request": expected, "context": context}, redactor=self._redactor
        )
        if not isinstance(value.request, RequestAdmissionCommand):
            raise CollaborationContractError("Admission readback requires an exact command.")
        try:
            return await self._run(
                value, mode="lookup_admission", wait_for_settlement=wait_for_settlement
            )
        except (CollaborationUnavailable, CollaborationContractError):
            return ExactUnavailable()

    async def progress(
        self, command: RequestProgressCommand, *, context: MandateAccessContext
    ) -> RequestProgressReceipt:
        return await self._trusted_mutation(
            command, context=context, operation=progress_in_transaction
        )

    async def outcome(
        self, command: RequestOutcomeCommand, *, context: MandateAccessContext
    ) -> RequestOutcomeReceipt:
        return await self._trusted_mutation(
            command, context=context, operation=outcome_in_transaction
        )

    async def observe(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
    ) -> RequestObservationReceipt:
        return await self._observe_source(
            expected, observation, context=context, allow_retention=False
        )

    async def _observe_retained_source(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
        wait_for_settlement=False,
    ) -> RequestObservationReceipt:
        return await self._observe_source(
            expected,
            observation,
            context=context,
            allow_retention=True,
            wait_for_settlement=wait_for_settlement,
        )

    async def _authorize_retained_source(
        self,
        expected: RequestCommand,
        *,
        context: MandateAccessContext,
        wait_for_settlement=False,
    ) -> None:
        """Authorize a frozen source command without rereading its record."""
        expected = prepare_contract(RequestCommand, expected, redactor=self._redactor)
        value = prepare_contract(
            _Submission,
            {"request": expected, "context": context},
            redactor=self._redactor,
        )
        await self._run(value, mode="authorize_retained", wait_for_settlement=wait_for_settlement)

    async def _observe_source(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
        allow_retention: bool,
        wait_for_settlement=False,
    ) -> RequestObservationReceipt:
        expected = prepare_contract(RequestCommand, expected, redactor=self._redactor)
        observation = prepare_contract(RequestObservation, observation, redactor=self._redactor)
        value = prepare_contract(
            _Submission,
            {"request": expected, "context": context, "observation": observation},
            redactor=self._redactor,
        )
        value = value.model_copy(update={"allow_retention": allow_retention})
        return await self._run(
            value, mode="register_observation", wait_for_settlement=wait_for_settlement
        )

    async def read_observation(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
    ) -> RequestObservationPage:
        expected = prepare_contract(RequestCommand, expected, redactor=self._redactor)
        observation = prepare_contract(RequestObservation, observation, redactor=self._redactor)
        value = prepare_contract(
            _Submission,
            {"request": expected, "context": context, "observation": observation},
            redactor=self._redactor,
        )
        result = await self._run(value, mode="read_observation")
        assert isinstance(result, RequestObservationPage)
        return result

    async def read_observation_source(
        self,
        expected: RequestCommand,
        observation: RequestObservation,
        *,
        context: MandateAccessContext,
        wait_for_settlement=False,
    ) -> RequestObservationRead:
        """Read coverage and the authenticated source snapshot atomically."""
        expected = prepare_contract(RequestCommand, expected, redactor=self._redactor)
        observation = prepare_contract(RequestObservation, observation, redactor=self._redactor)
        value = prepare_contract(
            _Submission,
            {"request": expected, "context": context, "observation": observation},
            redactor=self._redactor,
        )
        result = await self._run(
            value, mode="read_observation_source", wait_for_settlement=wait_for_settlement
        )
        if not isinstance(result, RequestObservationRead):
            raise CollaborationUnavailable("Observation source read is unavailable.")
        return result

    async def _trusted_mutation(
        self, command, *, context, operation, wait_for_settlement: bool = False
    ):
        if self._registration is None:
            raise CollaborationNotInitialized("No collaboration request owner is registered.")
        value = prepare_contract(
            _ReceivingSubmission,
            {"command": command, "context": context},
            redactor=self._redactor,
        )

        async def owned():
            return await self._dependency(lambda: self._receive_held(value, operation))

        return await self._observe(
            self._owners.run(
                owned,
                key=("request_receiver", object()),
                expectation=contract_bytes(value, redactor=self._redactor),
                redactor=self._redactor,
                failure_snapshot=lambda error: _safe_request_failure(error, self._redactor),
                wait_for_settlement=wait_for_settlement,
            )
        )

    async def _receive_held(self, value: _ReceivingSubmission, operation):
        registration = self._registration
        assert registration is not None
        receiver = registration.receiving_owner
        command, context = value.command, value.context
        initiating = (
            command.publisher if isinstance(command, RequestProgressCommand) else command.initiator
        )
        require_exact_contract(initiating, _initiator(context), redactor=self._redactor)
        selected = command.expected.intent.selection
        if context.participant != selected.recipient.reference:
            raise CollaborationAccessDenied("Receiving principal is not the selected recipient.")
        store, initialized = self._participants._ready()
        self._participants._capability(store, initialized, mutation=False, family=REQUEST_FAMILY)
        _, grant = self._participants._authorize(
            CollaborationAccessContext(principal=context.principal), "request_readback"
        )
        self._participants._require_refs(
            grant, (selected.sender.reference, selected.recipient.reference)
        )
        # A committed operation is replayed from the collaboration store before
        # consulting the producer.  Producer authority may have expired or
        # been retired after the durable receipt was published; replay must not
        # turn that acknowledgement-loss/retry path into a new source read.
        key = (
            command.operation.namespace_incarnation,
            command.operation.generation,
            command.operation.caller_key,
        )
        async with store._transaction(initialized.binding.application_scope, write=False) as tx:
            if await tx.get("operations", key) is not None:
                return await operation(store, tx, initialized, command, redactor=self._redactor)
        if isinstance(command, RequestOutcomeCommand) and command.outcome == "declined":
            declined = await self._decline_unstarted(command, context=context, operation=operation)
            if declined is not None:
                return declined
        # Only new work needs the currently registered receiver. A deployment
        # change cannot reinterpret or prevent replay of exact committed evidence.
        if receiver is None or self._receiving_ref is None:
            raise CollaborationUnavailable("No qualified receiving owner is registered.")
        require_exact_contract(
            self._receiving_ref,
            prepare_contract(ObjectRef, receiver.ref, redactor=self._redactor),
            redactor=self._redactor,
        )
        if isinstance(command, RequestAdmissionCommand) and command.prepared is not None:
            from cayu.collaboration.prepared_admission import (
                ForkRecipientAdmissionTarget,
                FreshRecipientAdmissionTarget,
            )

            supported_versions = {
                "fresh": {1, 2, 3, 4},
                "continue": {2, 3, 4},
                "fork": {3, 4},
            }[command.prepared.target.kind]
            if (
                isinstance(
                    command.prepared.target,
                    (FreshRecipientAdmissionTarget, ForkRecipientAdmissionTarget),
                )
                and command.prepared.target.resources
            ):
                supported_versions = {4}
            if (
                type(receiver.prepared_admission_version) is not int
                or receiver.prepared_admission_version not in supported_versions
            ):
                raise CollaborationUnavailable(
                    "Receiving owner does not qualify prepared admission."
                )
            require_exact_contract(
                command.prepared.receiver, self._receiving_ref, redactor=self._redactor
            )
        async with receiver.acquire(command, context=context) as raw:
            authority = prepare_contract(
                RequestReceivingAuthorization, raw, redactor=self._redactor
            )
            require_exact_contract(command, authority.command, redactor=self._redactor)
            require_exact_contract(self._receiving_ref, authority.receiver, redactor=self._redactor)
            async with store._transaction(initialized.binding.application_scope, write=False) as tx:
                if await tx.now_ms() >= authority.expires_at_ms:
                    raise CollaborationAccessDenied("Receiving read authority expired.")
            settlement = authority.settlement
            if settlement is None and (
                isinstance(command, RequestOutcomeCommand)
                or (isinstance(command, RequestAdmissionCommand) and command.decision == "decline")
            ):
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    prior = await retained_request(
                        store,
                        tx,
                        initialized,
                        command.expected.intent.request,
                        command.expected.initiator,
                        self._redactor,
                    )
                if prior is None:
                    raise CollaborationUnavailable("Request responsibility is unavailable.")
                settlement = await receiver.settlement(command, prior.permit, context=context)
            self._participants._capability(store, initialized, mutation=True, family=REQUEST_FAMILY)
            async with store._transaction(initialized.binding.application_scope, write=True) as tx:
                if await tx.now_ms() >= authority.expires_at_ms:
                    raise CollaborationAccessDenied(
                        "Receiving authority expired before publication."
                    )
                if isinstance(command, RequestAdmissionCommand):
                    return await operation(
                        store,
                        tx,
                        initialized,
                        command,
                        settlement=settlement,
                        redactor=self._redactor,
                    )
                if isinstance(command, RequestOutcomeCommand):
                    return await operation(
                        store,
                        tx,
                        initialized,
                        command,
                        settlement=settlement,
                        redactor=self._redactor,
                    )
                return await operation(store, tx, initialized, command, redactor=self._redactor)

    async def _decline_unstarted(
        self, command: RequestOutcomeCommand, *, context: MandateAccessContext, operation
    ) -> RequestOutcomeReceipt | None:
        """Decline under the recipient's own mandate, or None when work was started.

        Nothing was started, so there is no producer evidence for a receiving
        owner to authenticate. The recipient needs the access grant and mandate
        that a planned decline needs.
        """
        registration, resolver_ref = self._registration, self._resolver_ref
        assert registration is not None and resolver_ref is not None
        store, initialized = self._participants._ready()
        scope = initialized.binding.application_scope
        async with store._transaction(scope, write=False) as tx:
            prior = await retained_request(
                store,
                tx,
                initialized,
                command.expected.intent.request,
                command.expected.initiator,
                self._redactor,
            )
            if prior is None:
                raise CollaborationUnavailable("Request acceptance is unavailable.")
            if prior.state != "open":
                raise CollaborationConflict("Request is already terminal or unavailable.")
            if prior.revision != command.expected_revision:
                raise CollaborationConflict("Request outcome revision changed.")
            if not await unstarted_responsibility_is_local(
                store, tx, initialized, prior, redactor=self._redactor
            ):
                return None
        # Readback authority alone must not close a request.
        selected = command.expected.intent.selection
        _, grant = self._participants._authorize(
            CollaborationAccessContext(principal=context.principal), "request_accept"
        )
        self._participants._require_refs(
            grant, (selected.sender.reference, selected.recipient.reference)
        )
        require_exact_contract(
            resolver_ref,
            prepare_contract(ObjectRef, registration.mandates.ref, redactor=self._redactor),
            redactor=self._redactor,
        )
        async with registration.mandates.acquire(context) as raw:
            resolution = prepare_contract(MandateResolution, raw, redactor=self._redactor)
            async with store._transaction(scope, write=False) as tx:
                now = await tx.now_ms()
            validate_mandate_resolution(
                resolution,
                context=context,
                resolver=resolver_ref,
                use=MandateUse(
                    audience=initialized.owner,
                    scope=scope,
                    actions=("readback", "prepare"),
                    resources=(),
                    inputs=(),
                ),
                now_ms=now,
                resource_owners=self._resource_owners,
                redactor=self._redactor,
            )
            self._participants._capability(store, initialized, mutation=True, family=REQUEST_FAMILY)
            async with store._transaction(scope, write=True) as tx:
                if await tx.now_ms() >= min(
                    resolution.principal.expires_at_ms,
                    *(entry.expires_at_ms for entry in resolution.chain.entries),
                ):
                    raise CollaborationAccessDenied(
                        "Receiving authority expired before publication."
                    )
                # The transaction compares the revision again, so an admission or
                # control that committed meanwhile wins.
                return await operation(store, tx, initialized, command, redactor=self._redactor)
        # A resolver that suppresses a failure cannot manufacture a decline.
        raise CollaborationUnavailable("Request decline did not settle.")

    async def _run(self, value: _Submission, *, mode: str, wait_for_settlement=False):
        if self._registration is None:
            raise CollaborationNotInitialized("No collaboration request owner is registered.")
        operation = value.request.operation

        async def owned():
            return await self._dependency(lambda: self._held(value, mode=mode))

        return await self._observe(
            self._owners.run(
                owned,
                key=(
                    mode,
                    operation.application_scope,
                    operation.namespace_incarnation,
                    operation.generation,
                    operation.caller_key,
                    # An identical claim does not authenticate another observer.
                    # Each retained task runs its own guard; the transaction owns
                    # exact mutation replay across applications and processes.
                    object(),
                ),
                expectation=contract_bytes(value, redactor=self._redactor),
                redactor=self._redactor,
                failure_snapshot=lambda error: _safe_request_failure(error, self._redactor),
                wait_for_settlement=wait_for_settlement,
            )
        )

    async def _require_retained_read_grant(
        self, tx: _Repository, operation: OperationRef, grant: CollaborationAccessGrant
    ) -> None:
        """Authorize frozen participants before revealing any exact-key outcome.

        Called inside the same read transaction as comparison. No alias lookup
        may replace the participants selected by the retained operation.
        """
        if grant.participants is None:
            return
        raw = await tx.get(
            "operations",
            (operation.namespace_incarnation, operation.generation, operation.caller_key),
        )
        if raw is None:
            return
        mode = _stored_mode(raw)
        if mode == "request":
            receipt = prepare_contract(RequestReceipt, raw, redactor=self._redactor)
            selected = receipt.expected.intent.selection
        elif mode == "request_control":
            control = prepare_contract(RequestControlReceipt, raw, redactor=self._redactor)
            selected = control.expected.intent.expected.intent.selection
        else:
            from cayu.collaboration._request_receipts import request_receipt_metadata

            metadata = request_receipt_metadata(raw, redactor=self._redactor)
            if metadata is None:
                # Another operation family is not evidence of request read access.
                raise CollaborationAccessDenied("Operation is outside request read authority.")
            selected = metadata.expected.intent.selection
        self._participants._require_refs(
            grant, (selected.sender.reference, selected.recipient.reference)
        )

    async def _held(self, value: _Submission, *, mode: str):
        store, initialized = self._participants._ready()
        self._participants._capability(
            store,
            initialized,
            mutation=False,
            family=REQUEST_FAMILY,
        )
        registration = self._registration
        assert registration is not None and self._resolver_ref is not None
        resolver_ref = self._resolver_ref
        context = value.context
        raw_request = value.request
        command = (
            raw_request
            if isinstance(raw_request, RequestCommand)
            else raw_request.intent.expected
            if isinstance(raw_request, RequestControlCommand)
            else raw_request.expected
            if isinstance(raw_request, (RequestControl, RequestAdmissionCommand))
            else None
        )
        if isinstance(raw_request, CollaborationRequest):
            request = raw_request
        else:
            assert isinstance(command, RequestCommand)
            request = command.intent.request
            selected = command.intent.selection
        assert isinstance(request, CollaborationRequest)
        if command is None:
            selected = None
        if request.sender.owner != initialized.owner:
            raise CollaborationConflict("Request belongs to another collaboration owner.")
        _, read_grant = self._participants._authorize(
            CollaborationAccessContext(principal=context.principal), "request_readback"
        )
        declared = (
            (
                selected.sender.reference,
                selected.recipient.reference,
            )
            if selected is not None
            else (request.sender, request.target)
            if isinstance(request.target, ParticipantRef)
            else (request.sender,)
        )
        self._participants._require_refs(read_grant, declared)
        require_exact_contract(
            self._resolver_ref,
            prepare_contract(ObjectRef, registration.mandates.ref, redactor=self._redactor),
            redactor=self._redactor,
        )
        async with registration.mandates.acquire(context) as raw_resolution:
            resolution = prepare_contract(
                MandateResolution, raw_resolution, redactor=self._redactor
            )
            permission_deadline = min(
                resolution.principal.expires_at_ms,
                *(entry.expires_at_ms for entry in resolution.chain.entries),
            )

            async def validate(actions):
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    now = await tx.now_ms()
                resources = (
                    tuple(ResourceSelector(resource=ref) for ref in request.inputs)
                    if "consult" in actions
                    else ()
                )
                use = MandateUse(
                    audience=initialized.owner,
                    scope=initialized.binding.application_scope,
                    actions=actions,
                    resources=resources,
                    inputs=tuple(
                        MandateInput(source=ref, channel="prompt") for ref in request.inputs
                    )
                    if resources
                    else (),
                )
                return await asyncio.to_thread(
                    partial(
                        validate_mandate_resolution,
                        resolution,
                        context=context,
                        resolver=resolver_ref,
                        use=use,
                        now_ms=now,
                        resource_owners=self._resource_owners,
                        redactor=self._redactor,
                    )
                )

            await validate(("readback",))
            if mode == "authorize_retained":
                return None
            if mode == "lookup_admission":
                from cayu.collaboration._prepared_admission_store import (
                    lookup_admission_in_transaction,
                )

                assert isinstance(raw_request, RequestAdmissionCommand)
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    await self._require_retained_read_grant(tx, raw_request.operation, read_grant)
                    await self._require_retained_read_grant(
                        tx, raw_request.expected.operation, read_grant
                    )
                    try:
                        result = await lookup_admission_in_transaction(
                            store, tx, initialized, raw_request, redactor=self._redactor
                        )
                    except CollaborationConflict:
                        result = ExactConflict()
                    except (CollaborationUnavailable, CollaborationContractError):
                        result = ExactUnavailable()
                    if await tx.now_ms() >= permission_deadline:
                        raise CollaborationAccessDenied("Admission read authority expired.")
                return result
            if mode in {"lookup_clarification", "inspect_clarification"}:
                from cayu.collaboration._clarification_store import (
                    lookup_clarification_in_transaction,
                )

                if value.clarification is None:
                    raise CollaborationContractError(
                        "Clarification readback requires exact intent."
                    )
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    await self._require_retained_read_grant(
                        tx, value.clarification.operation, read_grant
                    )
                    if isinstance(value.clarification, ClarificationCloseCommand):
                        await self._require_retained_read_grant(
                            tx, value.clarification.question, read_grant
                        )
                    # Compare only inside the held authorization and snapshot.
                    # Later guard cleanup failures are not operation conflicts.
                    try:
                        result = await lookup_clarification_in_transaction(
                            store,
                            tx,
                            initialized,
                            value.clarification,
                            redactor=self._redactor,
                            include_state=mode == "inspect_clarification",
                        )
                    except CollaborationConflict:
                        result = ExactConflict()
                    except (CollaborationUnavailable, CollaborationContractError):
                        result = ExactUnavailable()
                    if await tx.now_ms() >= permission_deadline:
                        raise CollaborationAccessDenied("Clarification read authority expired.")
                    return result
            if mode == "close_clarification":
                from cayu.collaboration._clarification_store import close_in_transaction

                closure = value.clarification
                if not isinstance(closure, ClarificationCloseCommand):
                    raise CollaborationContractError("Clarification closure requires exact intent.")
                await validate(("readback", "administer"))
                _, control_grant = self._participants._authorize(
                    CollaborationAccessContext(principal=context.principal), "request_control"
                )
                self._participants._require_refs(control_grant, declared)
                self._participants._capability(
                    store, initialized, mutation=True, family=REQUEST_FAMILY
                )
                async with store._transaction(
                    initialized.binding.application_scope, write=True
                ) as tx:
                    await self._require_retained_read_grant(tx, closure.question, control_grant)
                    await self._require_retained_read_grant(tx, closure.operation, control_grant)
                    if await tx.now_ms() >= permission_deadline:
                        raise CollaborationAccessDenied("Clarification closure authority expired.")
                    return await close_in_transaction(
                        store, tx, initialized, closure, redactor=self._redactor
                    )
            original_initiator = _initiator(context) if command is None else command.initiator
            async with store._transaction(initialized.binding.application_scope, write=False) as tx:
                await self._require_retained_read_grant(tx, request.operation, read_grant)
                found = await retained_request(
                    store, tx, initialized, request, original_initiator, self._redactor
                )
                if await tx.now_ms() >= permission_deadline:
                    raise CollaborationAccessDenied("Read authority expired during inspection.")
            if found is not None:
                chosen = found.receipt.expected.intent.selection
                self._participants._require_refs(
                    read_grant, (chosen.sender.reference, chosen.recipient.reference)
                )
                if command is not None:
                    require_exact_contract(command, found.receipt.expected, redactor=self._redactor)
                if mode in ("inspect", "accept"):
                    return found
                if mode == "read_text":
                    content = value.content or found.receipt.expected.intent.request.content
                    if not isinstance(content, ExternalContentRef):
                        return content
                    async with store._transaction(
                        initialized.binding.application_scope, write=False
                    ) as tx:
                        text = await read_text(
                            tx, request.operation, content, redactor=self._redactor
                        )
                        if await tx.now_ms() >= permission_deadline:
                            raise CollaborationAccessDenied("Read authority expired during read.")
                    return text
            elif mode == "read_text":
                raise CollaborationUnavailable("Request acceptance is unavailable.")
            elif mode == "inspect":
                assert command is not None
                assert selected is not None
                self._participants._require_refs(
                    read_grant,
                    (
                        selected.sender.reference,
                        selected.recipient.reference,
                    ),
                )
                return None
            if mode == "lookup_control":
                assert isinstance(raw_request, RequestControlCommand)
                self._participants._require_refs(
                    read_grant,
                    (
                        raw_request.intent.expected.intent.selection.sender.reference,
                        raw_request.intent.expected.intent.selection.recipient.reference,
                    ),
                )
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    await self._require_retained_read_grant(tx, raw_request.operation, read_grant)
                    raw = await tx.get("operations", _key(raw_request))
                    if raw is None:
                        await require_request_absence(
                            store, tx, initialized, raw_request.operation, self._redactor
                        )
                        return None
                    if _stored_mode(raw) != "request_control":
                        raise CollaborationConflict("Control key has another operation.")
                    replay = prepare_contract(RequestControlReceipt, raw, redactor=self._redactor)
                    require_exact_contract(raw_request, replay.expected, redactor=self._redactor)
                    await require_request_event(tx, replay.event, self._redactor)
                    if found is None or found.terminal != replay:
                        raise CollaborationUnavailable("Control receipt contradicts request state.")
                    if await tx.now_ms() >= permission_deadline:
                        raise CollaborationAccessDenied("Read authority expired during replay.")
                    return replay
            if mode == "register_observation":
                if found is None or command is None or value.observation is None:
                    raise CollaborationUnavailable(
                        "Observation requires retained request authority."
                    )
                self._participants._capability(
                    store, initialized, mutation=True, family=REQUEST_FAMILY
                )
                async with store._transaction(
                    initialized.binding.application_scope, write=True
                ) as tx:
                    if await tx.now_ms() >= permission_deadline:
                        raise CollaborationAccessDenied("Observation authority expired.")
                    return await register_observation_in_transaction(
                        store,
                        tx,
                        initialized,
                        command,
                        value.observation,
                        initiator=_initiator(context),
                        allow_retention=value.allow_retention,
                        redactor=self._redactor,
                    )
            if mode in {"read_observation", "read_observation_source"}:
                if found is None or command is None or value.observation is None:
                    raise CollaborationUnavailable(
                        "Observation requires retained request authority."
                    )
                wanted = value.observation
                operation = observation_operation(command, wanted.key)
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    # Reload under the same transaction as the source frontier.
                    # The earlier permission lookup is not a coverage snapshot.
                    anchor = await store._anchor(tx, initialized, self._redactor)
                    current_request = await retained_request(
                        store, tx, initialized, request, original_initiator, self._redactor
                    )
                    if current_request is None:
                        raise CollaborationUnavailable("Observation request is unavailable.")
                    current = next(
                        (item for item in current_request.observations if item.key == wanted.key),
                        None,
                    )
                    if current is None:
                        raise CollaborationUnavailable("Observation registration is unavailable.")
                    raw = await tx.get(
                        "operations",
                        (
                            operation.namespace_incarnation,
                            operation.generation,
                            operation.caller_key,
                        ),
                    )
                    if raw is None:
                        raise CollaborationUnavailable("Observation receipt is unavailable.")
                    registration = prepare_contract(
                        RequestObservationReceipt, raw, redactor=self._redactor
                    )
                    require_exact_contract(registration.expected, command, redactor=self._redactor)
                    require_exact_contract(registration.intent, wanted, redactor=self._redactor)
                    require_exact_contract(
                        registration.observation, current, redactor=self._redactor
                    )
                    await require_request_event(tx, registration.event, self._redactor)
                    known_sequences = tuple(
                        sequence
                        for sequence in current_request.event_sequences
                        if wanted.after_sequence < sequence <= anchor.event_sequence
                    )
                    if len(known_sequences) > 64:
                        raise CollaborationUnavailable("Observation frontier is too large to read.")
                    events_list = []
                    for sequence in known_sequences:
                        raw_event = await tx.get("request_events", (sequence,))
                        if raw_event is None:
                            raise CollaborationUnavailable(
                                "Observation frontier has a durable gap."
                            )
                        event = prepare_contract(RequestEvent, raw_event, redactor=self._redactor)
                        if event.type != "request_observation_registered":
                            events_list.append(event)
                    events = tuple(events_list)
                    if await tx.now_ms() >= permission_deadline:
                        raise CollaborationAccessDenied(
                            "Observation authority expired during read."
                        )
                    page = RequestObservationPage(
                        registration=registration,
                        events=events,
                        coverage_sequence=anchor.event_sequence,
                        complete=True,
                    )
                    if mode == "read_observation_source":
                        return RequestObservationRead(page=page, snapshot=current_request)
                    return page
            if mode == "control":
                assert isinstance(raw_request, RequestControl)
                if found is None:
                    raise CollaborationUnavailable("Request acceptance is unavailable.")
                control = prepare_contract(
                    RequestControlCommand,
                    {
                        "operation": raw_request.operation,
                        "kind": raw_request.kind,
                        "source": initialized.owner,
                        "destination": initialized.owner,
                        "initiator": _initiator(context),
                        "intent": raw_request,
                    },
                    redactor=self._redactor,
                )
                async with store._transaction(
                    initialized.binding.application_scope, write=False
                ) as tx:
                    await self._require_retained_read_grant(tx, control.operation, read_grant)
                    raw = await tx.get("operations", _key(control))
                    if raw is not None:
                        if _stored_mode(raw) != "request_control":
                            raise CollaborationConflict("Control key has another operation.")
                        replay = prepare_contract(
                            RequestControlReceipt, raw, redactor=self._redactor
                        )
                        require_exact_contract(control, replay.expected, redactor=self._redactor)
                        await require_request_event(tx, replay.event, self._redactor)
                        if await tx.now_ms() >= permission_deadline:
                            raise CollaborationAccessDenied("Read authority expired during replay.")
                if raw is not None:
                    return await self._reconcile_producer_control(replay)
                self._participants._capability(
                    store, initialized, mutation=True, family=REQUEST_FAMILY
                )
                await validate(("readback", "administer"))
                _, grant = self._participants._authorize(
                    CollaborationAccessContext(principal=context.principal), "request_control"
                )
                chosen = found.receipt.expected.intent.selection
                self._participants._require_refs(
                    grant, (chosen.sender.reference, chosen.recipient.reference)
                )
                if found.state != "open":
                    # A closed request needs no receiving owner to refuse this.
                    raise CollaborationConflict("Request already closed or revision changed.")
                if found.admission != "undecided" or found.delivery != "pending":
                    from cayu.collaboration._planning_control import local_planning_quiescence

                    # Local planning can retain native quiescence evidence.
                    # Prove it and settle under the same owner transaction; a
                    # prior read or a missing foreign receipt is not authority.
                    async with store._transaction(
                        initialized.binding.application_scope, write=True
                    ) as tx:
                        await self._require_retained_read_grant(tx, control.operation, read_grant)
                        if await local_planning_quiescence(
                            store, tx, initialized, found, redactor=self._redactor
                        ):
                            return await control_in_transaction(
                                store,
                                tx,
                                initialized,
                                control,
                                authority_expires_at_ms=permission_deadline,
                                redactor=self._redactor,
                            )
                    receiver = registration.receiving_owner
                    if receiver is None or self._receiving_ref is None:
                        raise CollaborationUnavailable(
                            "No qualified receiving owner is registered."
                        )
                    require_exact_contract(
                        self._receiving_ref,
                        prepare_contract(ObjectRef, receiver.ref, redactor=self._redactor),
                        redactor=self._redactor,
                    )
                    # Keep both guards in the same retained task. Control is
                    # authorized by the administrator's mandate, not by posing
                    # as the producer; the receiver authenticates settlement.
                    async with receiver.acquire(control, context=context) as raw:
                        authority = prepare_contract(
                            RequestReceivingAuthorization, raw, redactor=self._redactor
                        )
                        require_exact_contract(control, authority.command, redactor=self._redactor)
                        require_exact_contract(
                            self._receiving_ref, authority.receiver, redactor=self._redactor
                        )
                        settlement = authority.settlement
                        if settlement is None and found.producer_operation is None:
                            settlement = await receiver.settlement(
                                control, found.permit, context=context
                            )
                        async with store._transaction(
                            initialized.binding.application_scope, write=True
                        ) as tx:
                            await self._require_retained_read_grant(
                                tx, control.operation, read_grant
                            )
                            controlled = await control_in_transaction(
                                store,
                                tx,
                                initialized,
                                control,
                                authority_expires_at_ms=min(
                                    permission_deadline, authority.expires_at_ms
                                ),
                                settlement=settlement,
                                redactor=self._redactor,
                            )
                        return await self._reconcile_producer_control(controlled)
                expiry = min(
                    resolution.principal.expires_at_ms,
                    *(item.expires_at_ms for item in resolution.chain.entries),
                )
                async with store._transaction(
                    initialized.binding.application_scope, write=True
                ) as tx:
                    await self._require_retained_read_grant(tx, control.operation, read_grant)
                    controlled = await control_in_transaction(
                        store,
                        tx,
                        initialized,
                        control,
                        authority_expires_at_ms=expiry,
                        redactor=self._redactor,
                    )
                return await self._reconcile_producer_control(controlled)
            self._participants._capability(store, initialized, mutation=True, family=REQUEST_FAMILY)
            if context.participant != request.sender:
                raise CollaborationAccessDenied(
                    "New requests require the exact initiating participant."
                )
            await validate(("readback", "consult"))
            leaf = resolution.chain.entries[-1]
            if (
                leaf.restrictions.independence_policy != request.independence_policy
                or leaf.restrictions.disclosure_policy != request.disclosure_policy
                or request.ttl_ms > registration.max_ttl_ms
            ):
                raise CollaborationAccessDenied(
                    "Request restrictions conflict with initiating authority."
                )
            _, grant = self._participants._authorize(
                CollaborationAccessContext(principal=context.principal), "request_accept"
            )
            self._participants._require_refs(grant, (request.sender,))
            async with store._transaction(initialized.binding.application_scope, write=False) as tx:
                sender = await store._participant(
                    tx, request.sender, initialized.owner, self._redactor
                )
                if isinstance(request.target, RequestAlias):
                    raw_alias = await tx.get("aliases", (request.target.alias,))
                    if raw_alias is None:
                        # Missing and inaccessible aliases must not disclose
                        # different lookup outcomes to an initiating caller.
                        raise CollaborationAccessDenied(
                            "Participant operation is outside the authorized selection."
                        )
                    alias = prepare_contract(
                        ParticipantAlias,
                        raw_alias,
                        redactor=self._redactor,
                    )
                    target = alias.target
                else:
                    target = request.target
                self._participants._require_refs(grant, (target,))
                self._participants._require_refs(read_grant, (target,))
                recipient = await store._participant(tx, target, initialized.owner, self._redactor)
            self._participants._require_refs(grant, (sender.reference, recipient.reference))
            self._participants._require_refs(read_grant, (sender.reference, recipient.reference))
            if recipient.configuration not in self._participants._configurations:
                raise CollaborationUnavailable(
                    "Pinned participant configuration is not registered."
                )
            expiry = min(
                resolution.principal.expires_at_ms,
                *(item.expires_at_ms for item in resolution.chain.entries),
            )
            async with store._transaction(initialized.binding.application_scope, write=True) as tx:
                await self._require_retained_read_grant(tx, request.operation, read_grant)
                return await accept_in_transaction(
                    store,
                    tx,
                    initialized,
                    request,
                    _initiator(context),
                    sender=sender,
                    recipient=recipient,
                    authority=resolution,
                    authority_expires_at_ms=expiry,
                    redactor=self._redactor,
                )
