"""Bounded application owner for exact, source-owned session exports."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Literal, TypeVar, cast
from uuid import uuid4

from cayu._validation import DurableValueError
from cayu.collaboration._capabilities import (
    CapabilityDescriptor,
    CollaborationCapabilityUnavailable,
    FamilyVersion,
    require_capability,
)
from cayu.collaboration._contracts import (
    MAX_EXCHANGED_TEXT_BYTES,
    CollaborationConflict,
    CollaborationContractError,
    ContractValue,
    ExactConflict,
    ExactMatch,
    ExactNotFound,
    ExactUnavailable,
    ExpectedOperation,
    InitiatorBinding,
    ObjectRef,
    OperationRef,
    OwnerRef,
    admit_input,
    snapshot_input,
)
from cayu.collaboration._diagnostics import is_store_contention, safe_failure
from cayu.collaboration._host_ownership import _seconds
from cayu.collaboration._ownership import _MutationOwners
from cayu.collaboration._preparation import prepare_contract
from cayu.collaboration._session_export_authority import acquire_export_authority
from cayu.collaboration._session_export_bounds import (
    MAX_INITIATOR_BYTES,
    initiator_bytes,
    probe_initiator,
)
from cayu.collaboration._session_export_output import (
    OutputTooLarge,
    output_bytes,
    output_commitment,
    prepare_output,
)
from cayu.collaboration._session_export_participant import ExportParticipantAdapter
from cayu.collaboration._session_export_publication import publish_export_mutation
from cayu.collaboration._session_export_runtime import capture_runtime_export
from cayu.collaboration._session_export_store import (
    EXPORT_RESERVATION_BYTES,
    INLINE_OUTPUT_BYTES,
    NAMESPACE_KEY,
    ROOT_KEY,
    ExportFutureExclusion,
    ExportPreparation,
    ExportRecord,
    ExportRoot,
    SettlementRecord,
    digest,
    encoded,
    load_output,
    operation_key,
    read_scope,
    selected_source_size,
    source_digest,
)
from cayu.collaboration.access import CollaborationAccessDenied
from cayu.collaboration.clarifications import ClarificationSource
from cayu.collaboration.exports import (
    ExportLimits,
    SessionExportAcceptance,
    SessionExportAccessContext,
    SessionExportAuthorization,
    SessionExportCapacityExceeded,
    SessionExportConflict,
    SessionExportContended,
    SessionExportDenied,
    SessionExportIntent,
    SessionExportNamespace,
    SessionExportReceipt,
    SessionExportReconciliation,
    SessionExportRegistration,
    SessionExportRequest,
    SessionExportRuntimeOrigin,
    SessionExportSettlementReceipt,
    SessionExportSettlementRequest,
    SessionExportStoreBusy,
    SessionExportUnavailable,
)
from cayu.collaboration.mandates import MandateDenied, MandateResolver, ResourceSelectorOwner
from cayu.collaboration.participants import CollaborationCapacityExceeded, ParticipantRef
from cayu.collaboration.peer_content import (
    PeerAppendKey,
    PeerContentExposureItem,
    PeerContentExposureReceiver,
    PeerContentOccurrence,
    PeerModelAttemptOrigin,
    RegisteredPeerContentExposureReceiver,
)
from cayu.collaboration.releases import (
    ContentReleaseExpectation,
    ContentReleaseReader,
    ContentReleaseReceipt,
    ReleasedContent,
)
from cayu.events import Event, EventType, event_with_runtime_payload_authority
from cayu.messages import TextPart
from cayu.sessions._external_content import ExternalContentRef
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.vaults.redaction import SecretRedactor

T = TypeVar("T")
V = TypeVar("V", bound=ContractValue)
_EXPORT_FAMILY = FamilyVersion(family="session.export", version=1)
# Subclasses first: the first match names the detached copy.
_EXPORT_ERRORS = (
    SessionExportContended,
    SessionExportStoreBusy,
    SessionExportConflict,
    SessionExportDenied,
    SessionExportCapacityExceeded,
    SessionExportUnavailable,
)


def _safe_export_error(error: BaseException, redactor: SecretRedactor) -> BaseException:
    """Detach typed dependency failures and their bounded diagnostic graph."""
    seen: set[int] = set()

    def copy(value: BaseException, depth: int) -> BaseException | None:
        if id(value) in seen:
            return None
        if len(seen) >= 64 or depth >= 16:
            return RuntimeError("Additional export failure evidence withheld.")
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
                BaseExceptionGroup("Session export dependency failures.", children)
                if children
                else RuntimeError("Shared export failure evidence already represented.")
            )
        else:
            if isinstance(value, SessionExportCapacityExceeded):
                result = SessionExportCapacityExceeded(value.reason)
            else:
                kind = next((kind for kind in _EXPORT_ERRORS if isinstance(value, kind)), None)
                result = kind() if kind is not None else safe_failure(value, redactor=redactor)
        if value.__cause__ is not None:
            result.__cause__ = copy(value.__cause__, depth + 1)
        if value.__context__ is not None:
            result.__context__ = copy(value.__context__, depth + 1)
        result.__suppress_context__ = value.__suppress_context__
        return result

    result = copy(error, 0)
    assert result is not None
    return result


def _future_publication(records: dict[str, object]) -> bytes:
    """Encode a record's largest later form before validating it as a contract.

    Both the encoder and contract validation stop at the envelope limit. Validation
    doesn't say why it refused, so the size has to be measured first.
    """
    try:
        return encoded(snapshot_input(records))
    except DurableValueError as error:
        if error.code != "json_value_too_large":
            raise
        raise SessionExportCapacityExceeded("record_too_large") from None


class SessionExportCoordinator:
    def __init__(
        self,
        *,
        store: SessionStore,
        registration: SessionExportRegistration | None,
        redactor: SecretRedactor,
        participants=None,
    ) -> None:
        self.store = store
        self.registration = registration
        self.redactor = redactor
        self.owners = _MutationOwners()
        self.participants = (
            None if participants is None else ExportParticipantAdapter(self, participants)
        )
        self.owner: OwnerRef | None = None
        self.limits: ExportLimits | None = None
        self.policy_ref: ObjectRef | None = None
        self.projectors = {}
        self.readers = {}
        self.release_readers = {}
        self.mandate_ref = None
        self.resource_owners = {}
        if registration is not None:
            if type(registration) is not SessionExportRegistration:
                raise SessionExportDenied()
            _seconds(registration.observation_timeout_s)
            self.owners.observation_timeout = registration.observation_timeout_s
            self.owner = self.prepare(OwnerRef, registration.owner)
            self.limits = self.prepare(ExportLimits, registration.limits)
            self.policy_ref = self.prepare(ObjectRef, registration.policy.ref)
            if registration.mandates is not None:
                if not isinstance(registration.mandates, MandateResolver):
                    raise SessionExportDenied()
                self.mandate_ref = self.prepare(ObjectRef, registration.mandates.ref)
            if len(registration.resource_owners) > 32:
                raise SessionExportCapacityExceeded("registration")
            for resource_owner in registration.resource_owners:
                if not isinstance(resource_owner, ResourceSelectorOwner):
                    raise SessionExportDenied()
                ref = self.prepare(OwnerRef, resource_owner.owner)
                if ref in self.resource_owners:
                    raise SessionExportConflict()
                self.resource_owners[ref] = resource_owner
            if (
                len(registration.projectors) > 64
                or len(registration.readers) > 64
                or len(registration.release_readers) > 64
            ):
                raise SessionExportCapacityExceeded("registration")
            for projector in registration.projectors:
                ref = self.prepare(ObjectRef, projector.ref)
                if ref in self.projectors:
                    raise SessionExportConflict()
                self.projectors[ref] = projector
            for reader in registration.readers:
                owner = self.prepare(OwnerRef, reader.owner)
                if owner in self.readers:
                    raise SessionExportConflict()
                self.readers[owner] = reader
            for reader in registration.release_readers:
                if not isinstance(reader, ContentReleaseReader):
                    raise SessionExportDenied()
                ref = self.prepare(ObjectRef, reader.ref)
                if ref in self.release_readers:
                    raise SessionExportConflict()
                self.release_readers[ref] = reader

    def prepare(self, schema: type[V], value: object) -> V:
        return prepare_contract(schema, value, redactor=self.redactor)

    def output(self, value: object) -> dict[str, Any]:
        try:
            plain = prepare_output(value, redactor=self.redactor)
        except OutputTooLarge:
            raise SessionExportCapacityExceeded("projection_too_large") from None
        if plain is None:
            raise SessionExportDenied()
        return plain

    def capabilities(self) -> CapabilityDescriptor:
        """Bridge native owner-method qualification to the shared family contract.

        This descriptor belongs to this trusted source adapter; no request or
        caller-provided descriptor can replace the native store attestation.
        """
        if self.owner is None:
            raise SessionExportUnavailable()
        families = (
            (_EXPORT_FAMILY,) if self.store._supports_session_export_protocol() is True else ()
        )
        return CapabilityDescriptor(owner=self.owner, mutations=families, readbacks=families)

    def ready(
        self, *, access: Literal["mutation", "readback"] = "mutation"
    ) -> SessionExportRegistration:
        if self.registration is None or self.owner is None:
            raise SessionExportUnavailable()
        unavailable = False
        try:
            require_capability(
                self.capabilities(),
                expected_owner=self.owner,
                required=_EXPORT_FAMILY,
                supported=(_EXPORT_FAMILY,),
                access=access,
                redactor=self.redactor,
            )
        except CollaborationCapabilityUnavailable:
            unavailable = True
        if unavailable:
            raise SessionExportUnavailable()
        return self.registration

    def acquire(
        self,
        context,
        *,
        session_id,
        session_instance_id,
        actions,
        audience=None,
        request=None,
        runtime_origin=None,
    ):
        registration = self.ready()
        if registration.mandates is not None and (
            self.prepare(ObjectRef, registration.mandates.ref) != self.mandate_ref
        ):
            raise SessionExportDenied()

        async def clock(authorization):
            authorization = self.auth(authorization, context)
            session = await self.session(session_id, session_instance_id)
            return await self.check_current_time(session, authorization)

        return acquire_export_authority(
            registration,
            context,
            session_id=session_id,
            session_instance_id=session_instance_id,
            actions=actions,
            audience=audience,
            request=request,
            redactor=self.redactor,
            clock=clock,
            resolver_ref=self.mandate_ref,
            resource_owners=self.resource_owners,
            runtime_origin=runtime_origin,
            participant_access=None if self.participants is None else self.participants.inspect,
        )

    def acquire_peer_exposure(
        self,
        context: SessionExportAccessContext | None,
        *,
        origin,
        append_key: PeerAppendKey,
        occurrence: PeerContentOccurrence,
        audience: OwnerRef,
        provider_name: str,
        model: str,
        model_attempt_id: str,
        capability_version: int,
    ):
        """Return the registered disclosure guard for one peer attempt.

        The receiver owns current source/export/audience authorization and
        revocation. This coordinator never treats an append receipt as a
        disclosure grant and never fabricates a runtime origin.
        """
        registration = self.ready(access="readback")
        receiver = registration.peer_exposure_receiver or RegisteredPeerContentExposureReceiver(
            registration.policy
        )
        if not isinstance(receiver, PeerContentExposureReceiver):
            raise SessionExportDenied()
        if type(origin) not in {SessionExportRuntimeOrigin, PeerModelAttemptOrigin}:
            raise SessionExportDenied()
        return receiver.acquire_peer_exposure(
            context,
            origin=origin,
            append_key=append_key,
            occurrence=occurrence,
            audience=audience,
            provider_name=provider_name,
            model=model,
            model_attempt_id=model_attempt_id,
            capability_version=capability_version,
        )

    def acquire_peer_exclusion(self, context, *, request, receipt, reason):
        registration = self.ready(access="mutation")
        return registration.policy.acquire_peer_exclusion(
            context, request=request, receipt=receipt, reason=reason
        )

    def acquire_peer_read(self, context, *, append_key, receipt):
        registration = self.ready(access="readback")
        return registration.policy.acquire_peer_read(
            context, append_key=append_key, receipt=receipt
        )

    def acquire_peer_append(
        self,
        context,
        *,
        request,
        append_key: PeerAppendKey,
        occurrence: PeerContentOccurrence,
    ):
        registration = self.ready(access="mutation")
        acquire = getattr(registration.policy, "acquire_peer_append", None)
        if not callable(acquire):
            raise SessionExportDenied()
        return acquire(context, request=request, append_key=append_key, occurrence=occurrence)

    def acquire_peer_exposures_runtime(self, items: tuple[PeerContentExposureItem, ...]):
        """One registered guard for a coherent runtime-owned model attempt."""
        if (
            type(items) is not tuple
            or not items
            or any(type(item) is not PeerContentExposureItem for item in items)
        ):
            raise SessionExportDenied()
        items = tuple(PeerContentExposureItem.model_validate(item) for item in items)
        first = items[0].origin
        fields = (
            "target_session_id",
            "target_session_instance_id",
            "run_epoch",
            "root_invocation_id",
            "requester_principal",
            "interaction_id",
            "model_step_id",
            "model_attempt_id",
            "provider_name",
            "model",
            "capability_version",
        )
        if any(
            any(getattr(item.origin, field) != getattr(first, field) for field in fields)
            for item in items
        ):
            raise SessionExportDenied()
        registration = self.ready(access="readback")
        receiver = registration.peer_exposure_receiver or RegisteredPeerContentExposureReceiver(
            registration.policy
        )
        if not isinstance(receiver, PeerContentExposureReceiver):
            raise SessionExportDenied()
        return receiver.acquire_peer_exposures(None, items=items)

    def acquire_peer_exposure_runtime(
        self,
        origin: PeerModelAttemptOrigin,
        *,
        append_key: PeerAppendKey,
        occurrence: PeerContentOccurrence,
        audience: OwnerRef | None,
        provider_name: str,
        model: str,
        model_attempt_id: str,
        capability_version: int,
    ):
        """Create only the runtime-owned context for the registered receiver.

        The origin is minted by the model-attempt owner; callers cannot supply
        this entrance because it is not part of the public application API.
        The registered receiver still performs current authorization and
        revocation checks.
        """
        if type(origin) is not PeerModelAttemptOrigin:
            raise SessionExportDenied()
        if (
            origin.append_key != append_key
            or (
                append_key.creation_target is None
                and (
                    origin.target_session_id != append_key.target_session_id
                    or origin.target_session_instance_id != append_key.target_session_instance_id
                )
            )
            or origin.provider_name != provider_name
            or origin.model != model
            or origin.model_attempt_id != model_attempt_id
            or origin.capability_version != capability_version
        ):
            raise SessionExportDenied()
        if audience is None:
            raise SessionExportDenied()
        return self.acquire_peer_exposure(
            None,
            origin=origin,
            append_key=append_key,
            occurrence=occurrence,
            audience=audience,
            provider_name=provider_name,
            model=model,
            model_attempt_id=model_attempt_id,
            capability_version=capability_version,
        )

    async def observed(
        self,
        operation: Callable[[], Awaitable[T]],
        *,
        key: tuple[object, ...],
        expected: bytes,
        wait_for_settlement: bool = False,
    ) -> T:
        failure: BaseException | None = None
        try:

            async def run() -> T:
                owner = asyncio.current_task()
                cancellation_baseline = 0 if owner is None else owner.cancelling()
                try:
                    return await operation()
                except asyncio.CancelledError as error:
                    if owner is not None and owner.cancelling() > cancellation_baseline:
                        raise
                    # A cancelled dependency is not caller cancellation. Snapshot
                    # its graph before Task's cancelled state hides the evidence.
                    unavailable = SessionExportUnavailable()
                    unavailable.__cause__ = _safe_export_error(error, self.redactor)
                # Do not attach the original, potentially secret-bearing context.
                raise unavailable

            return await self.owners.run(
                run,
                key=key,
                expectation=expected,
                redactor=self.redactor,
                failure_snapshot=lambda error: _safe_export_error(error, self.redactor),
                wait_for_settlement=wait_for_settlement,
            )
        except _EXPORT_ERRORS as error:
            failure = _safe_export_error(error, self.redactor)
        except (MandateDenied, CollaborationAccessDenied) as error:
            failure = SessionExportDenied()
            failure.__cause__ = _safe_export_error(error, self.redactor)
        except asyncio.CancelledError as error:
            failure = asyncio.CancelledError(
                "Session export observation cancelled; reconcile exact state."
            )
            if error.__cause__ is not None:
                failure.__cause__ = _safe_export_error(error.__cause__, self.redactor)
        except CollaborationConflict:
            failure = SessionExportConflict()
        except CollaborationCapacityExceeded:
            failure = SessionExportCapacityExceeded()
        except BaseExceptionGroup as error:

            def fatal(value):
                if isinstance(value, BaseExceptionGroup):
                    return any(fatal(child) for child in value.exceptions)
                return not isinstance(value, (Exception, asyncio.CancelledError))

            if fatal(error):
                raise
            failure = SessionExportUnavailable()
            failure.__cause__ = _safe_export_error(error, self.redactor)
        except Exception as error:
            failure = (
                SessionExportStoreBusy()
                if is_store_contention(error)
                else SessionExportUnavailable()
            )
            failure.__cause__ = _safe_export_error(error, self.redactor)
        assert failure is not None
        raise failure

    async def close(self, *, timeout_s: float | None = None) -> None:
        await self.owners.drain(timeout_s=timeout_s)

    async def session(self, session_id: str, instance: str | None = None) -> Session:
        session = await self.store.load(session_id)
        if session is None:
            raise SessionExportUnavailable()
        if instance is not None and session.instance_id != instance:
            raise SessionExportConflict()
        return session

    def auth(
        self,
        raw: object,
        context: SessionExportAccessContext,
    ) -> SessionExportAuthorization:
        result = self.prepare(SessionExportAuthorization, raw)
        initiator_bytes(result.initiating_identity())
        if (
            result.principal != context.principal
            or result.policy != self.policy_ref
            or self.policy_ref is None
            or result.issuer != self.policy_ref.owner
        ):
            raise SessionExportDenied()
        return result

    @staticmethod
    def check_time(
        authorization: SessionExportAuthorization,
        now: datetime,
        release: ContentReleaseReceipt | None = None,
    ) -> None:
        if (
            now.tzinfo is None
            or int(now.astimezone(UTC).timestamp() * 1000) >= authorization.expires_at_ms
        ):
            raise SessionExportDenied()
        if (
            release is not None
            and int(now.astimezone(UTC).timestamp() * 1000) >= release.expires_at_ms
        ):
            raise SessionExportDenied()
        if authorization.mandate is not None:
            deadlines = (
                authorization.mandate.principal.expires_at_ms,
                *(entry.expires_at_ms for entry in authorization.mandate.chain.entries),
            )
            if int(now.astimezone(UTC).timestamp() * 1000) >= min(deadlines):
                raise SessionExportDenied()

    async def check_current_time(
        self,
        session: Session,
        authorization: SessionExportAuthorization,
        release: ContentReleaseReceipt | None = None,
    ) -> datetime:
        observed_time: datetime | None = None

        def check(current, _checkpoint, now):
            nonlocal observed_time
            if current.instance_id != session.instance_id:
                raise SessionExportConflict()
            self.check_time(authorization, now, release)
            observed_time = now
            return None

        await self.store.transform_checkpoint_with_store_time(session.id, check)
        if observed_time is None:
            raise SessionExportUnavailable()
        return observed_time

    async def root(self, session: Session) -> ExportRoot | None:
        with read_scope(session.id):
            checkpoint = await self.store.load_checkpoint(session.id)
        if checkpoint is None or ROOT_KEY not in checkpoint:
            return None
        root = self.prepare(ExportRoot, checkpoint[ROOT_KEY])
        if (
            root.namespace.session_id != session.id
            or root.namespace.session_instance_id != session.instance_id
            or root.namespace.owner != self.owner
        ):
            raise SessionExportConflict()
        return root

    async def initialize(
        self,
        session_id: str,
        *,
        context: SessionExportAccessContext,
        wait_for_settlement: bool = False,
    ) -> SessionExportNamespace:
        self.ready()
        context = self.prepare(SessionExportAccessContext, context)
        # Prepare identity before creating an owned task; no repr/serialization of arbitrary values.
        session_id = self.prepare(
            OwnerRef,
            {"application_scope": "export", "owner_id": session_id, "incarnation": "input"},
        ).owner_id

        async def operation():
            session = await self.session(session_id)
            async with self.acquire(
                context,
                session_id=session.id,
                session_instance_id=session.instance_id,
                actions=("initialize",),
                audience=None,
            ) as raw:
                authorization = self.auth(raw, context)
                await self.check_current_time(session, authorization)
                existing = await self.root(session)
                await self.check_current_time(session, authorization)
                if existing is not None:
                    if existing.namespace.limits != self.limits:
                        raise SessionExportConflict()
                    return existing.namespace
                namespace = self.prepare(
                    SessionExportNamespace,
                    {
                        "owner": self.owner,
                        "session_id": session.id,
                        "session_instance_id": session.instance_id,
                        "namespace_incarnation": uuid4().hex,
                        "generation": 1,
                        "limits": self.limits,
                    },
                )
                desired = ExportRoot(
                    namespace=namespace, export_count=0, pending_count=0, retained_bytes=0
                )
                try:
                    await self.publish(
                        session,
                        None,
                        desired,
                        NAMESPACE_KEY,
                        namespace.model_dump(mode="json"),
                        authorization,
                        [],
                    )
                except Exception:
                    reconciled = await self.root(session)
                    await self.check_current_time(session, authorization)
                    if reconciled is None:
                        raise
                    if reconciled.namespace.limits != self.limits:
                        raise SessionExportConflict() from None
                    return reconciled.namespace
                return namespace

        expected = encoded(
            {
                "context": snapshot_input(context),
                "owner": snapshot_input(self.owner),
                "limits": snapshot_input(self.limits),
            }
        )
        return await self.observed(
            operation,
            # Callers with different access may initialize one session at once: each
            # is authorized on its own and the store elects a single namespace.
            key=("initialize", session_id, expected),
            wait_for_settlement=wait_for_settlement,
            expected=expected,
        )

    def validate_namespace(self, root: ExportRoot, request: SessionExportRequest) -> None:
        namespace, operation = root.namespace, request.ref.operation
        if (
            operation.application_scope != namespace.owner.application_scope
            or operation.namespace_incarnation != namespace.namespace_incarnation
            or operation.generation != namespace.generation
        ):
            raise SessionExportConflict()

    def parse_record(self, schema: type[V], raw: object) -> V:
        # A valid sibling operation at this key is a permanent kind conflict.
        # Malformed evidence remains unavailable, never guessed into a kind.
        try:
            return self.prepare(schema, raw)
        except CollaborationContractError:
            if (
                type(raw) is dict
                and cast("dict[str, object]", raw).get("mode") == "producer_export_exclusion"
            ):
                self.prepare(ExportFutureExclusion, raw)
                raise SessionExportConflict() from None
            if type(raw) is dict and "admission" in raw and "receipt" not in raw:
                self.prepare(ExportPreparation, raw)
                raise SessionExportConflict() from None
            sibling = SettlementRecord if schema is ExportRecord else ExportRecord
            self.prepare(sibling, raw)
        raise SessionExportConflict()

    async def record(
        self,
        session: Session,
        request: SessionExportRequest,
        context: SessionExportAccessContext,
        authorization: SessionExportAuthorization,
        *,
        replay: bool = True,
        allow_prepared: bool = False,
    ) -> ExportRecord | None:
        try:
            result = await self._record(session, request)
            if replay and result is not None:
                previous = (
                    result.admission.authorization
                    if isinstance(result, ExportPreparation)
                    else result.receipt.expected.intent.authorization
                )
                self.require_replay_identity(previous, authorization)
            if isinstance(result, ExportPreparation):
                if replay and result.validation_failure is not None:
                    from cayu.collaboration._export_validation_failure import validation_error

                    # Access can expire during the read; the reason is evidence too.
                    await self.check_current_time(session, authorization)
                    raise validation_error(result.validation_failure.reason)
                if not allow_prepared or result.state != "prepared":
                    raise SessionExportUnavailable()
                result = None
        except SessionExportConflict:
            await self.check_current_time(session, authorization)
            raise
        await self.check_current_time(session, authorization)
        return result

    def require_replay_identity(self, previous, current):
        if (
            previous.runtime != current.runtime
            or self.initiator(previous) != self.initiator(current)
            or (
                current.mandate is not None
                and (
                    previous.mandate is None
                    or previous.mandate.chain != current.mandate.chain
                    or previous.mandate.principal.resolver != current.mandate.principal.resolver
                )
            )
        ):
            raise SessionExportConflict()

    @staticmethod
    def initiator(authorization: SessionExportAuthorization) -> InitiatorBinding:
        return authorization.initiating_identity()

    @staticmethod
    def mandate_commitment(authorization: SessionExportAuthorization) -> str | None:
        mandate = authorization.mandate
        if mandate is None:
            return None
        return digest(
            {
                "chain": snapshot_input(mandate.chain),
                "resolver": snapshot_input(mandate.principal.resolver),
            }
        )

    async def _record(
        self,
        session: Session,
        request: SessionExportRequest,
    ) -> ExportRecord | ExportPreparation | None:
        root = await self.root(session)
        if root is None:
            raise SessionExportUnavailable()
        self.validate_namespace(root, request)
        with read_scope(session.id):
            raw = await self.store.load_session_operation(
                session.id, operation_key(request.ref.operation)
            )
        if raw is None:
            return None
        if type(raw) is dict and raw.get("mode") == "producer_export_exclusion":
            exclusion = self.prepare(ExportFutureExclusion, raw)
            if exclusion.request != request:
                raise SessionExportConflict()
            raise SessionExportUnavailable()
        if type(raw) is dict and "admission" in raw and "receipt" not in raw:
            preparation = self.prepare(ExportPreparation, raw)
            if (
                preparation.admission.request != request
                or preparation.reserved_bytes != EXPORT_RESERVATION_BYTES
                or preparation.admission.permit.intent.request.target.owner != self.owner
            ):
                raise SessionExportConflict()
            return preparation
        record = self.parse_record(ExportRecord, raw)
        expected = record.receipt.expected
        if (
            expected.intent.request != request
            or expected.source != self.owner
            or expected.destination != request.audience
            or expected.kind != "session_export"
            or expected.mode != request.mode
            or expected.schema_version != 1
            or expected.receipt_stage != "published"
            or expected.intent.limits != root.namespace.limits
            or record.reserved_bytes != record.expected_reservation
        ):
            raise SessionExportConflict()
        return record

    async def export(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
        invocation=None,
        wait_for_settlement: bool = False,
        owed_exports: Callable[[], Awaitable[tuple[OperationRef, ...]]] | None = None,
        require_admissible: Callable[[], Awaitable[None]] | None = None,
    ) -> SessionExportReceipt:
        """Publish one export for its owner.

        ``owed_exports`` reads which others' reservations stay free. An export it leaves
        out must never be admitted later, so its own ``require_admissible`` must refuse.
        """
        self.ready()
        request = self.prepare(SessionExportRequest, request)
        context = self.prepare(SessionExportAccessContext, context)
        runtime = None if invocation is None else capture_runtime_export(invocation, self.redactor)

        async def operation():
            if runtime is not None:
                await runtime.validate(self.store)
            session = await self.session(request.ref.session_id, request.ref.session_instance_id)
            # Historical replay needs current readback, not new-effect permission or old projector.
            async with self.acquire(
                context,
                session_id=session.id,
                session_instance_id=session.instance_id,
                actions=("readback",),
                audience=request.audience,
                request=request,
                runtime_origin=None if runtime is None else runtime.origin,
            ) as raw:
                authorization = self.auth(raw, context)
                await self.check_current_time(session, authorization)
                existing = await self.record(
                    session, request, context, authorization, allow_prepared=True
                )
                if existing is not None:
                    return await self.finish_admission(session, existing, authorization)
            implementations = (
                self.projectors if request.mode == "deterministic" else self.release_readers
            )
            if request.policy != self.policy_ref or request.projector not in implementations:
                raise SessionExportUnavailable()
            async with (
                self.acquire(
                    context,
                    session_id=session.id,
                    session_instance_id=session.instance_id,
                    actions=("readback", "source", "export"),
                    audience=request.audience,
                    request=request,
                    runtime_origin=None if runtime is None else runtime.origin,
                ) as raw,
                AsyncExitStack() as release_guard,
            ):
                authorization = self.auth(raw, context)
                await self.check_current_time(session, authorization)
                # A peer may have published while this caller waited for the guard.
                # Historical replay must not depend on source or projector availability.
                existing = await self.record(
                    session, request, context, authorization, allow_prepared=True
                )
                if existing is not None:
                    return await self.finish_admission(session, existing, authorization)
                source = []
                selected_source = []
                for index in request.source_indices:
                    page = await self.store.load_transcript_window(
                        session.id, start_index=index, limit=1
                    )
                    if not page.records or page.records[0].index != index:
                        raise SessionExportUnavailable()
                    record = page.records[0]
                    source.append(record.model_copy(deep=True))
                    if request.source_selection == "assistant_visible_text_v1":
                        if record.message.role != "assistant" or any(
                            part.type
                            not in {"text", "provider_state", "thinking", "structured_output"}
                            for part in record.message.content
                        ):
                            raise SessionExportDenied()
                        visible = tuple(
                            part for part in record.message.content if part.type == "text"
                        )
                        if not any(
                            part.text.strip() for part in visible if isinstance(part, TextPart)
                        ):
                            raise SessionExportDenied()
                        selected_source.append(
                            record.model_copy(
                                update={
                                    "message": record.message.model_copy(
                                        update={"content": visible}
                                    )
                                },
                                deep=True,
                            )
                        )
                    else:
                        if any(
                            part.type not in {"text", "tool_result", "structured_output"}
                            for part in record.message.content
                        ):
                            raise SessionExportDenied()
                        selected_source.append(record.model_copy(deep=True))
                source_tuple = tuple(source)
                selected_tuple = tuple(selected_source)
                # Public evidence commits only approved source text and attribution.
                # publish() independently validates the complete original rows.
                source_commitment = source_digest(selected_tuple)
                preparation = None
                historical_authorization = authorization
                if self.initiator(authorization).participant is not None:
                    if self.participants is None:
                        raise SessionExportUnavailable()
                    admitted = await self.participants.admit(
                        session,
                        request,
                        authorization,
                        source_tuple,
                        reserved_bytes=EXPORT_RESERVATION_BYTES,
                        selected_source=selected_tuple
                        if request.source_selection == "assistant_visible_text_v1"
                        else None,
                        require_admissible=require_admissible,
                    )
                    if isinstance(admitted, ExportRecord):
                        return await self.finish_admission(session, admitted, authorization)
                    preparation = admitted
                    historical_authorization = preparation.admission.authorization
                    await self.check_current_time(session, historical_authorization)

                from cayu.collaboration._export_validation_failure import (
                    _ProjectionRejected,
                    _ProjectionTooLarge,
                    _SourceTooLarge,
                    retain_validation_failure,
                    validation_error,
                )

                # Only what the projector receives counts. Private parts of a selected
                # row are committed, but are neither projected nor stored again.
                if selected_source_size(selected_tuple) > MAX_EXCHANGED_TEXT_BYTES:
                    await retain_validation_failure(
                        self, session, preparation, "source_too_large", authorization, source_tuple
                    )
                    raise _SourceTooLarge()

                def project():
                    projector = self.projectors[request.projector]
                    # Detach callback values from the retained source commitment and output.
                    selected = tuple(record.model_copy(deep=True) for record in selected_tuple)
                    raw_output = projector.project(selected)
                    try:
                        output = self.output(raw_output)
                    except SessionExportCapacityExceeded:
                        raise _ProjectionTooLarge() from None
                    checked = self.output(output)
                    if (
                        projector.validate(
                            tuple(r.model_copy(deep=True) for r in selected_tuple),
                            checked,
                            request.audience,
                        )
                        is not True
                    ):
                        raise _ProjectionRejected("validator_rejected")
                    if output_bytes(checked) != output_bytes(output):
                        raise SessionExportConflict()
                    return output

                release_receipt = None
                try:
                    if request.mode == "reviewed_prose":
                        output, release_receipt = await self.released_output(
                            request, source_commitment, release_guard
                        )
                        await self.check_current_time(session, authorization, release_receipt)
                    else:
                        output = await asyncio.to_thread(project)
                except (_ProjectionRejected, _ProjectionTooLarge) as error:
                    await retain_validation_failure(
                        self, session, preparation, error.reason, authorization, source_tuple
                    )
                    raise
                canonical = output_bytes(output)
                assert self.owner is not None and self.limits is not None
                expected = self.prepare(
                    ExpectedOperation[SessionExportIntent],
                    {
                        "operation": request.ref.operation,
                        "kind": "session_export",
                        "schema_version": 1,
                        "mode": request.mode,
                        "source": self.owner,
                        "destination": request.audience,
                        "initiator": self.initiator(authorization),
                        "receipt_stage": "published",
                        "intent": SessionExportIntent(
                            request=request,
                            limits=self.limits,
                            source_commitment=source_commitment,
                            output_commitment=output_commitment(canonical),
                            authorization=historical_authorization,
                            release_receipt=release_receipt,
                        ),
                    },
                )
                event = self.event(session.id, EventType.SESSION_EXPORT_PUBLISHED, expected)
                receipt = self.prepare(
                    SessionExportReceipt, {"expected": expected, "event_id": event.id}
                )
                record = self.output_record(receipt, canonical, preparation)
                # What a reviewed record takes depends on the current approval, which can
                # change, so only the size of its pinned text is retained as final.
                closing = None if request.mode == "reviewed_prose" else preparation
                if record is None:
                    await retain_validation_failure(
                        self, session, closing, "record_too_large", authorization, source_tuple
                    )
                    raise validation_error("record_too_large")
                contents = (
                    {}
                    if isinstance(record.payload_json, str)
                    else {operation_key(request.ref.operation): canonical.decode()}
                )
                # A preparation already holds the slot and the records' own charge.
                charge = record.reserved_bytes - (
                    0 if preparation is None else preparation.reserved_bytes
                )
                conflict = SessionExportConflict()
                for _ in range(4):
                    root = await self.root(session)
                    if root is None:
                        raise SessionExportUnavailable()
                    self.validate_namespace(root, request)
                    existing = await self.record(
                        session, request, context, authorization, allow_prepared=True
                    )
                    if existing is not None:
                        return await self.finish_admission(session, existing, authorization)
                    if root.namespace.limits != self.limits:
                        raise SessionExportConflict()
                    # Counted after the root is read: an export admitted since then changes
                    # the root, so this publication conflicts and is counted again.
                    owed = await self.unreserved_exports(session, owed_exports) if contents else 0
                    if (preparation is None and root.export_count >= self.limits.max_exports) or (
                        charge
                        and root.retained_bytes + charge + owed * EXPORT_RESERVATION_BYTES
                        > self.limits.max_retained_bytes
                    ):
                        # What others are owed can fall, and this refusal is final. So don't
                        # retain it for one that was excluded or admitted since the count.
                        if owed and await self.unreserved_exports(session, owed_exports) < owed:
                            continue
                        # The retained total never falls, so waiting can't clear this.
                        await retain_validation_failure(
                            self,
                            session,
                            closing,
                            "retained_capacity",
                            authorization,
                            source_tuple,
                        )
                        raise validation_error("retained_capacity")
                    if preparation is None and root.pending_count >= self.limits.max_pending:
                        raise SessionExportCapacityExceeded("pending_capacity")
                    desired = (
                        root.model_copy(update={"retained_bytes": root.retained_bytes + charge})
                        if preparation is not None
                        else root.model_copy(
                            update={
                                "export_count": root.export_count + 1,
                                "pending_count": root.pending_count + 1,
                                "retained_bytes": root.retained_bytes + charge,
                            }
                        )
                    )
                    try:
                        await self.publish(
                            session,
                            root,
                            desired,
                            operation_key(request.ref.operation),
                            record.model_dump(mode="json"),
                            authorization,
                            [event],
                            source_tuple,
                            release_receipt=release_receipt,
                            expected_old=None
                            if preparation is None
                            else preparation.model_dump(mode="json"),
                            contents=contents,
                        )
                        return await self.finish_admission(session, record, authorization)
                    except Exception as error:
                        existing = await self.record(
                            session, request, context, authorization, allow_prepared=True
                        )
                        if existing is not None:
                            return await self.finish_admission(session, existing, authorization)
                        if not isinstance(error, SessionExportConflict):
                            raise
                        conflict = error
                raise conflict

        return await self.observed(
            operation,
            key=(request.ref.session_id, operation_key(request.ref.operation)),
            wait_for_settlement=wait_for_settlement,
            expected=encoded(
                {
                    "request": snapshot_input(request),
                    "context": snapshot_input(context),
                    "runtime": None if runtime is None else snapshot_input(runtime.origin),
                }
            ),
        )

    async def finish_admission(self, session, record, authorization):
        if record.admission is not None:
            if self.participants is None:
                raise SessionExportUnavailable()
            record = await self.participants.complete(session, record, authorization)
        return record.receipt

    async def released_output(
        self,
        request: SessionExportRequest,
        source_commitment: str,
        stack: AsyncExitStack,
    ) -> tuple[dict[str, Any], ContentReleaseReceipt]:
        release = request.release
        reader = self.release_readers.get(request.projector)
        if release is None or reader is None or self.owner is None:
            raise SessionExportUnavailable()
        if release.source_commitment != source_commitment:
            raise SessionExportConflict()
        expected = self.prepare(
            ContentReleaseExpectation,
            {
                "request": release,
                "source_owner": self.owner,
                "session_id": request.ref.session_id,
                "session_instance_id": request.ref.session_instance_id,
                "source_indices": request.source_indices,
                "audience": request.audience,
                "validator": request.projector,
                "policy": request.policy,
            },
        )
        # Only this registered owner can authenticate the approval. The caller's
        # request and an identically shaped public receipt grant no permission.
        raw = await stack.enter_async_context(reader.acquire(expected))
        try:
            content = admit_input(raw, max_bytes=ReleasedContent.max_input_bytes).plain
        except (ValueError, TypeError, AttributeError):
            content = None
        if (
            type(content) is not dict
            or content.keys() != {"receipt", "text"}
            or type(content["text"]) is not str
        ):
            raise CollaborationContractError("Invalid or unsafe collaboration contract.")
        # The text can exceed a contract envelope, so only its receipt is prepared as
        # one. output() checks the text itself, as it checks a projector's.
        receipt = self.prepare(ContentReleaseReceipt, content["receipt"])
        text = content["text"]
        try:
            output = self.output({"text": text})
        except SessionExportCapacityExceeded:
            output = None
        if (
            receipt.expected != expected
            or sha256(text.encode("utf-8")).hexdigest() != release.text_commitment
        ):
            raise SessionExportDenied()
        if output is None:
            # Only text that is exactly the approved text refuses this request for good.
            from cayu.collaboration._export_validation_failure import _ProjectionTooLarge

            raise _ProjectionTooLarge()
        return output, receipt

    async def unreserved_exports(
        self,
        session: Session,
        owed_exports: Callable[[], Awaitable[tuple[OperationRef, ...]]] | None,
    ) -> int:
        """How many of the exports still owed have no record yet, and so no reservation."""
        if owed_exports is None:
            return 0
        operations = await owed_exports()
        with read_scope(session.id):
            records = [
                await self.store.load_session_operation(session.id, operation_key(operation))
                for operation in operations
            ]
        return records.count(None)

    def output_record(
        self, receipt: SessionExportReceipt, canonical: bytes, preparation: ExportPreparation | None
    ) -> ExportRecord | None:
        """Build the record inline if it fits, as released versions read it, else by name.

        None means that neither form leaves room for the mandatory settlement.
        """
        payloads: list[str | ExternalContentRef] = []
        if len(canonical) <= INLINE_OUTPUT_BYTES:
            payloads.append(canonical.decode())
        if self.store.external_content_version == 1:
            payloads.append(ExternalContentRef.of(canonical.decode()))
        for payload in payloads:
            value = {
                "receipt": receipt,
                "payload_json": payload,
                "reserved_bytes": EXPORT_RESERVATION_BYTES
                + (0 if isinstance(payload, str) else payload.byte_length),
                "admission": None if preparation is None else preparation.admission,
            }
            try:
                _future_publication(
                    {operation_key(receipt.expected.intent.request.ref.operation): value}
                )
                record = self.prepare(ExportRecord, value)
                self.preflight_settlement(record)
            except SessionExportCapacityExceeded:
                continue
            return record
        return None

    def event(
        self, session_id: str, kind: EventType, expected: ExpectedOperation[SessionExportIntent]
    ) -> Event:
        return event_with_runtime_payload_authority(
            Event(
                type=kind,
                session_id=session_id,
                payload={
                    "export_commitment": digest(snapshot_input(expected)),
                    "output_commitment": expected.intent.output_commitment,
                },
            ),
            "export_commitment",
            "output_commitment",
        )

    def preflight_settlement(self, record: ExportRecord) -> None:
        # Every admitted export reserves its largest mandatory future representation.
        request = record.receipt.expected.intent.request
        operation = request.ref.operation.model_copy(update={"caller_key": "\x01" * 512})
        acceptance = SessionExportAcceptance(
            export_receipt=record.receipt, receiving_owner=request.audience, receipt_id="\x01" * 512
        )
        settlement = SessionExportSettlementReceipt(
            request=SessionExportSettlementRequest(
                request=request, operation=operation, mode="release"
            ),
            initiator=probe_initiator(),
            mandate_commitment="f" * 64,
            acceptance=acceptance,
            event_id="f" * 36,
        )
        future = {**snapshot_input(record), "state": "released", "settlement": settlement}
        publication = _future_publication(
            {
                operation_key(request.ref.operation): future,
                operation_key(operation): SettlementRecord(settlement=settlement),
            }
        )
        # Synthetic bound probes are not business identity and do not use workload secrets.
        prepare_contract(ExportRecord, future, redactor=SecretRedactor())
        allowance = MAX_INITIATOR_BYTES - len(initiator_bytes(settlement.initiator))
        # A publication carries the same settlement in its source snapshot and
        # exact settlement record. Both copies need their full byte allowance.
        if len(publication) + 2 * allowance > 64 * 1024:
            raise SessionExportCapacityExceeded("record_too_large")

    def preflight_preparation(self, preparation: ExportPreparation) -> None:
        from cayu.collaboration._session_export_store import ExportValidationFailure

        future = {
            **snapshot_input(preparation),
            "state": "excluded",
            "excluded_by": probe_initiator(),
            "exclusion_mandate_commitment": "f" * 64,
            "validation_failure": ExportValidationFailure(
                request=preparation.admission.request,
                source_commitment=preparation.admission.source_commitment,
                reason="projection_too_large",
            ),
        }
        publication = _future_publication(
            {operation_key(preparation.admission.request.ref.operation): future}
        )
        prepare_contract(ExportPreparation, future, redactor=SecretRedactor())
        allowance = MAX_INITIATOR_BYTES - len(initiator_bytes(probe_initiator()))
        if len(publication) + allowance > 64 * 1024:
            raise SessionExportCapacityExceeded("record_too_large")

    async def publish(
        self,
        session,
        before,
        after,
        key,
        record,
        authorization,
        events,
        source=(),
        additional_records=None,
        release_receipt=None,
        expected_old=None,
        contents=None,
    ):
        await publish_export_mutation(
            self.store,
            session,
            before,
            after,
            key,
            record,
            events,
            commit_guard=lambda now: self.check_time(authorization, now, release_receipt),
            source=source,
            additional_records=additional_records,
            expected_old=expected_old,
            contents=contents,
        )

    async def lookup(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
        expose: bool = False,
        finish: bool = False,
        wait_for_settlement: bool = False,
    ):
        """Read a publication back; never dispatch one.

        ``finish`` also settles its participant admission, as a replayed export does. That
        can still be open when the publication committed and the rest of its call was lost.
        """
        self.ready(access="readback")
        request = self.prepare(SessionExportRequest, request)
        context = self.prepare(SessionExportAccessContext, context)

        async def operation():
            readback_failure: BaseException | None = None
            outcome: ExactConflict | ExactUnavailable | None = None
            try:
                async with (
                    self.acquire(
                        context,
                        session_id=request.ref.session_id,
                        session_instance_id=request.ref.session_instance_id,
                        actions=("readback", "expose") if expose else ("readback",),
                        audience=request.audience,
                        request=request,
                    ) as raw,
                    AsyncExitStack() as release_guard,
                ):
                    authorization = self.auth(raw, context)
                    record: ExportRecord | None = None
                    try:
                        session = await self.session(
                            request.ref.session_id, request.ref.session_instance_id
                        )
                        record = await self.record(
                            session, request, context, authorization, replay=False
                        )
                    except SessionExportConflict as error:
                        if expose:
                            raise
                        readback_failure = _safe_export_error(error, self.redactor)
                        outcome = ExactConflict()
                    except (SessionExportDenied, asyncio.CancelledError):
                        raise
                    except Exception as error:
                        if expose:
                            raise
                        readback_failure = _safe_export_error(error, self.redactor)
                        outcome = ExactUnavailable()
                    # Keep sanitized evidence in flight through guard cleanup.
                    # Raise outside the handler to avoid attaching the raw error.
                    # Only this exact failure may become a four-way lookup result;
                    # a replacement/aggregate from cleanup remains authoritative.
                    if readback_failure is not None:
                        raise readback_failure
                    if record is None:
                        if expose:
                            raise SessionExportUnavailable()
                        return ExactNotFound()
                    if expose:
                        if record.state == "retired":
                            raise SessionExportUnavailable()
                        payload = self.output(await load_output(self.store, session.id, record))
                        # Access can expire while stored text is read.
                        await self.check_current_time(session, authorization)
                        if request.mode == "reviewed_prose":
                            current, release = await self.released_output(
                                request,
                                record.receipt.expected.intent.source_commitment,
                                release_guard,
                            )
                            if (
                                current != payload
                                or release != record.receipt.expected.intent.release_receipt
                            ):
                                raise SessionExportConflict()
                            await self.check_current_time(session, authorization, release)
                        return payload
                    if finish:
                        await self.finish_admission(session, record, authorization)
                    return ExactMatch[SessionExportReceipt](receipt=record.receipt)
            except BaseException as error:
                if error is not readback_failure:
                    raise
            if outcome is None:
                # A policy guard must not turn a suppressed denial into success.
                raise SessionExportUnavailable()
            return outcome

        return await self.observed(
            operation,
            key=("read", uuid4().hex),
            expected=b"read",
            wait_for_settlement=wait_for_settlement,
        )

    async def inspect_clarification_source(
        self,
        request: SessionExportRequest,
        *,
        context: SessionExportAccessContext,
        sender: ParticipantRef,
        audience: ParticipantRef,
        expected: ClarificationSource | None = None,
    ) -> ClarificationSource:
        """Read an authenticated historical selection, never a disclosure permit."""
        from cayu.collaboration._clarification_export import acquire_clarification_source

        self.ready(access="readback")
        request = self.prepare(SessionExportRequest, request)
        context = self.prepare(SessionExportAccessContext, context)
        sender = self.prepare(ParticipantRef, sender)
        audience = self.prepare(ParticipantRef, audience)
        if expected is not None:
            expected = self.prepare(ClarificationSource, expected)

        async def operation():
            async with acquire_clarification_source(
                self,
                request,
                context=context,
                sender=sender,
                audience=audience,
                expected=expected,
            ) as projection:
                return self.prepare(ClarificationSource, projection.source)
            # A policy which suppresses a denied read cannot manufacture success.
            raise SessionExportUnavailable()

        return await self.observed(
            operation, key=("clarification-source", uuid4().hex), expected=b"read"
        )

    async def reconcile(
        self, request: SessionExportRequest, *, context: SessionExportAccessContext
    ) -> SessionExportReconciliation:
        """Finish published admission, or permanently exclude retained preparation.

        Current authorized retirement is separate from the historical exporter.
        No new export is prepared and no projector or release reader is invoked.
        """
        self.ready()
        request = self.prepare(SessionExportRequest, request)
        context = self.prepare(SessionExportAccessContext, context)

        async def operation():
            session = await self.session(request.ref.session_id, request.ref.session_instance_id)
            async with self.acquire(
                context,
                session_id=session.id,
                session_instance_id=session.instance_id,
                actions=("readback", "retire"),
                audience=request.audience,
                request=request,
            ) as raw:
                authorization = self.auth(raw, context)
                await self.check_current_time(session, authorization)
                current = await self._record(session, request)
                if current is None:
                    raise SessionExportUnavailable()
                if isinstance(current, ExportPreparation):
                    if self.participants is None:
                        raise SessionExportUnavailable()
                    current = await self.participants.exclude(session, request, authorization)
                elif current.admission is not None:
                    if self.participants is None:
                        raise SessionExportUnavailable()
                    current = await self.participants.complete(session, current, authorization)
                await self.check_current_time(session, authorization)
                return self.prepare(
                    SessionExportReconciliation,
                    {
                        "request": request,
                        "state": "published" if isinstance(current, ExportRecord) else "excluded",
                        "receipt": current.receipt if isinstance(current, ExportRecord) else None,
                    },
                )

        return await self.observed(
            operation,
            key=("reconcile", request.ref.session_id, operation_key(request.ref.operation)),
            expected=encoded(
                {"request": snapshot_input(request), "context": snapshot_input(context)}
            ),
        )

    async def settle(
        self,
        request: SessionExportSettlementRequest,
        *,
        context: SessionExportAccessContext,
        wait_for_settlement: bool = False,
    ) -> SessionExportSettlementReceipt:
        self.ready()
        request = self.prepare(SessionExportSettlementRequest, request)
        context = self.prepare(SessionExportAccessContext, context)
        original = request.request
        if (
            request.operation == original.ref.operation
            or request.operation.application_scope != original.ref.operation.application_scope
            or request.operation.namespace_incarnation
            != original.ref.operation.namespace_incarnation
            or request.operation.generation != original.ref.operation.generation
        ):
            raise SessionExportConflict()
        key = operation_key(request.operation)

        async def read_settlement(session, authorization):
            root = await self.root(session)
            if root is None:
                raise SessionExportUnavailable()
            self.validate_namespace(root, original)
            with read_scope(session.id):
                raw = await self.store.load_session_operation(session.id, key)
            await self.check_current_time(session, authorization)
            if raw is None:
                return None
            result = self.parse_record(SettlementRecord, raw).settlement
            if (
                result.request != request
                or result.initiator != self.initiator(authorization)
                or result.mandate_commitment != self.mandate_commitment(authorization)
            ):
                raise SessionExportConflict()
            return result

        async def operation():
            session = await self.session(original.ref.session_id, original.ref.session_instance_id)
            async with self.acquire(
                context,
                session_id=session.id,
                session_instance_id=session.instance_id,
                actions=("readback",),
                audience=original.audience,
                request=original,
            ) as raw:
                authorization = self.auth(raw, context)
                await self.check_current_time(session, authorization)
                replay = await read_settlement(session, authorization)
                if replay is not None:
                    return replay
            async with self.acquire(
                context,
                session_id=session.id,
                session_instance_id=session.instance_id,
                actions=("readback", request.mode),
                audience=original.audience,
                request=original,
            ) as raw:
                authorization = self.auth(raw, context)
                record = await self.record(session, original, context, authorization, replay=False)
                if record is None:
                    raise SessionExportUnavailable()
                if record.state != "pending":
                    replay = await read_settlement(session, authorization)
                    if replay is not None:
                        return replay
                    raise SessionExportConflict()
                acceptance = None
                if request.mode == "release":
                    reader = self.readers.get(original.audience)
                    if reader is None:
                        raise SessionExportUnavailable()
                    lookup = await reader.lookup(record.receipt)
                    checked = prepare_contract(
                        ExactMatch[SessionExportAcceptance], lookup, redactor=self.redactor
                    )
                    acceptance = checked.receipt
                    if (
                        acceptance.export_receipt != record.receipt
                        or acceptance.receiving_owner != original.audience
                    ):
                        raise SessionExportConflict()
                event = self.event(
                    session.id,
                    EventType.SESSION_EXPORT_RELEASED
                    if request.mode == "release"
                    else EventType.SESSION_EXPORT_RETIRED,
                    record.receipt.expected,
                )
                receipt = self.prepare(
                    SessionExportSettlementReceipt,
                    {
                        "request": request,
                        "initiator": self.initiator(authorization),
                        "mandate_commitment": self.mandate_commitment(authorization),
                        "acceptance": acceptance,
                        "event_id": event.id,
                    },
                )
                updated = self.prepare(
                    ExportRecord,
                    {
                        **snapshot_input(record),
                        "state": "released" if request.mode == "release" else "retired",
                        "settlement": receipt,
                    },
                )
                settlement = SettlementRecord(settlement=receipt)
                conflict = SessionExportConflict()
                for _ in range(4):
                    root = await self.root(session)
                    replay = await read_settlement(session, authorization)
                    if replay is not None:
                        return replay
                    if root is None or root.pending_count == 0:
                        raise SessionExportConflict()
                    # Recheck exact pending state after every concurrent counter change.
                    current = await self.record(
                        session, original, context, authorization, replay=False
                    )
                    if current != record:
                        replay = await read_settlement(session, authorization)
                        if replay is not None:
                            return replay
                        if current is not None and current.state == "pending":
                            # The export's own admission settled meanwhile.
                            raise SessionExportContended()
                        raise SessionExportConflict()
                    desired = root.model_copy(update={"pending_count": root.pending_count - 1})
                    try:
                        await self.publish(
                            session,
                            root,
                            desired,
                            key,
                            settlement.model_dump(mode="json"),
                            authorization,
                            [event],
                            additional_records={
                                operation_key(original.ref.operation): updated.model_dump(
                                    mode="json"
                                )
                            },
                        )
                        return receipt
                    except Exception as error:
                        replay = await read_settlement(session, authorization)
                        if replay is not None:
                            return replay
                        if not isinstance(error, SessionExportConflict):
                            raise
                        conflict = error
                raise conflict

        return await self.observed(
            operation,
            key=(original.ref.session_id, key),
            wait_for_settlement=wait_for_settlement,
            expected=encoded(
                {"request": snapshot_input(request), "context": snapshot_input(context)}
            ),
        )
