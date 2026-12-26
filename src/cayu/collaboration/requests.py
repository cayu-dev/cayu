"""Durable request-owner values; acceptance never grants execution authority."""

from __future__ import annotations

from hashlib import sha256
from typing import Annotated, Any, Literal

from pydantic import Field, StrictInt, StrictStr, field_validator, model_validator

from cayu._validation import canonical_bounded_durable_json_bytes
from cayu.collaboration._contracts import (
    MAX_DEPTH,
    MAX_ENVELOPE_BYTES,
    MAX_NODES,
    CollaborationContractError,
    ContractValue,
    ExpectedOperation,
    Generation,
    Identifier,
    InitiatorBinding,
    ObjectRef,
    OperationRef,
    OwnerRef,
    admit_input,
    admitted_canonical_bytes,
    only_reads_raw_input,
    snapshot_input,
)
from cayu.collaboration._permits import PermitCommand, PermitReceipt
from cayu.collaboration._producer_progress_contracts import (
    ProducerProgressEvidence,
    ProducerProgressReference,
)
from cayu.collaboration.exports import SessionExportReceipt, SessionExportRef
from cayu.collaboration.mandates import MandateResolution
from cayu.collaboration.participants import (
    CollaborationLimits,
    Counter,
    ParticipantRef,
    ParticipantSnapshot,
    VersionOne,
)
from cayu.collaboration.prepared_admission import (
    MAX_PREPARED_ADMISSION_BYTES,
    NativeCommitment,
    PreparedRecipientAdmission,
)
from cayu.sessions._external_content import ExternalContentRef

Millis = Annotated[StrictInt, Field(ge=1, le=2**53 - 1)]
MAX_CONTROL_INITIATOR_BYTES = 8 * 1024
MAX_REQUEST_CLARIFICATIONS = 32
MAX_REQUEST_TEXT_CHARACTERS = 16_384

RequestSizeReason = Literal[
    "text_characters", "request_bytes", "prompt_bytes", "policy_bytes", "planning_bytes"
]


class RequestTooLarge(CollaborationContractError):
    """A request, or a recipient's plan for it, does not fit. Nothing was shortened.

    A refused acceptance stores nothing. A plan is refused before it is stored when its
    records can be sized by then, and leaves no plan, permit or reservation. Two can't: a
    plan with resources learns the size of its later stages from the acquired material, and
    observers registered later take room from the admission. A plan refused at such a stage
    is already stored: cancel it, and its request can then be closed.
    ``reason`` names the limit; ``size`` is what was needed, or the least it can be.
    """

    def __init__(self, reason: RequestSizeReason, *, size: int, limit: int) -> None:
        subject, unit = {
            "text_characters": ("The request's text", "characters"),
            "request_bytes": ("The largest record of this request", "bytes"),
            "prompt_bytes": ("The recipient's first run request", "bytes"),
            "policy_bytes": ("The planning policy", "bytes"),
            "planning_bytes": ("The largest record of this plan", "bytes"),
        }[reason]
        super().__init__(
            f"{subject} needs at least {size} {unit}, over the limit of {limit} ({reason})."
        )
        self.reason = reason
        self.size = size
        self.limit = limit


class RequestAlias(ContractValue):
    """Original addressing intent, resolved only during first acceptance."""

    owner: OwnerRef
    alias: Identifier


def require_request_text(value: object) -> None:
    """Refuse longer text by name. A digest's byte length can't exceed four per character."""
    size, limit = 0, MAX_REQUEST_TEXT_CHARACTERS
    if type(value) is str:
        size = len(value)
    elif isinstance(value, ExternalContentRef):
        size = -(-value.byte_length // 4)
    if size > limit:
        raise RequestTooLarge("text_characters", size=size, limit=limit)


class CollaborationRequest(ContractValue):
    """A request as its sender submits it, and as every record of it repeats it.

    Submit the complete text. A retained request whose text is too long for the records
    that repeat it names the text by digest and length instead;
    ``CayuApp.read_collaboration_request_text`` returns it.
    """

    # The submitted text can exceed the envelope once escaped. It is never stored so.
    max_input_bytes = MAX_ENVELOPE_BYTES + 6 * MAX_REQUEST_TEXT_CHARACTERS

    operation: OperationRef
    kind: Literal["question", "contribution"]
    sender: ParticipantRef
    target: ParticipantRef | RequestAlias
    content: str | ExternalContentRef
    inputs: tuple[ObjectRef, ...] = Field(max_length=32)
    context_hint: ObjectRef | None
    delivery_contract: ObjectRef
    output_contract: ObjectRef | None
    independence_policy: ObjectRef
    disclosure_policy: ObjectRef
    ttl_ms: Millis
    cancellation: Literal["detach", "stop"]

    @model_validator(mode="before")
    @classmethod
    @only_reads_raw_input
    def named_text_limit(cls, value: Any) -> Any:
        # Before the input bound, which names neither the limit nor the size.
        if type(value) is dict:
            require_request_text(value.get("content"))
        return value

    @field_validator("content")
    @classmethod
    def bounded_text(cls, value: str | ExternalContentRef) -> str | ExternalContentRef:
        require_request_text(value)
        return value

    @model_validator(mode="after")
    def exact_intent(self) -> CollaborationRequest:
        if self.sender.owner != self.target.owner:
            raise ValueError("Request participants must belong to the same collaboration owner.")
        if self.operation.application_scope != self.sender.owner.application_scope:
            raise ValueError("Request namespace belongs to another scope.")
        if (self.kind == "question") != (self.output_contract is not None):
            raise ValueError("Only questions require an output contract.")
        refs = (
            *self.inputs,
            self.delivery_contract,
            self.independence_policy,
            self.disclosure_policy,
            *((self.context_hint,) if self.context_hint is not None else ()),
            *((self.output_contract,) if self.output_contract is not None else ()),
        )
        if any(ref.revision is None for ref in refs):
            raise ValueError("Request inputs and contracts require pinned revisions.")
        return self


class RequestRef(ContractValue):
    owner: OwnerRef
    request_id: Identifier
    incarnation: Identifier


class RequestSelection(ContractValue):
    reference: RequestRef
    sender: ParticipantSnapshot
    recipient: ParticipantSnapshot
    accepted_at_ms: Millis
    expires_at_ms: Millis


class RequestIntent(ContractValue):
    request: CollaborationRequest
    selection: RequestSelection
    limits: CollaborationLimits
    authority: MandateResolution


class RequestCommand(ExpectedOperation[RequestIntent]):
    kind: Literal["question", "contribution"]
    mode: Literal["request"] = "request"
    schema_version: VersionOne = 1
    receipt_stage: Literal["accepted"] = "accepted"

    @model_validator(mode="after")
    def exact_selection(self) -> RequestCommand:
        original = self.intent.request
        chosen = self.intent.selection
        authority = self.intent.authority
        leaf = authority.chain.entries[-1]
        if (
            self.operation != original.operation
            or self.kind != original.kind
            or self.source != self.destination
            or self.destination != chosen.reference.owner
            or original.sender != chosen.sender.reference
            or original.sender.owner != self.source
            or chosen.recipient.reference.owner != self.destination
            or (
                isinstance(original.target, ParticipantRef)
                and original.target != chosen.recipient.reference
            )
            or chosen.expires_at_ms - chosen.accepted_at_ms != original.ttl_ms
            or authority.principal.issuer != self.initiator.issuer
            or authority.principal.principal != self.initiator.principal
            or leaf.reference != self.initiator.mandate
            or leaf.participant != original.sender
            or self.initiator.participant
            != ObjectRef(
                owner=original.sender.owner,
                kind="participant",
                object_id=original.sender.participant_id,
                incarnation=original.sender.incarnation,
            )
        ):
            raise ValueError("Request selection conflicts with its original authority.")
        return self


class RequestEvent(ContractValue):
    id: Identifier
    sequence: Generation
    operation: OperationRef
    request: RequestRef
    type: Literal[
        "request_accepted",
        "request_admission",
        "request_progress",
        "request_answered",
        "request_failed",
        "request_declined",
        "request_cancelled",
        "request_expired",
        "request_observation_registered",
        "clarification_opened",
        "clarification_replied",
        "clarification_closed",
    ]
    participants: tuple[ParticipantRef, ...] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def scope_matches(self) -> RequestEvent:
        if (
            self.operation.application_scope != self.request.owner.application_scope
            or any(ref.owner != self.request.owner for ref in self.participants)
            or len(set(self.participants)) != len(self.participants)
        ):
            raise ValueError("Request event authority conflicts.")
        return self


class RequestReceipt(ContractValue):
    expected: RequestCommand
    event: RequestEvent

    @model_validator(mode="after")
    def exact_receipt(self) -> RequestReceipt:
        selected = self.expected.intent.selection
        refs = tuple(dict.fromkeys((selected.sender.reference, selected.recipient.reference)))
        if (
            self.event.operation != self.expected.operation
            or self.event.request != selected.reference
            or self.event.type != "request_accepted"
            or self.event.participants != refs
        ):
            raise ValueError("Request receipt conflicts with acceptance.")
        return self


class RequestControl(ContractValue):
    operation: OperationRef
    expected: RequestCommand
    expected_revision: Generation
    kind: Literal["cancel", "expire"]
    source_receipt: SessionExportReceipt | None = None

    @model_validator(mode="after")
    def separate_control(self) -> RequestControl:
        if (
            self.operation.application_scope != self.expected.operation.application_scope
            or self.operation.namespace_incarnation != self.expected.operation.namespace_incarnation
            or self.operation.generation != self.expected.operation.generation
            or self.operation == self.expected.operation
        ):
            raise ValueError(
                "Control requires a separate key in the accepted namespace generation."
            )
        return self


class RequestControlCommand(ExpectedOperation[RequestControl]):
    kind: Literal["cancel", "expire"]
    mode: Literal["request_control"] = "request_control"
    schema_version: VersionOne = 1
    receipt_stage: Literal["elected"] = "elected"

    @model_validator(mode="after")
    def exact_control(self) -> RequestControlCommand:
        # Bound the combined initiating identity, including JSON escaping, so
        # acceptance can reserve future controls independently of their author.
        canonical_bounded_durable_json_bytes(
            snapshot_input(self.initiator),
            "control initiator",
            max_bytes=MAX_CONTROL_INITIATOR_BYTES,
            max_nodes=MAX_NODES,
            max_nesting=MAX_DEPTH,
        )
        if (
            self.operation != self.intent.operation
            or self.kind != self.intent.kind
            or self.source != self.destination
            or self.destination != self.intent.expected.destination
        ):
            raise ValueError("Control command authority conflicts.")
        return self


class RequestControlReceipt(ContractValue):
    expected: RequestControlCommand
    state: Literal["cancelled", "expired"]
    revision: Generation
    elected_at_ms: Millis
    event: RequestEvent

    @model_validator(mode="after")
    def exact_election(self) -> RequestControlReceipt:
        command = self.expected
        selected = command.intent.expected.intent.selection
        if (
            self.revision != command.intent.expected_revision + 1
            or self.event.operation != command.operation
            or self.event.request != selected.reference
            or self.event.type != "request_" + self.state
            or self.event.participants
            != tuple(dict.fromkeys((selected.sender.reference, selected.recipient.reference)))
            or self.elected_at_ms < selected.accepted_at_ms
            or (self.state == "expired") != (self.elected_at_ms >= selected.expires_at_ms)
            or (command.kind == "expire" and self.state != "expired")
        ):
            raise ValueError("Control receipt conflicts with its election.")
        return self


AdmissionDecision = Literal["continue", "fork", "fresh", "defer", "decline", "clarify"]
AdmissionState = Literal[
    "undecided", "planning", "preparing", "deferred", "clarifying", "admitted", "closed"
]
RequestOutcomeKind = Literal["answered", "failed", "declined"]


class RequestAdmissionCommand(ContractValue):
    """Authenticated receiving-owner admission decision."""

    operation: OperationRef
    mode: Literal["request_admission"] = "request_admission"
    expected: RequestCommand
    expected_revision: Generation
    expected_input_revision: Annotated[StrictInt, Field(ge=0, le=MAX_REQUEST_CLARIFICATIONS)]
    expected_input_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    generation: Generation
    decision: AdmissionDecision
    proposal_commitment: Identifier | None = None
    source_export: SessionExportRef | None = None
    source_receipt: SessionExportReceipt | None = None
    evidence: tuple[ObjectRef, ...] = Field(max_length=32)
    initiator: InitiatorBinding
    prepared: PreparedRecipientAdmission | None = None

    @model_validator(mode="after")
    def exact_admission(self) -> RequestAdmissionCommand:
        source_required = self.prepared is None and self.decision in {"continue", "fork", "fresh"}
        if (
            self.operation.application_scope != self.expected.operation.application_scope
            or self.operation.namespace_incarnation != self.expected.operation.namespace_incarnation
            or self.operation.generation != self.expected.operation.generation
            or self.operation == self.expected.operation
            or self.generation < 1
            or (
                self.source_receipt is not None
                and self.source_receipt.expected.intent.request.ref != self.source_export
            )
            or (self.source_export is not None and self.source_receipt is None)
            or (source_required and self.source_receipt is None)
            or (
                self.source_receipt is not None
                and not source_export_matches_request(
                    self.source_receipt,
                    self.expected.intent.request,
                    self.expected.initiator,
                )
            )
        ):
            raise ValueError("Admission operation conflicts with its request.")
        if self.prepared is not None:
            if (
                self.decision != self.prepared.target.kind
                or self.source_export is not None
                or self.source_receipt is not None
                or self.evidence
                or self.prepared.recipient != self.expected.intent.selection.recipient.reference
            ):
                raise ValueError("Prepared admission conflicts with its request.")
            admitted_canonical_bytes(
                admit_input(self), "prepared admission", max_bytes=MAX_PREPARED_ADMISSION_BYTES
            )
        return self


def source_export_matches_request(
    source: SessionExportReceipt,
    request: CollaborationRequest,
    initiator: InitiatorBinding,
) -> bool:
    """Check the complete source evidence tuple for a collaboration request.

    The source reference and output commitment are necessary but not
    sufficient: a receipt from another producer, session policy, or projector
    must not satisfy this request merely because it is valid on its own.
    """
    source_request = source.expected.intent.request
    recipient_owner = request.target.owner
    return (
        source.expected.initiator == initiator
        and source.expected.source == request.sender.owner
        and source.expected.destination == recipient_owner
        and source_request.audience == recipient_owner
        and request.output_contract is not None
        and source_request.projector == request.output_contract
        and source_request.policy == request.disclosure_policy
    )


class RequestAdmissionReceipt(ContractValue):
    command: RequestAdmissionCommand
    state: AdmissionState
    revision: Generation
    decided_at_ms: Millis
    event: RequestEvent
    admission_permit: PermitReceipt | None = None

    @model_validator(mode="after")
    def exact_receipt(self) -> RequestAdmissionReceipt:
        selected = self.command.expected.intent.selection
        expected_state = {
            "continue": "admitted"
            if self.command.evidence or self.command.prepared
            else "preparing",
            "fork": "admitted" if self.command.evidence or self.command.prepared else "preparing",
            "fresh": "admitted" if self.command.evidence or self.command.prepared else "preparing",
            "defer": "deferred",
            "clarify": "clarifying",
            "decline": "closed",
        }[self.command.decision]
        if (
            self.event.operation != self.command.operation
            or self.event.request != selected.reference
            or self.event.type != "request_admission"
            or self.event.participants
            != tuple(dict.fromkeys((selected.sender.reference, selected.recipient.reference)))
            or self.state != expected_state
            or self.revision != self.command.expected_revision + 1
            or self.decided_at_ms < selected.accepted_at_ms
        ):
            raise ValueError("Admission receipt conflicts with its decision.")
        if (self.command.prepared is None) != (self.admission_permit is None):
            raise ValueError("Prepared admission requires exact lifecycle evidence.")
        if self.admission_permit is not None:
            prepared = self.command.prepared
            assert prepared is not None
            permit = self.admission_permit.expected.intent.request
            permit_command = self.admission_permit.expected
            identity = (
                "prepared-admission:"
                + sha256(
                    admitted_canonical_bytes(
                        admit_input(self.command.operation),
                        "prepared admission operation",
                        max_bytes=MAX_PREPARED_ADMISSION_BYTES,
                    )
                ).hexdigest()
            )
            commitment = sha256(
                admitted_canonical_bytes(
                    admit_input(self.command),
                    "prepared admission",
                    max_bytes=MAX_PREPARED_ADMISSION_BYTES,
                )
            ).hexdigest()
            if (
                permit.participant != prepared.recipient
                or permit.operation
                != self.command.operation.model_copy(update={"caller_key": identity + ":permit"})
                or permit.settlement_operation
                != self.command.operation.model_copy(update={"caller_key": identity + ":settled"})
                or permit_command.initiator != self.command.initiator
                or permit_command.source != selected.reference.owner
                or permit_command.destination != selected.reference.owner
                or permit_command.intent.limits != self.command.expected.intent.limits
                or permit.expected_lifecycle_revision != prepared.lifecycle_revision
                or permit.expected_configuration_revision != prepared.configuration_revision
                or permit.admission_generation != prepared.admission_generation
                or permit.source_operation != self.command.operation
                or permit.admission_commitment != commitment
                or permit.effect_scope != "request_prepared_admission"
                or permit.target_state != "existing"
                or permit.required_settlement != "quiescence"
                or permit.target
                != ObjectRef(
                    owner=selected.reference.owner,
                    kind="collaboration_request",
                    object_id=selected.reference.request_id,
                    incarnation=selected.reference.incarnation,
                )
            ):
                raise ValueError("Prepared admission lifecycle evidence conflicts.")
        return self


class RequestProgressCommand(ContractValue):
    """One authenticated, idempotent producer progress occurrence."""

    operation: OperationRef
    mode: Literal["request_progress"] = "request_progress"
    expected: RequestCommand
    expected_revision: Generation
    admission_generation: Generation
    publisher: InitiatorBinding
    sequence: Generation
    kind: Literal["started", "prepared", "producing", "published"]
    commitment: Identifier
    source_receipt: SessionExportReceipt | None = None

    @model_validator(mode="after")
    def exact_namespace(self) -> RequestProgressCommand:
        original = self.expected.operation
        source = self.source_receipt
        if (
            self.operation.application_scope != original.application_scope
            or self.operation.namespace_incarnation != original.namespace_incarnation
            or self.operation.generation != original.generation
            or self.operation == original
            or self.expected_revision < 1
            or (
                source is not None
                and (
                    source.expected.intent.output_commitment != self.commitment
                    or source.expected.intent.request.audience
                    != self.expected.intent.selection.recipient.reference.owner
                )
            )
        ):
            raise ValueError("Progress operation conflicts with its request namespace.")
        return self


class ProducerProgressCommand(RequestProgressCommand):
    """Owner-produced native milestone, distinct from a caller's export receipt."""

    producer: OperationRef
    evidence: ProducerProgressEvidence

    @model_validator(mode="after")
    def native_progress(self):
        if (
            self.source_receipt is not None
            or self.producer != self.evidence.registration
            or self.kind != self.evidence.kind
            or self.commitment != self.evidence.native_commitment
        ):
            raise ValueError("Producer progress native evidence conflicts.")
        return self


class RequestProgressReceipt(ContractValue):
    command: ProducerProgressCommand | RequestProgressCommand
    revision: Generation
    event: RequestEvent

    @model_validator(mode="after")
    def exact_receipt(self) -> RequestProgressReceipt:
        selected = self.command.expected.intent.selection
        if (
            self.event.operation != self.command.operation
            or self.event.request != selected.reference
            or self.event.type != "request_progress"
            or self.event.participants
            != tuple(dict.fromkeys((selected.sender.reference, selected.recipient.reference)))
            or self.revision != self.command.expected_revision + 1
        ):
            raise ValueError("Progress receipt conflicts with its event.")
        return self


class RequestOutcomeCommand(ContractValue):
    """Authenticated answer/failure/decline election request."""

    operation: OperationRef
    mode: Literal["request_outcome"] = "request_outcome"
    expected: RequestCommand
    expected_revision: Generation
    outcome: RequestOutcomeKind
    commitment: Identifier | None = None
    source_receipt: SessionExportReceipt | None = None
    initiator: InitiatorBinding

    @model_validator(mode="after")
    def exact_outcome(self) -> RequestOutcomeCommand:
        source = self.source_receipt
        source_audience = None if source is None else source.expected.intent.request.audience
        if (
            self.operation.application_scope != self.expected.operation.application_scope
            or self.operation.namespace_incarnation != self.expected.operation.namespace_incarnation
            or self.operation.generation != self.expected.operation.generation
            or self.operation == self.expected.operation
            or self.expected_revision < 1
            or (self.outcome == "answered" and self.source_receipt is None)
            or (
                self.outcome == "answered"
                and (
                    self.commitment is None
                    or source is None
                    or source.expected.intent.output_commitment != self.commitment
                    or source_audience != self.expected.intent.selection.recipient.reference.owner
                    or not source_export_matches_request(
                        source,
                        self.expected.intent.request,
                        self.expected.initiator,
                    )
                )
            )
        ):
            raise ValueError("Outcome operation conflicts with its request.")
        return self


class ProducerOutcomeCommand(ContractValue):
    """Store-minted election tuple; data is not attached-producer authority."""

    operation: OperationRef
    mode: Literal["producer_outcome"] = "producer_outcome"
    expected: RequestCommand
    expected_revision: Generation
    outcome: Literal["answered", "failed"]
    initiator: InitiatorBinding
    producer: OperationRef
    completion: OperationRef
    publisher_generation: Generation
    terminal_frontier: Counter
    native_commitment: NativeCommitment
    commitment: NativeCommitment
    export: OperationRef | None = None
    destination: OperationRef | None = None
    output_failure: OperationRef | None = None

    @model_validator(mode="after")
    def exact_producer_outcome(self):
        original = self.expected.operation
        if (
            self.operation == original
            or any(
                (item.application_scope, item.namespace_incarnation, item.generation)
                != (original.application_scope, original.namespace_incarnation, original.generation)
                for item in (
                    self.operation,
                    self.producer,
                    self.completion,
                    *(() if self.export is None else (self.export,)),
                    *(() if self.destination is None else (self.destination,)),
                    *(() if self.output_failure is None else (self.output_failure,)),
                )
            )
            or (self.outcome == "answered") != (self.export is not None)
            or (self.export is None) != (self.destination is None)
            or (self.output_failure is not None and self.outcome != "failed")
            or self.terminal_frontier > 64
        ):
            raise ValueError("Producer outcome identity is inconsistent.")
        return self


class RequestOutcomeReceipt(ContractValue):
    command: RequestOutcomeCommand | ProducerOutcomeCommand
    revision: Generation
    elected_at_ms: Millis
    event: RequestEvent

    @model_validator(mode="after")
    def exact_receipt(self) -> RequestOutcomeReceipt:
        selected = self.command.expected.intent.selection
        if (
            self.event.operation != self.command.operation
            or self.event.request != selected.reference
            or self.event.type != "request_" + self.command.outcome
            or self.event.participants
            != tuple(dict.fromkeys((selected.sender.reference, selected.recipient.reference)))
            or self.revision != self.command.expected_revision + 1
            or self.elected_at_ms < selected.accepted_at_ms
        ):
            raise ValueError("Outcome receipt conflicts with its election.")
        return self


class RequestObservation(ContractValue):
    """Finite pull observation registration and its durable coverage frontier."""

    key: Identifier
    filter_commitment: Identifier
    projection_commitment: Identifier
    after_sequence: Counter
    coverage_sequence: Counter
    revision: Generation
    retention_until_ms: Millis | None = None

    @model_validator(mode="after")
    def valid_frontier(self) -> RequestObservation:
        if self.coverage_sequence < self.after_sequence:
            raise ValueError("Observation coverage cannot precede its cursor.")
        if self.retention_until_ms is not None and self.retention_until_ms < 0:
            raise ValueError("Observation retention is invalid.")
        return self


class RequestObservationReceipt(ContractValue):
    mode: Literal["request_observation"] = "request_observation"
    operation: OperationRef
    expected: RequestCommand
    intent: RequestObservation
    initiator: InitiatorBinding
    request: RequestRef
    observation: RequestObservation
    event: RequestEvent

    @model_validator(mode="after")
    def exact_receipt(self) -> RequestObservationReceipt:
        original = self.intent
        current = self.observation
        if (
            self.event.operation != self.operation
            or self.event.request != self.request
            or self.event.type != "request_observation_registered"
            or self.request != self.expected.intent.selection.reference
            or current.key != original.key
            or current.filter_commitment != original.filter_commitment
            or current.projection_commitment != original.projection_commitment
            or current.after_sequence != original.after_sequence
            or current.retention_until_ms != original.retention_until_ms
            or current.coverage_sequence < current.after_sequence
            or current.revision < original.revision
        ):
            raise ValueError("Observation receipt conflicts with its event.")
        return self


class RequestObservationPage(ContractValue):
    """Bounded source-owned readback at a current transactional frontier.

    Registration is immutable; each read reconciles coverage with publication.
    """

    registration: RequestObservationReceipt
    events: tuple[RequestEvent, ...] = Field(max_length=64)
    coverage_sequence: Counter
    complete: bool

    @model_validator(mode="after")
    def exact_page(self) -> RequestObservationPage:
        observation = self.registration.observation
        if (
            self.coverage_sequence < observation.coverage_sequence
            or any(event.request != self.registration.request for event in self.events)
            or any(event.sequence > self.coverage_sequence for event in self.events)
            or any(event.sequence <= observation.after_sequence for event in self.events)
            or any(
                a.sequence >= b.sequence for a, b in zip(self.events, self.events[1:], strict=False)
            )
        ):
            raise ValueError("Observation page conflicts with its registered frontier.")
        return self


class ClarificationFrontier(ContractValue):
    """Owner-retained frontier, independent of the bounded ordinary event tuple."""

    generation: StrictInt = Field(default=0, ge=0, le=MAX_REQUEST_CLARIFICATIONS)
    lineage: OperationRef | None = None
    input_revision: StrictInt = Field(default=0, ge=0, le=MAX_REQUEST_CLARIFICATIONS)
    input_sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")] | None = None

    @model_validator(mode="after")
    def coherent(self) -> ClarificationFrontier:
        if (
            (self.generation == 0) != (self.lineage is None)
            or self.input_revision > self.generation
            or (self.input_revision == 0) != (self.input_sha256 is None)
        ):
            raise ValueError("Clarification frontier is inconsistent.")
        return self


class RequestSnapshot(ContractValue):
    """Current owner state, independently authenticated against immutable receipts."""

    receipt: RequestReceipt
    permit: PermitCommand
    revision: Generation
    state: Literal["open", "answered", "failed", "declined", "cancelled", "expired"]
    admission: AdmissionState
    delivery: Literal["pending", "excluded", "published"]
    terminal: RequestControlReceipt | None
    next_due_at_ms: Counter
    admission_generation: Annotated[Generation, Field(ge=0)] = 0
    admission_decision: AdmissionDecision | None = None
    admission_operation: OperationRef | None = None
    progress: tuple[ProducerProgressReference | RequestProgressReceipt, ...] = Field(
        default=(), max_length=64
    )
    outcome: RequestOutcomeReceipt | None = None
    observations: tuple[RequestObservation, ...] = Field(default=(), max_length=32)
    observation_revision: Annotated[Generation, Field(ge=0)] = 0
    event_sequences: tuple[Generation, ...] = Field(default=(), max_length=64)
    producer_operation: OperationRef | None = None
    producer_settlement: OperationRef | None = None
    clarification: ClarificationFrontier = Field(default_factory=ClarificationFrontier)

    @model_validator(mode="after")
    def coherent_state(self) -> RequestSnapshot:
        reference = self.receipt.expected.intent.selection.reference
        if self.producer_settlement is not None and (
            self.producer_operation is None
            or self.producer_settlement.application_scope
            != self.producer_operation.application_scope
            or self.producer_settlement.namespace_incarnation
            != self.producer_operation.namespace_incarnation
            or self.producer_settlement.generation != self.producer_operation.generation
        ):
            raise ValueError("Producer settlement identity is inconsistent.")
        if self.producer_operation is not None and (
            self.producer_operation.application_scope
            != self.receipt.expected.operation.application_scope
            or self.producer_operation.namespace_incarnation
            != self.receipt.expected.operation.namespace_incarnation
            or self.producer_operation.generation != self.receipt.expected.operation.generation
        ):
            raise ValueError("Producer responsibility belongs to another request namespace.")
        if (
            self.clarification.lineage is not None
            and self.clarification.lineage.application_scope != reference.owner.application_scope
        ):
            raise ValueError("Clarification frontier belongs to another application scope.")
        if (
            not self.event_sequences
            or self.event_sequences[0] != self.receipt.event.sequence
            or any(
                a >= b for a, b in zip(self.event_sequences, self.event_sequences[1:], strict=False)
            )
        ):
            raise ValueError("Request event frontier is inconsistent.")
        responsibility = self.permit.intent.request
        if (
            responsibility.source_operation != self.receipt.expected.operation
            or responsibility.participant
            != self.receipt.expected.intent.selection.recipient.reference
            or responsibility.target
            != ObjectRef(
                owner=reference.owner,
                kind="collaboration_request",
                object_id=reference.request_id,
                incarnation=reference.incarnation,
            )
        ):
            raise ValueError("Request responsibility conflicts with its acceptance.")
        if self.state == "open":
            if (
                self.terminal is not None
                or self.outcome is not None
                or self.delivery != "pending"
                or (
                    self.admission == "undecided"
                    and (
                        self.revision != 1
                        or self.admission_generation != 0
                        or self.next_due_at_ms
                        != self.receipt.expected.intent.selection.accepted_at_ms
                    )
                )
                or (self.admission != "undecided" and self.admission_generation < 1)
            ):
                raise ValueError("Open request responsibility is inconsistent.")
        elif self.state in {"cancelled", "expired"} and (
            self.terminal is None
            or self.terminal.expected.intent.expected != self.receipt.expected
            or self.terminal.state != self.state
            or self.terminal.revision != self.revision
            or self.admission != "closed"
            or self.delivery
            not in (
                ("excluded",)
                if self.producer_operation is None
                else ("excluded", "published")
                if self.producer_settlement is not None
                else ("pending",)
            )
            or self.next_due_at_ms != 0
        ):
            raise ValueError("Terminal request evidence is inconsistent.")
        elif self.state in {"answered", "failed", "declined"} and (
            self.terminal is not None
            or self.outcome is None
            or self.outcome.command.expected != self.receipt.expected
            or self.outcome.command.outcome != self.state
            or self.outcome.revision != self.revision
            or self.admission not in {"admitted", "closed"}
            or self.next_due_at_ms != 0
        ):
            raise ValueError("Request outcome evidence is inconsistent.")
        return self


class RequestDueCursor(ContractValue):
    """Position for current due inspection, not an observation or history pin."""

    after: Counter


class RequestDuePage(ContractValue):
    items: tuple[RequestSnapshot, ...] = Field(max_length=64)
    next_cursor: RequestDueCursor | None
    observed_at_ms: Millis
