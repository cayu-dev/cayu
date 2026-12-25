"""Exact private session-export publication authority and retained records.

Scopes enclose only runtime-owned store calls, never application callbacks. Their
immutable bytes survive off-thread dispatch without becoming caller capabilities.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from cayu._validation import (
    MAX_DURABLE_JSON_ENVELOPE_NESTING,
    canonical_bounded_durable_json_bytes,
    canonical_durable_json_bytes,
)
from cayu.collaboration._contracts import (
    MAX_ENVELOPE_BYTES,
    ContractValue,
    InitiatorBinding,
    OperationRef,
)
from cayu.collaboration._permits import PermitCommand
from cayu.collaboration._preparation import contract_bytes
from cayu.collaboration._producer_bounds import MAX_OUTPUT_DESTINATIONS
from cayu.collaboration._session_export_bounds import initiator_bytes
from cayu.collaboration._session_export_output import (
    MAX_ENCODED_OUTPUT_BYTES,
    output_bytes,
    output_commitment,
)
from cayu.collaboration.exports import (
    ExportDigest,
    SessionExportAuthorization,
    SessionExportConflict,
    SessionExportContended,
    SessionExportNamespace,
    SessionExportReceipt,
    SessionExportRequest,
    SessionExportSettlementReceipt,
    SessionExportUnavailable,
)
from cayu.messages import TextPart
from cayu.sessions._external_content import (
    ExternalContentRef,
    ExternalContentUnavailable,
    operation_content_key,
)
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.events import Event
    from cayu.sessions.records import Session, TranscriptRecord
    from cayu.sessions.store import SessionStore

ROOT_KEY = "session_exports"
OPERATION_PREFIX = "session-export:"
NAMESPACE_KEY = OPERATION_PREFIX + "namespace"
#: Charged for one export's records. Text stored beside them is charged on top of it.
EXPORT_RESERVATION_BYTES = 64 * 1024
#: Output that every released version reads inside its record.
INLINE_OUTPUT_BYTES = 8 * 1024


def encoded(value: object) -> bytes:
    return canonical_bounded_durable_json_bytes(
        value, "session export", max_bytes=64 * 1024, max_nodes=8192, max_nesting=64
    )


def digest(value: object) -> str:
    return sha256(encoded(value)).hexdigest()


def source_digest(records: Sequence[TranscriptRecord]) -> str:
    # Native rows have their own durable bounds. The smaller export envelope
    # must not prevent committing evidence of a source-envelope rejection.
    return sha256(source_bytes(records)).hexdigest()


def source_bytes(records: Sequence[TranscriptRecord]) -> bytes:
    return canonical_durable_json_bytes(
        [record.model_dump(mode="json", warnings=False) for record in records],
        "export source",
        max_nesting=MAX_DURABLE_JSON_ENVELOPE_NESTING,
    )


def selected_source_size(records: Sequence[TranscriptRecord]) -> int:
    """Bytes of the content selected for a projector: text as itself, the rest as JSON."""
    size = 0
    for record in records:
        for part in record.message.content:
            if isinstance(part, TextPart):
                size += len(part.text.encode("utf-8", "surrogatepass"))
            else:
                size += len(
                    canonical_durable_json_bytes(
                        part.model_dump(mode="json", warnings=False),
                        "export source",
                        max_nesting=MAX_DURABLE_JSON_ENVELOPE_NESTING,
                    )
                )
    return size


def operation_key(operation: ContractValue) -> str:
    return (
        OPERATION_PREFIX + sha256(contract_bytes(operation, redactor=SecretRedactor())).hexdigest()
    )


class ExportRoot(ContractValue):
    namespace: SessionExportNamespace
    export_count: StrictInt = Field(ge=0, le=1024)
    pending_count: StrictInt = Field(ge=0, le=64)
    retained_bytes: StrictInt = Field(ge=0, le=64 * 1024 * 1024)
    admission_count: StrictInt = Field(default=0, ge=0, le=64)
    # Mandatory negative control is reserved by the producer registration's
    # finite destination set, separately from optional content-export capacity.
    producer_exclusion_count: StrictInt = Field(default=0, ge=0, le=MAX_OUTPUT_DESTINATIONS)
    producer_exclusion_bytes: StrictInt = Field(
        default=0, ge=0, le=MAX_OUTPUT_DESTINATIONS * MAX_ENVELOPE_BYTES
    )


class ExportFutureExclusion(ContractValue):
    """Exact no-late-publication fence; no export or participant permit was admitted."""

    mode: Literal["producer_export_exclusion"] = "producer_export_exclusion"
    state: Literal["excluded"] = "excluded"
    request: SessionExportRequest
    registration: OperationRef
    registration_commitment: ExportDigest
    closure_commitment: ExportDigest
    initiator: InitiatorBinding
    reserved_bytes: StrictInt = Field(
        default=MAX_ENVELOPE_BYTES, ge=MAX_ENVELOPE_BYTES, le=MAX_ENVELOPE_BYTES
    )


class ExportAdmission(ContractValue):
    request: SessionExportRequest
    authorization: SessionExportAuthorization
    source_commitment: ExportDigest
    # Source-owner-only CAS evidence; never part of the public export intent.
    validation_source_commitment: ExportDigest | None = None
    permit: PermitCommand
    settled: StrictBool = False

    @model_validator(mode="after")
    def exact_permit(self) -> ExportAdmission:
        if (self.request.source_selection == "assistant_visible_text_v1") != (
            self.validation_source_commitment is not None
        ):
            raise ValueError("Export admission requires exact source validation evidence.")
        mandate = self.authorization.mandate
        permit = self.permit.intent.request
        if (
            mandate is None
            or mandate.chain.entries[-1].participant != permit.participant
            or permit.source_operation != self.request.ref.operation
            or permit.target.kind != "session_export"
            or permit.target.object_id != operation_key(self.request.ref.operation)
            or permit.target.incarnation != self.request.ref.session_instance_id
            or permit.target_state != "future"
            or permit.effect_scope != "source_export"
            or permit.required_settlement != "exclusion"
        ):
            raise ValueError("Participant export admission authority conflicts.")
        return self


class ExportValidationFailure(ContractValue):
    """Exact deterministic projection rejection; neither authorization nor retry evidence."""

    request: SessionExportRequest
    source_commitment: ExportDigest
    # Each refuses this request for good, so an owner can close it. A limit that clears,
    # such as pending capacity, is never retained.
    reason: Literal[
        "validator_rejected",
        "projection_too_large",
        "source_too_large",
        "record_too_large",
        "retained_capacity",
    ]


class ExportPreparation(ContractValue):
    admission: ExportAdmission
    state: Literal["prepared", "excluded"] = "prepared"
    reserved_bytes: StrictInt = Field(ge=1, le=64 * 1024 * 1024)
    excluded_by: InitiatorBinding | None = None
    exclusion_mandate_commitment: ExportDigest | None = None
    validation_failure: ExportValidationFailure | None = None

    @model_validator(mode="after")
    def exact_exclusion(self) -> ExportPreparation:
        if self.validation_failure is not None and (
            self.validation_failure.request != self.admission.request
            or self.validation_failure.source_commitment != self.admission.source_commitment
        ):
            raise ValueError("Export validation failure conflicts with its source admission.")
        if (self.state == "excluded") != (self.excluded_by is not None):
            raise ValueError("Export preparation exclusion authority conflicts.")
        if self.state == "prepared" and self.admission.settled:
            raise ValueError("Prepared export cannot discharge its participant admission.")
        if self.excluded_by is not None:
            initiator_bytes(self.excluded_by)
        if (self.excluded_by is not None and self.excluded_by.mandate is not None) != (
            self.exclusion_mandate_commitment is not None
        ):
            raise ValueError("Exclusion must bind its initiating mandate.")
        return self


class ExportRecord(ContractValue):
    receipt: SessionExportReceipt
    # The output itself, as every released version wrote it, or the name of the output
    # stored beside this record. One field, so an inline record keeps its stored form and
    # every digest taken of it.
    payload_json: str | ExternalContentRef
    state: Literal["pending", "released", "retired"] = "pending"
    settlement: SessionExportSettlementReceipt | None = None
    reserved_bytes: StrictInt = Field(ge=1, le=64 * 1024 * 1024)
    admission: ExportAdmission | None = None

    @model_validator(mode="after")
    def consistent_evidence(self) -> ExportRecord:
        expected = self.receipt.expected
        initiator_bytes(expected.initiator)
        authorization = expected.intent.authorization
        if expected.initiator != authorization.initiating_identity():
            raise ValueError("Conflicting export evidence.")
        payload = self.payload_json
        if isinstance(payload, str):
            if len(payload.encode("utf-8")) > INLINE_OUTPUT_BYTES:
                raise ValueError("Conflicting export evidence.")
            self.parse_output(payload)
        elif (
            payload.sha256 != expected.intent.output_commitment
            or payload.byte_length > MAX_ENCODED_OUTPUT_BYTES
        ):
            raise ValueError("Conflicting export evidence.")
        if (expected.initiator.participant is not None) != (self.admission is not None):
            raise ValueError("Participant export requires exact retained admission.")
        if self.admission is not None and (
            self.admission.request != expected.intent.request
            or self.admission.authorization != authorization
            or self.admission.source_commitment != expected.intent.source_commitment
            or self.admission.permit.intent.request.target.owner != expected.source
        ):
            raise ValueError("Export receipt conflicts with participant admission.")
        release = expected.intent.release_receipt
        if release is not None and release.expected.source_owner != expected.source:
            raise ValueError("Payload conflicts with exact reviewed content.")
        if self.state == "pending":
            if self.settlement is not None:
                raise ValueError("Pending export carries terminal evidence.")
        elif (
            self.settlement is None
            or self.settlement.request.request != expected.intent.request
            or self.settlement.request.mode
            != {"released": "release", "retired": "retire"}[self.state]
            or (
                self.settlement.acceptance is not None
                and self.settlement.acceptance.export_receipt != self.receipt
            )
        ):
            raise ValueError("Conflicting settlement evidence.")
        return self

    @property
    def expected_reservation(self) -> int:
        payload = self.payload_json
        stored = 0 if isinstance(payload, str) else payload.byte_length
        return EXPORT_RESERVATION_BYTES + stored

    def parse_output(self, canonical: str) -> dict[str, Any]:
        """Check complete output, inline or loaded, against everything the receipt binds."""
        intent = self.receipt.expected.intent
        payload = json.loads(canonical)
        raw = canonical.encode("utf-8")
        if (
            type(payload) is not dict
            or output_bytes(payload) != raw
            or output_commitment(raw) != intent.output_commitment
        ):
            raise ValueError("Conflicting export evidence.")
        if intent.release_receipt is not None and (
            set(payload) != {"text"}
            or type(payload["text"]) is not str
            or sha256(payload["text"].encode("utf-8")).hexdigest()
            != intent.release_receipt.expected.request.text_commitment
        ):
            raise ValueError("Payload conflicts with exact reviewed content.")
        return payload


async def load_output(store: SessionStore, session_id: str, record: ExportRecord) -> dict[str, Any]:
    """Return the complete exported output, or refuse; the caller holds read authority."""
    payload = record.payload_json
    if isinstance(payload, str):
        return record.parse_output(payload)
    key = operation_key(record.receipt.expected.intent.request.ref.operation)
    try:
        with read_scope(session_id):
            body = await store.load_external_content(
                "session_operation", operation_content_key(session_id, key), payload
            )
        # The store owns this check; a store that skips it must still not disclose.
        return record.parse_output(payload.require(body))
    except (ExternalContentUnavailable, NotImplementedError, ValueError):
        raise SessionExportUnavailable() from None


class SettlementRecord(ContractValue):
    settlement: SessionExportSettlementReceipt


@dataclass(frozen=True)
class ExportMutation:
    session_id: str
    session_instance_id: str
    expected_root: bytes | None
    desired_root: bytes
    records: tuple[tuple[str, bytes], ...]
    source_indices: tuple[int, ...] = ()
    source_commitment: str | None = None
    events: tuple[bytes, ...] = ()
    contents: tuple[tuple[str, str], ...] = ()


_MUTATION: ContextVar[ExportMutation | None] = ContextVar("session_export_mutation", default=None)
_READ: ContextVar[str | None] = ContextVar("session_export_read", default=None)


@contextmanager
def mutation_scope(mutation: ExportMutation) -> Iterator[None]:
    token = _MUTATION.set(mutation)
    try:
        yield
    finally:
        _MUTATION.reset(token)


@contextmanager
def read_scope(session_id: str) -> Iterator[None]:
    token = _READ.set(session_id)
    try:
        yield
    finally:
        _READ.reset(token)


def require_operation_key_access(key: str, *, read: bool) -> None:
    if not key.startswith(OPERATION_PREFIX):
        return
    mutation = _MUTATION.get()
    if read and _READ.get() is not None:
        return
    if mutation is None or key not in dict(mutation.records):
        raise SessionExportConflict()


def require_operation_record_owner(key: str, record: object) -> None:
    if not key.startswith(OPERATION_PREFIX):
        return
    require_operation_key_access(key, read=False)
    mutation = _MUTATION.get()
    assert mutation is not None
    if dict(mutation.records)[key] != encoded(record):
        raise SessionExportConflict()


def checkpoint_visible(*, session_id: str) -> bool:
    mutation = _MUTATION.get()
    return _READ.get() == session_id or (mutation is not None and mutation.session_id == session_id)


def require_event_publication(event: Event) -> None:
    from cayu.events import EventType, validate_session_export_event

    if event.type not in {
        EventType.SESSION_EXPORT_PUBLISHED,
        EventType.SESSION_EXPORT_RELEASED,
        EventType.SESSION_EXPORT_RETIRED,
    }:
        return
    validate_session_export_event(event)
    if event._trusted_export_history == encoded(event.model_dump(mode="json", warnings=False)):
        return
    mutation = _MUTATION.get()
    if (
        mutation is None
        or event.session_id != mutation.session_id
        or encoded(event.model_dump(mode="json")) not in mutation.events
    ):
        raise SessionExportConflict()


def restore_export_history_event(event: Event) -> Event:
    """Qualify exact history only at the trusted JSONL import boundary."""
    from cayu.events import EventType, copy_event, validate_session_export_event

    if event.type not in {
        EventType.SESSION_EXPORT_PUBLISHED,
        EventType.SESSION_EXPORT_RELEASED,
        EventType.SESSION_EXPORT_RETIRED,
    }:
        return event
    validate_session_export_event(event)
    copied = copy_event(event)
    copied._trusted_export_history = encoded(copied.model_dump(mode="json", warnings=False))
    return copied


def import_history_checkpoint(
    checkpoint: dict[str, Any] | None, *, session: Session
) -> dict[str, Any] | None:
    """History restore cannot transfer a source-owned export namespace.

    JSONL does not carry its private operation records. Refuse unresolved
    obligations rather than copying an unusable root or silently releasing them.
    Settled history keeps its events, but acquires no payload/replay authority.
    """
    if checkpoint is None or ROOT_KEY not in checkpoint:
        return checkpoint
    root = ExportRoot.model_validate(checkpoint[ROOT_KEY])
    if (
        root.namespace.session_id != session.id
        or root.namespace.session_instance_id != session.instance_id
        or root.pending_count != 0
        or root.admission_count != 0
    ):
        raise SessionExportConflict()
    return {key: value for key, value in checkpoint.items() if key != ROOT_KEY}


def project_checkpoint_root(
    current: Mapping[str, Any] | None,
    replacement: Mapping[str, Any],
    *,
    session_id: str,
) -> dict[str, Any] | None:
    before = None if current is None else current.get(ROOT_KEY)
    after = replacement.get(ROOT_KEY)
    mutation = _MUTATION.get()
    if mutation is not None and mutation.session_id == session_id:
        if (None if before is None else encoded(before)) != mutation.expected_root:
            # Only another export or its cleanup moves this root, never the
            # session's own writes, so the same request can win on a later try.
            raise SessionExportContended()
        if after is None or encoded(after) != mutation.desired_root:
            raise SessionExportConflict()
        return json.loads(mutation.desired_root)
    if after is not None and (before is None or encoded(after) != encoded(before)):
        raise SessionExportConflict()
    if before is None:
        return None
    root = ExportRoot.model_validate(before)
    if root.namespace.session_id != session_id:
        raise SessionExportConflict()
    return root.model_dump(mode="json")


def selected_transcript_indices(*, session_id: str) -> tuple[int, ...]:
    mutation = _MUTATION.get()
    return () if mutation is None or mutation.session_id != session_id else mutation.source_indices


def validate_publication(
    *,
    session: Session,
    current_checkpoint: Mapping[str, Any] | None,
    proposed_checkpoint: Mapping[str, Any],
    operation_records: Mapping[str, Any],
    selected_transcript_rows: tuple[TranscriptRecord, ...],
    events: Sequence[Event],
    operation_contents: Mapping[str, str],
) -> None:
    mutation = _MUTATION.get()
    if mutation is None:
        for key in operation_records:
            require_operation_record_owner(key, operation_records[key])
        return
    if session.id != mutation.session_id or session.instance_id != mutation.session_instance_id:
        raise SessionExportConflict()
    project_checkpoint_root(current_checkpoint, proposed_checkpoint, session_id=session.id)
    if {key: encoded(value) for key, value in operation_records.items()} != dict(mutation.records):
        raise SessionExportConflict()
    if dict(operation_contents) != dict(mutation.contents):
        raise SessionExportConflict()
    if tuple(encoded(event.model_dump(mode="json")) for event in events) != mutation.events:
        raise SessionExportConflict()
    if mutation.source_commitment is not None and (
        tuple(record.index for record in selected_transcript_rows) != mutation.source_indices
        or source_digest(selected_transcript_rows) != mutation.source_commitment
    ):
        raise SessionExportConflict()


def require_erasure_quiescence(
    *,
    session: Session,
    checkpoint: Mapping[str, Any] | None,
    export_records: Mapping[str, dict[str, Any]],
) -> None:
    raw_root = None if checkpoint is None else checkpoint.get(ROOT_KEY)
    owned = {
        key: value for key, value in export_records.items() if key.startswith(OPERATION_PREFIX)
    }
    if raw_root is None:
        if owned:
            raise SessionExportConflict()
        return
    root = ExportRoot.model_validate(raw_root)
    if (
        root.namespace.session_id != session.id
        or root.namespace.session_instance_id != session.instance_id
        or owned.get(NAMESPACE_KEY) != root.namespace.model_dump(mode="json")
    ):
        raise SessionExportConflict()
    records = [
        ExportRecord.model_validate(raw)
        for key, raw in owned.items()
        if key != NAMESPACE_KEY and "receipt" in raw
    ]
    settlements = {
        key: SettlementRecord.model_validate(raw).settlement
        for key, raw in owned.items()
        if key != NAMESPACE_KEY and "settlement" in raw and "receipt" not in raw
    }
    preparations = [
        ExportPreparation.model_validate(raw)
        for key, raw in owned.items()
        if key != NAMESPACE_KEY and "admission" in raw and "receipt" not in raw
    ]
    exclusions = [
        ExportFutureExclusion.model_validate(raw)
        for key, raw in owned.items()
        if raw.get("mode") == "producer_export_exclusion"
    ]
    if len(records) + len(settlements) + len(preparations) + len(exclusions) + 1 != len(owned):
        raise SessionExportConflict()
    if (
        len(records) + len(preparations) != root.export_count
        or len(exclusions) != root.producer_exclusion_count
        or sum(record.reserved_bytes for record in exclusions) != root.producer_exclusion_bytes
        or any(
            record.request.ref.session_id != session.id
            or record.request.ref.session_instance_id != session.instance_id
            or owned.get(operation_key(record.request.ref.operation))
            != record.model_dump(mode="json")
            for record in exclusions
        )
        or sum(record.state == "pending" for record in records)
        + sum(record.state == "prepared" for record in preparations)
        != root.pending_count
        or sum(record.reserved_bytes for record in (*records, *preparations)) != root.retained_bytes
        or sum(
            record.admission is not None and not record.admission.settled
            for record in (*records, *preparations)
        )
        != root.admission_count
        or any((record.state == "pending") != (record.settlement is None) for record in records)
        or len(settlements) != sum(record.settlement is not None for record in records)
        or any(
            record.settlement is not None
            and settlements.get(operation_key(record.settlement.request.operation))
            != record.settlement
            for record in records
        )
    ):
        raise SessionExportConflict()
    if root.pending_count or root.admission_count:
        raise SessionExportConflict()
