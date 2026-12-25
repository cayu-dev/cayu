"""Clarification projection under the existing registered session-export owner."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

from cayu.collaboration._contracts import ObjectRef, OwnerRef
from cayu.collaboration._preparation import contract_bytes
from cayu.collaboration._session_export_store import load_output
from cayu.collaboration.clarifications import MAX_CLARIFICATION_TEXT_BYTES, ClarificationSource
from cayu.collaboration.exports import (
    SessionExportAccessContext,
    SessionExportAuthorization,
    SessionExportCapacityExceeded,
    SessionExportConflict,
    SessionExportDenied,
    SessionExportReceipt,
    SessionExportRequest,
    SessionExportUnavailable,
)
from cayu.collaboration.participants import ParticipantRef

if TYPE_CHECKING:
    from cayu.collaboration._session_export_coordinator import SessionExportCoordinator


@dataclass(frozen=True, slots=True)
class ExportedTextProjection:
    """Guard-local projection, not transferable or caller-authored authorization."""

    receipt: SessionExportReceipt
    text: str
    expires_at_ms: int
    authorization: SessionExportAuthorization


@dataclass(frozen=True, slots=True)
class ClarificationSourceProjection(ExportedTextProjection):
    source: ClarificationSource


@asynccontextmanager
async def acquire_exported_text(
    owner: SessionExportCoordinator,
    request: SessionExportRequest,
    *,
    context: SessionExportAccessContext,
    sender: ParticipantRef,
    audience: ParticipantRef,
):
    """Hold fresh source disclosure until the receiving owner finishes use.

    This does not register a new export or invoke a projector. The registered
    export owner reconstructs an existing content-bound publication and checks
    current policy/mandate authority. Callers must additionally check this
    guard's expiry with their mutation owner's authoritative transaction clock.
    """
    owner.ready(access="readback")
    request = owner.prepare(SessionExportRequest, request)
    context = owner.prepare(SessionExportAccessContext, context)
    sender = owner.prepare(ParticipantRef, sender)
    audience = owner.prepare(ParticipantRef, audience)
    if request.audience != OwnerRef(
        application_scope=audience.owner.application_scope,
        owner_id=audience.participant_id,
        incarnation=audience.incarnation,
    ):
        raise SessionExportDenied()
    async with (
        owner.acquire(
            context,
            session_id=request.ref.session_id,
            session_instance_id=request.ref.session_instance_id,
            actions=("readback", "expose"),
            audience=request.audience,
            request=request,
        ) as raw,
        AsyncExitStack() as release_guard,
    ):
        authorization = owner.auth(raw, context)
        session = await owner.session(request.ref.session_id, request.ref.session_instance_id)
        binding = await owner.store.load_participant_session_binding(session.id)
        creation = await owner.store.load_participant_session_creation_receipt(session.id)
        if (
            binding is None
            or binding.session_id != session.id
            or binding.session_instance_id != session.instance_id
            or binding.participant != sender
            or creation is None
            or creation.binding != binding
        ):
            raise SessionExportDenied()
        record = await owner.record(session, request, context, authorization, replay=False)
        if record is None or record.state == "retired":
            raise SessionExportUnavailable()
        output = owner.output(await load_output(owner.store, session.id, record))
        deadlines = [authorization.expires_at_ms]
        if authorization.mandate is not None:
            deadlines.extend(
                (
                    authorization.mandate.principal.expires_at_ms,
                    *(entry.expires_at_ms for entry in authorization.mandate.chain.entries),
                )
            )
        if request.mode == "reviewed_prose":
            released, release = await owner.released_output(
                request, record.receipt.expected.intent.source_commitment, release_guard
            )
            if released != output or release != record.receipt.expected.intent.release_receipt:
                raise SessionExportConflict()
            await owner.check_current_time(session, authorization, release)
            deadlines.append(release.expires_at_ms)
        if set(output) != {"text"} or type(output["text"]) is not str or not output["text"]:
            raise SessionExportDenied()
        await owner.check_current_time(session, authorization)
        yield ExportedTextProjection(
            receipt=record.receipt,
            text=output["text"],
            expires_at_ms=min(deadlines),
            authorization=authorization,
        )


@asynccontextmanager
async def acquire_clarification_source(
    owner: SessionExportCoordinator,
    request: SessionExportRequest,
    *,
    context: SessionExportAccessContext,
    sender: ParticipantRef,
    audience: ParticipantRef,
    expected: ClarificationSource | None = None,
):
    """Name exported text as one clarification's source, within that contract's limit."""
    if expected is not None:
        expected = owner.prepare(ClarificationSource, expected)
    async with acquire_exported_text(
        owner, request, context=context, sender=sender, audience=audience
    ) as exported:
        receipt = exported.receipt
        request = receipt.expected.intent.request
        encoded = exported.text.encode("utf-8")
        if len(encoded) > MAX_CLARIFICATION_TEXT_BYTES:
            raise SessionExportCapacityExceeded("projection_too_large")
        source = owner.prepare(
            ClarificationSource,
            {
                "export": request.ref,
                "export_receipt_sha256": sha256(
                    contract_bytes(receipt, redactor=owner.redactor)
                ).hexdigest(),
                "producer": ObjectRef(
                    owner=receipt.expected.source,
                    kind="session_export",
                    object_id=receipt.event_id,
                    incarnation=request.ref.session_instance_id,
                    revision=1,
                ),
                "content_sha256": sha256(encoded).hexdigest(),
                "content_bytes": len(encoded),
                "selection": request.source_selection,
                "projector": request.projector,
                "policy": request.policy,
                "audience": ObjectRef(
                    owner=audience.owner,
                    kind="participant",
                    object_id=audience.participant_id,
                    incarnation=audience.incarnation,
                ),
            },
        )
        if expected is not None and expected != source:
            raise SessionExportConflict()
        yield ClarificationSourceProjection(
            receipt=receipt,
            text=exported.text,
            expires_at_ms=exported.expires_at_ms,
            authorization=exported.authorization,
            source=source,
        )
