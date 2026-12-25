"""``CayuApp`` entrances that append, read and exclude peer content between participant sessions."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from cayu._validation import require_durable_clean_nonblank
from cayu.collaboration.access import CollaborationAccessContext, CollaborationAccessDenied
from cayu.collaboration.exports import SessionExportDenied
from cayu.collaboration.peer_content import (
    PeerAppendKey,
    PeerContentAppendAuthorization,
    PeerContentAppendRequest,
    PeerContentConflict,
    PeerContentExposureReceipt,
    PeerContentExposureRequest,
    PeerContentReceipt,
    PeerContentReference,
    PeerContentUnavailable,
)
from cayu.runtime.application_lifecycle import _tracked_entrance
from cayu.sessions._external_content import ExternalContentUnavailable

if TYPE_CHECKING:
    from cayu.applications import CayuApp


class PeerContentEntrances:
    @_tracked_entrance
    async def append_peer_content(
        self: CayuApp,
        request: PeerContentAppendRequest,
        *,
        context: CollaborationAccessContext,
        text: str | None = None,
    ) -> PeerContentReceipt:
        """Append one authenticated peer occurrence to a participant session.

        ``text`` is the exact text that a ``PeerContentReference`` payload names. It is
        kept while the append is pending, so a retry or replay can leave it out.

        The application facade intentionally remains thin: durable append-key
        replay/conflict and target-incarnation fencing belong to SessionStore.
        A collaboration access context is mandatory so ordinary unauthenticated
        callers cannot turn a matching payload into peer authority.
        """
        return await self._append_peer_content(request, context=context, text=text)

    async def _append_peer_content(
        self: CayuApp,
        request: PeerContentAppendRequest,
        *,
        context: CollaborationAccessContext,
        pending_transcript_cursor: int | None = None,
        text: str | None = None,
    ) -> PeerContentReceipt:
        if type(request) is not PeerContentAppendRequest:
            raise TypeError("Peer content append requires a PeerContentAppendRequest.")
        request = PeerContentAppendRequest.model_validate(request)
        if type(context) is not CollaborationAccessContext:
            raise TypeError("Peer content append requires CollaborationAccessContext.")
        _, grant = self._participant_coordinator.authorize_peer_content(context)
        async with self._session_export_coordinator.acquire_peer_append(
            context,
            request=request,
            append_key=request.append_key,
            occurrence=request.occurrence,
        ) as authorization:
            if type(authorization) is not PeerContentAppendAuthorization or (
                authorization.source_export_receipt_id
                != request.occurrence.source_export_receipt_id
                or authorization.producer_receipt_id != request.occurrence.producer_receipt_id
                or authorization.source_session_id != request.occurrence.sender_session_id
                or authorization.source_session_instance_id
                != request.occurrence.sender_session_instance_id
                or authorization.content_sha256 != request.occurrence.payload.content_sha256
                or authorization.audience != request.occurrence.audience
            ):
                raise SessionExportDenied()
            for participant_id, incarnation in (
                (
                    request.occurrence.sender_participant_id,
                    request.occurrence.sender_participant_incarnation,
                ),
                (
                    request.append_key.consumer_id,
                    request.append_key.consumer_participant_incarnation,
                ),
            ):
                await self._participant_coordinator.require_active_peer_participant(
                    participant_id, incarnation, context=context
                )
            if grant.participants is not None:
                allowed = {(ref.participant_id, ref.incarnation) for ref in grant.participants}
                if (
                    request.occurrence.sender_participant_id,
                    request.occurrence.sender_participant_incarnation,
                ) not in allowed or (
                    request.append_key.consumer_id,
                    request.append_key.consumer_participant_incarnation,
                ) not in allowed:
                    raise CollaborationAccessDenied(
                        "Peer participants are outside the authorized scope."
                    )
            if self.session_store.peer_content_version != 1:
                raise RuntimeError("The configured SessionStore cannot append peer content safely.")
            payload = request.occurrence.payload
            if isinstance(payload, PeerContentReference):
                if self.session_store.external_content_version != 1:
                    raise PeerContentUnavailable("The SessionStore cannot store long peer text.")
                if text is None:
                    # Kept text is read only now, under the authority to append it. Without
                    # it the store can still replay or exclude, but not deliver.
                    try:
                        body = await self.session_store.load_external_content(
                            "peer_content", request.operation_key, payload.content
                        )
                        text = json.loads(payload.content.require(body))["text"]
                    except ExternalContentUnavailable:
                        text = None
            if text is not None:
                text = request.occurrence.require_text(text)
            return await self._session_engine.append_peer_content(
                request,
                pending_transcript_cursor=pending_transcript_cursor,
                text=text if isinstance(payload, PeerContentReference) else None,
            )

    @_tracked_entrance
    async def read_peer_content(
        self: CayuApp,
        append_key: PeerAppendKey,
        *,
        context: CollaborationAccessContext,
        expected: PeerContentAppendRequest | None = None,
    ) -> PeerContentReceipt | None:
        """Read only the exact durable peer append receipt."""
        if type(append_key) is not PeerAppendKey:
            raise TypeError("Peer readback requires a PeerAppendKey.")
        append_key = PeerAppendKey.model_validate(append_key)
        if type(context) is not CollaborationAccessContext:
            raise TypeError("Peer content readback requires CollaborationAccessContext.")
        _, grant = self._participant_coordinator.authorize_peer_content(context)
        if grant.participants is not None and (
            append_key.consumer_id,
            append_key.consumer_participant_incarnation,
        ) not in {(ref.participant_id, ref.incarnation) for ref in grant.participants}:
            raise CollaborationAccessDenied("Peer target is outside the authorized scope.")
        if self.session_store.peer_content_version != 1:
            raise RuntimeError("The configured SessionStore cannot read peer content safely.")
        if expected is not None:
            expected = PeerContentAppendRequest.model_validate(expected)
            if expected.append_key != append_key:
                raise PeerContentConflict()
            receipt = await self.session_store.read_peer_content_attempt(expected)
        else:
            receipt = await self.session_store.read_peer_content(append_key)
        if receipt is None:
            return None
        try:
            async with self._session_export_coordinator.acquire_peer_read(
                context, append_key=append_key, receipt=receipt
            ):
                return receipt
        except (SessionExportDenied, PeerContentUnavailable):
            return receipt.model_copy(update={"occurrence": None, "disclosure": "withheld"})

    @_tracked_entrance
    async def service_pending_peer_content(
        self: CayuApp, session_id: str, *, context: CollaborationAccessContext
    ) -> tuple[PeerContentReceipt, ...]:
        """Service durable pending work with fresh authority, without starting a model."""
        if type(context) is not CollaborationAccessContext:
            raise TypeError("Peer servicing requires CollaborationAccessContext.")
        self._participant_coordinator.authorize_peer_content(context)
        session = await self.session_store.load(session_id)
        if session is None:
            raise PeerContentUnavailable()

        cursor = await self.session_store.load_transcript_cursor(session_id)

        async def admit(request, *, pending_transcript_cursor):
            return await self._append_peer_content(
                request, context=context, pending_transcript_cursor=pending_transcript_cursor
            )

        return await self.session_store.retry_pending_peer_content(
            session_id,
            expected_session_instance_id=session.instance_id,
            expected_run_epoch=session.run_epoch,
            expected_transcript_cursor=cursor,
            admit=admit,
        )

    @_tracked_entrance
    async def exclude_peer_content(
        self: CayuApp,
        request: PeerContentAppendRequest,
        *,
        reason: str,
        context: CollaborationAccessContext,
    ) -> PeerContentReceipt:
        """Record a definitive, authenticated non-delivery outcome."""
        reason = require_durable_clean_nonblank(reason, "reason")
        if type(request) is not PeerContentAppendRequest:
            raise TypeError("Peer content exclusion requires a PeerContentAppendRequest.")
        request = PeerContentAppendRequest.model_validate(request)
        if type(context) is not CollaborationAccessContext:
            raise TypeError("Peer content exclusion requires CollaborationAccessContext.")
        _, grant = self._participant_coordinator.authorize_peer_content(context)
        if grant.participants is not None:
            allowed = {(ref.participant_id, ref.incarnation) for ref in grant.participants}
            if (
                not {
                    (
                        request.occurrence.sender_participant_id,
                        request.occurrence.sender_participant_incarnation,
                    ),
                    (
                        request.append_key.consumer_id,
                        request.append_key.consumer_participant_incarnation,
                    ),
                }
                <= allowed
            ):
                raise CollaborationAccessDenied(
                    "Peer participants are outside the authorized scope."
                )
        if self.session_store.peer_content_version != 1:
            raise PeerContentUnavailable()
        retained = await self.session_store.read_peer_content_attempt(request)
        if retained is not None:
            async with self._session_export_coordinator.acquire_peer_exclusion(
                context, request=request, receipt=retained, reason=reason
            ):
                result = await self.session_store.exclude_peer_content(request, reason=reason)
                # Cleanup authority is not content-read authority. A concurrent
                # successful append remains truthful, but its payload is withheld.
                if result.occurrence is not None:
                    result = result.model_copy(
                        update={"occurrence": None, "disclosure": "withheld"}
                    )
                return result
        async with self._session_export_coordinator.acquire_peer_append(
            context,
            request=request,
            append_key=request.append_key,
            occurrence=request.occurrence,
        ) as authorization:
            if type(authorization) is not PeerContentAppendAuthorization or (
                authorization.source_export_receipt_id
                != request.occurrence.source_export_receipt_id
                or authorization.producer_receipt_id != request.occurrence.producer_receipt_id
                or authorization.source_session_id != request.occurrence.sender_session_id
                or authorization.source_session_instance_id
                != request.occurrence.sender_session_instance_id
                or authorization.content_sha256 != request.occurrence.payload.content_sha256
                or authorization.audience != request.occurrence.audience
            ):
                raise SessionExportDenied()
            if grant.participants is not None:
                allowed = {(ref.participant_id, ref.incarnation) for ref in grant.participants}
                if (
                    request.occurrence.sender_participant_id,
                    request.occurrence.sender_participant_incarnation,
                ) not in allowed or (
                    request.append_key.consumer_id,
                    request.append_key.consumer_participant_incarnation,
                ) not in allowed:
                    raise CollaborationAccessDenied(
                        "Peer participants are outside the authorized scope."
                    )
            if self.session_store.peer_content_version != 1:
                raise RuntimeError(
                    "The configured SessionStore cannot exclude peer content safely."
                )
            return await self.session_store.exclude_peer_content(request, reason=reason)

    @_tracked_entrance
    async def expose_peer_content(
        self: CayuApp,
        request: PeerContentExposureRequest,
        *,
        context: CollaborationAccessContext,
    ) -> PeerContentExposureReceipt:
        """Reject caller-authored settlement; model-attempt owners settle exposure."""
        if type(request) is not PeerContentExposureRequest:
            raise TypeError("Peer exposure requires a PeerContentExposureRequest.")
        if type(context) is not CollaborationAccessContext:
            raise TypeError("Peer exposure requires CollaborationAccessContext.")
        # Exposure evidence is authoritative only when minted by the model-step
        # owner after provider serialization. Public callers may not forge an
        # exposed receipt by selecting an attempt/provider identity.
        raise PeerContentUnavailable(
            "Peer exposure receipts are recorded only by the runtime owner."
        )
