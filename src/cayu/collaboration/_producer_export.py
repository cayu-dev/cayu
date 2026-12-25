"""Explicit per-destination servicing through the registered session-export owner."""

from hashlib import sha256

from cayu.collaboration._contracts import (
    CollaborationConflict,
    ExactConflict,
    ExactMatch,
    ExactNotFound,
    ExactUnavailable,
    OperationRef,
    OwnerRef,
)
from cayu.collaboration._preparation import contract_bytes, prepare_contract, require_exact_contract
from cayu.collaboration._producer_completion import retain_producer_completion
from cayu.collaboration._producer_contracts import ProducerOutputRegistration
from cayu.collaboration._producer_export_store import (
    acknowledge_export,
    exportable_siblings,
    prepare_export,
    read_export,
    require_export_interest,
)
from cayu.collaboration._request_coordinator import _initiator, _safe_request_failure
from cayu.collaboration.access import CollaborationAccessDenied
from cayu.collaboration.exports import (
    SessionExportAccessContext,
    SessionExportDenied,
    SessionExportRef,
    SessionExportRequest,
)
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.prepared_admission import CreatedRecipientAdmissionTarget


def _export_caller_key(destination, redactor):
    return (
        "producer:" + sha256(contract_bytes(destination.operation, redactor=redactor)).hexdigest()
    )


async def acknowledge_native_export(app, command, destination, intent, *, context):
    """Acknowledge an export that its native owner has published; never dispatch one.

    Says whether it was published. Like a replay, this needs current readback access.
    """
    try:
        found = await app._session_export_coordinator.lookup(
            intent.request, context=context, finish=True, wait_for_settlement=True
        )
    except SessionExportDenied:
        return False
    if not isinstance(found, ExactMatch):
        return False
    store, initialized = app._participant_coordinator._ready()
    async with store._transaction(initialized.owner.application_scope, write=True) as tx:
        await acknowledge_export(
            store,
            tx,
            initialized,
            command,
            destination,
            intent,
            found.receipt,
            redactor=app._secret_redactor,
        )
    return True


async def export_producer_output(
    app, command, destination_operation, *, context, wait_for_settlement=False
):
    """Do not dispatch production, elect an answer, append, expose or release pins."""
    coordinator = app._request_coordinator
    redactor = app._secret_redactor
    command = prepare_contract(ProducerOutputRegistration, command, redactor=redactor)
    destination_operation = prepare_contract(OperationRef, destination_operation, redactor=redactor)
    context = prepare_contract(SessionExportAccessContext, context, redactor=redactor)
    destination = next(
        (item for item in command.destinations if item.operation == destination_operation), None
    )
    prepared = command.admission.prepared
    assert prepared is not None and isinstance(prepared.target, CreatedRecipientAdmissionTarget)
    target = prepared.target
    if (
        destination is None
        or context.mandate is None
        or context.mandate.participant != prepared.recipient
        or context.mandate.mandate != destination.mandate
    ):
        raise CollaborationAccessDenied("Producer export requires its exact destination authority.")
    require_exact_contract(
        command.initiator.model_copy(update={"mandate": destination.mandate}),
        _initiator(context.mandate),
        redactor=redactor,
    )
    initiator = _initiator(context.mandate)
    exports = app._session_export_coordinator
    exports.ready()
    if exports.mandate_ref != coordinator._resolver_ref:
        raise CollaborationAccessDenied("Producer export resolver registration conflicts.")
    store, initialized = app._participant_coordinator._ready()

    async def dispatch(intent):
        from cayu.collaboration._producer_output_failure import retain_output_failure

        if await retain_output_failure(app, command, destination, intent) is not None:
            # The export owner checks current authority before it repeats its
            # retained reason, so ask it instead of answering from this record.
            await exports.export(
                intent.request, context=context, wait_for_settlement=wait_for_settlement
            )
            raise SessionExportDenied()
        # Only the publication counts as evidence here, and nothing visits it again after
        # the source has it. So its admission must be settled first.
        found = await exports.lookup(
            intent.request, context=context, finish=True, wait_for_settlement=wait_for_settlement
        )
        if isinstance(found, ExactMatch):
            return found.receipt
        if isinstance(found, ExactConflict):
            raise CollaborationConflict("Producer export conflicts with its native owner.")
        if not isinstance(found, (ExactNotFound, ExactUnavailable)):
            raise CollaborationUnavailable("Producer export readback is not qualified.")
        if intent.state == "published":
            raise CollaborationUnavailable("Acknowledged producer export is unavailable.")

        async def require_interest():
            async with store._transaction(initialized.owner.application_scope, write=False) as tx:
                await require_export_interest(
                    store, tx, initialized, command, destination, intent, redactor=redactor
                )

        await require_interest()

        async def owed_exports():
            async with store._transaction(initialized.owner.application_scope, write=False) as tx:
                siblings = await exportable_siblings(
                    store, tx, initialized, command, destination, redactor=redactor
                )
            return tuple(
                intent.request.ref.operation.model_copy(
                    update={"caller_key": _export_caller_key(item, redactor)}
                )
                for item in siblings
            )

        try:
            return await exports.export(
                intent.request,
                context=context,
                wait_for_settlement=wait_for_settlement,
                # Launch qualified one reservation per destination. A long answer must
                # not spend another destination's, which could then neither be
                # published nor be refused with retained evidence.
                owed_exports=owed_exports,
                # This call can wait past an exclusion or a deadline, after which others
                # may have used its room. So its native admission checks again.
                require_admissible=require_interest,
            )
        except Exception:
            await retain_output_failure(app, command, destination, intent)
            raise

    async def export():
        completion = await retain_producer_completion(
            app, command, wait_for_settlement=wait_for_settlement
        )
        if completion.output.disposition != "answer":
            raise CollaborationUnavailable("Producer output requires failure election, not export.")
        async with store._transaction(initialized.owner.application_scope, write=False) as tx:
            retained = await read_export(tx, command, destination, redactor=redactor)
        if retained is not None:
            # An acknowledged or uncertain export has a frozen namespace/key.
            # Replay does not require namespace initialization or a new projector.
            receipt = await dispatch(retained)
            async with store._transaction(initialized.owner.application_scope, write=True) as tx:
                return await acknowledge_export(
                    store,
                    tx,
                    initialized,
                    command,
                    destination,
                    retained,
                    receipt,
                    redactor=redactor,
                )
        namespace = await exports.initialize(
            target.session_id, context=context, wait_for_settlement=wait_for_settlement
        )
        request = SessionExportRequest(
            ref=SessionExportRef(
                session_id=target.session_id,
                session_instance_id=target.session_instance_id,
                operation=OperationRef(
                    application_scope=namespace.owner.application_scope,
                    namespace_incarnation=namespace.namespace_incarnation,
                    generation=namespace.generation,
                    caller_key=_export_caller_key(destination, redactor),
                ),
            ),
            source_indices=completion.output.source_indices,
            source_selection="assistant_visible_text_v1",
            audience=OwnerRef(
                application_scope=destination.recipient.owner.application_scope,
                owner_id=destination.recipient.participant_id,
                incarnation=destination.recipient.incarnation,
            ),
            projector=destination.projector,
            policy=destination.disclosure_policy,
        )
        async with store._transaction(initialized.owner.application_scope, write=True) as tx:
            intent = await prepare_export(
                store,
                tx,
                initialized,
                command,
                destination,
                request,
                initiator,
                redactor=redactor,
            )
        # The export owner revalidates current policy and mandate, pins source and
        # resolves lost ACK under this exact request. No collaboration lock is held.
        receipt = await dispatch(intent)
        async with store._transaction(initialized.owner.application_scope, write=True) as tx:
            return await acknowledge_export(
                store, tx, initialized, command, destination, intent, receipt, redactor=redactor
            )

    async def owned():
        return await coordinator._dependency(export)

    return await coordinator._observe(
        coordinator._owners.run(
            owned,
            key=("producer_export", object()),
            expectation=contract_bytes(command, redactor=redactor)
            + contract_bytes(destination_operation, redactor=redactor)
            + contract_bytes(context, redactor=redactor),
            redactor=redactor,
            failure_snapshot=lambda error: _safe_request_failure(error, redactor),
            wait_for_settlement=wait_for_settlement,
        )
    )
