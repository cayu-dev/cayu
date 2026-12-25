"""Positive native evidence for a failed maintenance turn, never blind retry."""

from cayu.collaboration._contracts import ExactMatch
from cayu.collaboration._preparation import prepare_contract, require_exact_contract
from cayu.collaboration._producer_delivery_recovery import (
    ProducerDeliveryRecovery,
    reconcile_producer_delivery,
)
from cayu.collaboration._producer_delivery_store import read_delivery
from cayu.collaboration._producer_export import acknowledge_native_export
from cayu.collaboration._producer_export_cleanup import retire_unneeded_producer_export
from cayu.collaboration._producer_export_store import export_interest_ended, read_export
from cayu.collaboration._producer_inspection import (
    ProducerOutputInspection,
    inspect_producer_output,
)
from cayu.collaboration._producer_output_failure import retain_output_failure
from cayu.collaboration._producer_readback import lookup_producer_registration


async def reconcile_maintenance(app, intent, *, context, disclosure_context=None):
    """Read the original registered effect; do not dispatch a replacement.

    A retained native outcome permits releasing this local turn only. It does
    not settle the producer, authorize new disclosure, or clear another owner's
    pending work. Missing/conflicting/unavailable evidence stays fenced.

    An export or delivery turn can fail with no outcome at the source: it was refused, or
    the outcome is still only with the owner that decided it. Then this brings the outcome
    to the source, and reads that.
    """
    settled = await _read_settled(app, intent, context=context)
    if (
        settled is None
        and intent.action in ("export", "deliver")
        and await _retain_outcome(
            app, intent, context=context, disclosure_context=disclosure_context
        )
    ):
        settled = await _read_settled(app, intent, context=context)
    return settled


async def _retain_outcome(app, intent, *, context, disclosure_context):
    """Bring a final outcome of this export or delivery to the source, if there is one.

    An outcome that its owner has committed counts at any time. Without one, a failure
    proves nothing while its cause may pass. Only once the source's records and clock show
    that nothing can start any more is the owner that would admit it asked to exclude it.
    """
    redactor = app._secret_redactor
    found = await lookup_producer_registration(
        app, intent.recovery, context=context, wait_for_settlement=True
    )
    if not isinstance(found, ExactMatch):
        return False
    command = found.receipt
    destination = next(
        (item for item in command.destinations if item.operation == intent.destination), None
    )
    if destination is None:
        return False
    store, initialized = app._participant_coordinator._ready()
    async with store._transaction(initialized.owner.application_scope, write=False) as tx:
        delivery = await read_delivery(tx, command, destination, redactor=redactor)
        exported = await read_export(tx, command, destination, redactor=redactor)
        ended = await export_interest_ended(
            store, tx, initialized, command, destination, redactor=redactor
        )

    if (
        delivery.receipt is not None
        if delivery is not None
        else intent.action == "export"
        and exported is not None
        and (exported.state == "published" or exported.rejection is not None)
    ):
        # The source has the outcome already, so only the read above failed.
        return False

    async def reconcile(*, exclude):
        return await reconcile_producer_delivery(
            app,
            ProducerDeliveryRecovery(
                **intent.recovery.model_dump(), destination=intent.destination
            ),
            context=context,
            exclude=exclude,
            wait_for_settlement=True,
        )

    if delivery is not None:
        # The receiving owner may have appended it and only its answer was lost.
        current = await reconcile(exclude=False)
        if current.state == "pending" and ended:
            current = await reconcile(exclude=True)
        return current.state != "pending"
    if intent.action == "export" and exported is not None:
        if await retain_output_failure(app, command, destination, exported) is not None:
            return True
        if not ended:
            return disclosure_context is not None and await acknowledge_native_export(
                app, command, destination, exported, context=disclosure_context
            )
    if not ended:
        return False
    await reconcile(exclude=True)
    if intent.action == "export" and exported is not None:
        await retire_unneeded_producer_export(
            app, command, intent.destination, context=context, wait_for_settlement=True
        )
    return True


async def _read_settled(app, intent, *, context):
    found = await inspect_producer_output(
        app, intent.recovery, context=context, wait_for_settlement=True
    )
    if not isinstance(found, ExactMatch):
        return None
    snapshot = prepare_contract(
        ProducerOutputInspection, found.receipt, redactor=app._secret_redactor
    )
    require_exact_contract(snapshot.recovery, intent.recovery, redactor=app._secret_redactor)
    destination = next(
        (item for item in snapshot.destinations if item.destination == intent.destination), None
    )
    match intent.action:
        case "retain_completion":
            settled = snapshot.completion is not None
        case "export":
            # Rejection is a durable output-contract failure, not successful
            # export. Subsequent selection must elect failure through its owner.
            # A native exclusion or retirement of this exact export is final too: its
            # owner admits nothing after it.
            settled = snapshot.cleanup_ack is not None or (
                destination is not None
                and (
                    destination.export in ("published", "rejected")
                    or destination.export_cleanup is not None
                )
            )
        case "publish_answer" | "publish_failure":
            # Terminal elections are immutable. A competing terminal outcome
            # excludes this local effect without converting its original error
            # into a successful answer/failure or settling producer cleanup.
            settled = snapshot.request_state in {
                "answered",
                "failed",
                "cancelled",
                "expired",
                "declined",
            }
        case "deliver" | "exclude":
            # Append and exclusion are mutually exclusive native decisions.
            # Either positively settles this turn, even when the other won.
            settled = destination is not None and destination.delivery in {"appended", "excluded"}
        case "retire":
            settled = destination is not None and destination.export_cleanup in (
                "retired",
                "excluded",
            )
        case "release_export":
            settled = destination is not None and destination.export_cleanup == "released"
        case "settle" | "service_disposition":
            settled = snapshot.cleanup_ack is not None
        case _:
            raise ValueError("Unknown producer maintenance effect.")
    return snapshot if settled else None
