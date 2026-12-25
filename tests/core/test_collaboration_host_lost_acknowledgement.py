"""A turn whose write or acknowledgement was lost frees its slot on the final record.

Each case fails one write of an export or delivery turn, together with the reads that
could settle it. The owner then recovers before or after the destination's deadline.
"""

import pytest
from tests.core.test_collaboration_host_refused_export import (
    close_host,
    inspected,
    native_record,
    one_slot_host,
    recovery_for,
    service_until,
    two_producers,
)
from tests.core.test_participant_identity import CONTEXT
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_output_broadcast import (
    completed_broadcast,
    exclude_destination,
    reach_deadline,
    retained_export,
)

from cayu.collaboration import (
    HostProducerMaintenance,
    HostProducerMaintenanceRule,
    _host_producer_reconciliation,
    _producer_delivery,
    _producer_export,
)
from cayu.collaboration._session_export_store import ROOT_KEY, digest
from cayu.collaboration.exports import SessionExportSettlementRequest
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.requests import RequestControl

pytestmark = pytest.mark.anyio


class Outage:
    """Calls fail while ``down``; ``commit`` lets the write through first."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.down = True
        self.reached = 0

    def fail(self, owner, name, *, commit=False, when=lambda *args: True):
        original = getattr(owner, name)

        async def failing(*args, **kwargs):
            if not self.down or not when(*args):
                return await original(*args, **kwargs)
            if commit:
                await original(*args, **kwargs)
            self.reached += 1
            raise ConnectionError(f"{name} lost")

        self.monkeypatch.setattr(owner, name, failing)


def break_turn(app, outage, point):
    sessions, exports = app.session_store, app._session_export_coordinator
    if point in ("append", "append acknowledgement", "acceptance"):
        attempted = []
        append = sessions.append_peer_content

        async def attempt(*args, **kwargs):
            attempted.append(True)
            if point == "append" and outage.down:
                outage.reached += 1
                raise ConnectionError("append lost")
            return await append(*args, **kwargs)

        outage.monkeypatch.setattr(sessions, "append_peer_content", attempt)
        if point == "append acknowledgement":
            outage.fail(sessions, "append_peer_content", commit=True)
        # The receiving store fails from the append on, once the source has prepared it.
        for name in ("read_peer_content_attempt", "exclude_peer_content"):
            outage.fail(sessions, name, when=lambda *_: attempted)
    elif point == "acceptance acknowledgement":
        # The call before the append has no receipt to accept yet.
        calls = []
        outage.fail(
            _producer_delivery,
            "reconcile_delivery",
            commit=True,
            when=lambda *args: calls.append(args) or len(calls) == 2,
        )
    elif point == "exclusion acknowledgement":
        outage.fail(sessions, "append_peer_content")
        outage.fail(sessions, "exclude_peer_content", commit=True)
    elif point == "intent":
        outage.fail(_producer_export, "prepare_export")
    elif point == "admission":
        outage.fail(exports, "export")
    elif point == "publication":
        # The namespace and the admission are published before the answer.
        outage.fail(exports, "publish", when=lambda *args: "receipt" in args[4])
    elif point == "publication acknowledgement":
        outage.fail(exports, "export", commit=True)
        outage.fail(_producer_export, "acknowledge_export")
    elif point == "permit settlement":
        # The answer is published, but the participant's admission stays open.
        outage.fail(exports.participants, "settle")
    elif point == "admission acknowledgement":
        outage.fail(
            exports,
            "publish",
            when=lambda *args: "receipt" in args[4] and args[4]["admission"]["settled"],
        )
    elif point == "source acknowledgement":
        outage.fail(_producer_export, "acknowledge_export")
    else:
        assert point == "rejection"
        projector = type(exports.registration.projectors[0])
        outage.monkeypatch.setattr(projector, "validate", lambda *_: False)
        exported, export = [], exports.export

        async def tracked_export(*args, **kwargs):
            exported.append(True)
            return await export(*args, **kwargs)

        outage.monkeypatch.setattr(exports, "export", tracked_export)
        # Both the turn and its recovery read the native rejection through this.
        outage.fail(
            app._request_coordinator._registration.receiving_owner,
            "_read_producer_validation_failure",
            when=lambda *_: exported,
        )
    if point in EXPORTS:
        # The source can't exclude the destination either until it recovers.
        outage.fail(_host_producer_reconciliation, "reconcile_producer_delivery")


# The final record after a recovery before the deadline (None: there is none yet, so the
# turn is held), and after a recovery that comes later.
EXPORTS = {
    "intent": (None, "excluded"),
    "admission": (None, "excluded"),
    "publication": (None, "excluded"),
    "permit settlement": ("published", "retired"),
    "admission acknowledgement": ("published", "retired"),
    "publication acknowledgement": ("published", "retired"),
    "source acknowledgement": ("published", "retired"),
    "rejection": ("rejected", "rejected"),
}
DELIVERIES = {
    "append": (None, "excluded"),
    "append acknowledgement": ("appended", "appended"),
    "acceptance": ("appended", "appended"),
    "acceptance acknowledgement": ("appended", "appended"),
    "exclusion acknowledgement": (None, "excluded"),
}


@pytest.mark.parametrize("recovers", ["before the deadline", "after the deadline"])
@pytest.mark.parametrize(
    ("action", "point"),
    [*(("export", point) for point in EXPORTS), *(("deliver", point) for point in DELIVERIES)],
)
async def test_lost_write_frees_the_only_slot_on_its_final_record(
    native_stores, monkeypatch, action, point, recovers
):
    (values, access), (other, _) = await two_producers(native_stores, monkeypatch)
    app, command, other_command = values[0], values[6], other[6]
    destination = command.destinations[0]
    recovery, other_recovery = [await recovery_for(app, item) for item in (command, other_command)]
    if action == "deliver":
        await app.export_producer_output(command, destination.operation, context=access)
        await answer(app, command, destination, access)
    outage = Outage(monkeypatch)
    break_turn(app, outage, point)

    def rule(selected, chosen, name, disclosure=None):
        return HostProducerMaintenanceRule(
            HostProducerMaintenance(
                recovery=selected, action=name, destination=chosen.destinations[0].operation
            ),
            CONTEXT,
            disclosure,
        )

    host = one_slot_host(
        app,
        command.admission.prepared.recipient,
        rules=(
            rule(recovery, command, action, access),
            rule(other_recovery, other_command, "exclude"),
        ),
    )

    async def final():
        snapshot = await inspected(app, recovery)
        assert snapshot is not None
        item = snapshot.destinations[0]
        if action == "deliver":
            return None if item.delivery == "pending" else item.delivery
        return item.export_cleanup or (None if item.export == "prepared" else item.export)

    async def other_served():
        snapshot = await inspected(app, other_recovery)
        return snapshot is not None and snapshot.destinations[0].delivery == "excluded"

    async def failed():
        return outage.reached and host.inspect().failed

    async def still_held():
        for _ in range(4):
            await service_until(host, passed_once())
            assert host.inspect().pending and not await other_served()
        assert await final() is None

    def passed_once():
        seen = []

        async def once():
            seen.append(True)
            return len(seen) > 1

        return once

    early, late = (EXPORTS if action == "export" else DELIVERIES)[point]
    expected = early or late
    if point == "acceptance acknowledgement":
        # The source already holds the final record, so nothing has to recover.
        await service_until(host, other_served)
    else:
        await service_until(host, failed)
        await still_held()
        if recovers == "after the deadline":
            expected = late
            reach_deadline(monkeypatch, destination)
            if point != "exclusion acknowledgement":
                await still_held()
            outage.down = False
        else:
            if point != "exclusion acknowledgement":
                outage.down = False
            if early is None:
                await still_held()
                reach_deadline(monkeypatch, destination)
        await service_until(host, other_served)
    assert await final() == expected
    outage.down = False
    await close_host(host)
    assert outage.reached
    if expected in ("excluded", "retired") and action == "export" and point != "intent":
        intent = await retained_export(app, command, destination)
        native = await native_record(app, intent)
        assert native.get("mode") == "producer_export_exclusion" or native["state"] == expected
    expired = recovers == "after the deadline" or early is None
    await settle_all(values, access, destination, expired=expired)
    await settle_all(other, None, other_command.destinations[0], expired=False)
    await assert_nothing_left(app, command, destination)


async def answer(app, command, destination, access):
    """Elect the exported answer, and admit its delivery."""
    exported = await retained_export(app, command, destination)
    await app.publish_producer_outcome(command, destination=destination.operation, context=access)
    source = await app.lookup_session_export(exported.request, context=access)
    policy = app._session_export_coordinator.registration.policy
    policy.register_export(
        source.receipt,
        payload_sha256=digest({"text": "retained answer", "artifact_commitments": []}),
        consumer_id=destination.recipient.participant_id,
    )
    policy.allowed_receipts.add(command.operation.caller_key)


def allow_release(resolver):
    resolution = resolver.recipient.resolution
    actions = tuple(dict.fromkeys((*resolution.principal.actions, "release")))
    entries = tuple(
        entry.model_copy(update={"actions": actions}) for entry in resolution.chain.entries
    )
    resolver.recipient.resolution = resolution.model_copy(
        update={
            "principal": resolution.principal.model_copy(update={"actions": actions}),
            "chain": resolution.chain.model_copy(update={"entries": entries}),
        }
    )


async def release(app, command, destination, access):
    exported = await retained_export(app, command, destination)
    operation = exported.request.ref.operation
    await app.settle_session_export(
        SessionExportSettlementRequest(
            request=exported.request,
            mode="release",
            operation=operation.model_copy(
                update={"caller_key": "release:" + destination.operation.caller_key}
            ),
        ),
        context=access,
    )


async def settle_all(values, access, destination, *, expired):
    """Finish a producer the way its state asks for, then settle it."""
    app, resolver, admission, _, _, initialized, command, _ = values
    recovery = await recovery_for(app, command)
    state = await inspected(app, recovery)
    item = state.destinations[0]
    if state.request_state == "open":
        if not expired and item.export == "published":
            await answer(app, command, destination, access)
        elif not expired and item.export == "rejected":
            await app.publish_producer_outcome(command, context=access)
        else:
            request = await app.inspect_collaboration_request(
                admission.expected, context=resolver.sender.context
            )
            await app.control_collaboration_request(
                RequestControl(
                    operation=initialized.operation("close:" + command.operation.caller_key),
                    expected=admission.expected,
                    expected_revision=request.revision,
                    kind="expire" if expired else "cancel",
                ),
                context=resolver.sender.context,
            )
    state = await inspected(app, recovery)
    if state.request_state == "answered" and state.destinations[0].delivery is None:
        await app.deliver_producer_output(command, destination.operation, context=access)
        state = await inspected(app, recovery)
    if state.destinations[0].delivery == "appended":
        allow_release(resolver)
        await release(app, command, destination, access)
    else:
        if state.destinations[0].delivery is None:
            await exclude_destination(app, command, destination)
        await app.retire_producer_export(command, destination.operation, context=CONTEXT)
    await app.settle_producer_output(command, context=CONTEXT)


async def assert_nothing_left(app, command, destination):
    prepared = command.admission.prepared
    target, consumer = prepared.target, destination.attempt.append_key
    root = (await app.session_store.load_checkpoint(target.session_id)).get(ROOT_KEY)
    if root is not None:
        assert (root["admission_count"], root["pending_count"]) == (0, 0)
    for participant in (prepared.recipient, destination.recipient):
        inspection = await app.inspect_participant(participant, context=CONTEXT)
        assert inspection.outstanding_obligations == 0
    assert not await app.session_store.list_pending_peer_content()
    await app.session_store.delete_session(consumer.target_session_id)
    await app.session_store.delete_session(target.session_id)


@pytest.mark.parametrize("recovered_by", ["host", "replay"])
async def test_recovered_publication_leaves_room_for_the_next_destination(
    native_stores, monkeypatch, recovered_by
):
    """One export may be pending. The first one's admission is lost after its publication."""
    app, resolver, _, _, command, _, _, access = await completed_broadcast(
        native_stores, monkeypatch, answer="retained answer", max_pending=1
    )
    first, second = command.destinations
    outage = Outage(monkeypatch)
    outage.fail(app._session_export_coordinator.participants, "settle")
    if recovered_by == "host":
        host = one_slot_host(
            app,
            command.admission.prepared.recipient,
            rules=(
                HostProducerMaintenanceRule(
                    HostProducerMaintenance(
                        recovery=await recovery_for(app, command),
                        action="export",
                        destination=first.operation,
                    ),
                    CONTEXT,
                    access,
                ),
            ),
        )

        async def failed():
            return outage.reached and host.inspect().failed

        async def published():
            return (await retained_export(app, command, first)).state == "published"

        await service_until(host, failed)
        outage.down = False
        await service_until(host, published)
        await close_host(host)
    else:
        with pytest.raises(CollaborationUnavailable):
            await app.export_producer_output(command, first.operation, context=access)
        outage.down = False
        await app.export_producer_output(command, first.operation, context=access)
    await answer(app, command, first, access)
    await app.deliver_producer_output(command, first.operation, context=access)
    allow_release(resolver)
    await release(app, command, first, access)
    exported = await app.export_producer_output(command, second.operation, context=access)
    assert exported.state == "published"
