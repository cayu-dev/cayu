"""A refused turn leaves its host slot once its effect can never happen."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from tests.core import producer_export_scenario as producers
from tests.core import test_prepared_admission_public as preparations
from tests.core.producer_export_scenario import completed_export_scenario
from tests.core.test_participant_identity import CONTEXT, registration
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_output_broadcast import (
    completed_broadcast,
    exclude_destination,
    reach_deadline,
    retained_export,
    set_clock,
)

from cayu.budgets import InMemoryBudgetLedger
from cayu.collaboration import (
    CollaborationHost,
    HostOwnershipLimits,
    HostProducerDisclosure,
    HostProducerMaintenance,
    HostProducerMaintenanceRule,
    HostProducerOutputRule,
    HostProducerSource,
    HostRegistration,
    HostRequestMaintenanceSource,
)
from cayu.collaboration import _host_producer_maintenance as maintenance
from cayu.collaboration import _host_producer_reconciliation as reconciliation
from cayu.collaboration import _producer_readback as readback
from cayu.collaboration._contracts import CollaborationConflict, ExactMatch
from cayu.collaboration._producer_export import _export_caller_key
from cayu.collaboration._session_export_store import digest, operation_key, read_scope
from cayu.collaboration.exports import SessionExportCapacityExceeded
from cayu.collaboration.requests import RequestControl

pytestmark = pytest.mark.anyio


async def recovery_for(app, command):
    page = await app.pending_producer_outputs(command.admission.prepared.recipient, context=CONTEXT)
    return next(
        item.recovery for item in page.items if item.recovery.registration == command.operation
    )


async def two_producers(native_stores, monkeypatch):
    """Two short answers, each retained and not exported yet."""
    reg = registration()
    limits = reg.bootstrap.limits.model_copy(
        update={"retained_bytes": 16 * 1024 * 1024, "operations": 512, "events": 1024}
    )
    reg = replace(reg, bootstrap=reg.bootstrap.model_copy(update={"limits": limits}))
    setup = preparations.setup

    async def shared_setup(store):
        return await setup(store, reg=reg)

    monkeypatch.setattr(preparations, "setup", shared_setup)
    ledger = InMemoryBudgetLedger()
    return [
        await completed_export_scenario(
            native_stores, monkeypatch, operation_prefix=f"turn-{number}:", budget_ledger=ledger
        )
        for number in range(2)
    ]


async def inspected(app, recovery):
    found = await app.inspect_producer_output(recovery, context=CONTEXT)
    return found.receipt if isinstance(found, ExactMatch) else None


def one_slot_host(app, participant, *, output_rules=(), rules=(), requests=()):
    return CollaborationHost(
        app,
        HostRegistration(
            limits=HostOwnershipLimits(1, 1, 2, 262144),
            producer_sources=(HostProducerSource(participant, CONTEXT),),
            producer_rules=rules,
            producer_output_rules=output_rules,
            request_maintenance_sources=requests,
            observation_timeout_s=5,
            shutdown_timeout_s=5,
        ),
    )


async def service_until(host, done):
    """Service passes until ``done``; the errors that settled turns reported."""
    errors = []
    async with asyncio.timeout(60):
        while not await done():
            try:
                await host.service_once()
            except Exception as error:
                errors.append(error)
            await asyncio.sleep(0.01)
    return errors


async def close_host(host):
    async with asyncio.timeout(60):
        while True:
            try:
                if not (await host.aclose()).pending:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.01)


def hold_first_export(app, monkeypatch, destination, *, refused_at):
    """Stop this destination's export before one of its two checks that it is still wanted."""
    exports = app._session_export_coordinator
    policy = exports.registration.policy
    key = _export_caller_key(destination, app._secret_redactor)
    lookup, export, acquire = exports.lookup, exports.export, policy.acquire
    waiting, resume = asyncio.Event(), asyncio.Event()
    exporting = False

    async def hold():
        if not waiting.is_set():
            waiting.set()
            await resume.wait()

    async def held_lookup(request, **kwargs):
        found = await lookup(request, **kwargs)
        if refused_at == "first check" and request.ref.operation.caller_key == key:
            await hold()
        return found

    async def tracked_export(request, **kwargs):
        nonlocal exporting
        exporting = request.ref.operation.caller_key == key
        return await export(request, **kwargs)

    @asynccontextmanager
    async def held_policy(context, **kwargs):
        if exporting:
            await hold()
        async with acquire(context, **kwargs) as authorization:
            yield authorization

    monkeypatch.setattr(exports, "lookup", held_lookup)
    monkeypatch.setattr(exports, "export", tracked_export)
    monkeypatch.setattr(policy, "acquire", held_policy)
    return waiting, resume


async def end_interest(values, monkeypatch, ending):
    app, resolver, admission, _, _, initialized, command, _ = values
    if ending == "expired":
        reach_deadline(monkeypatch, command.destinations[0])
    elif ending == "excluded":
        await exclude_destination(app, command, command.destinations[0])
    else:
        snapshot = await app.inspect_collaboration_request(
            admission.expected, context=resolver.sender.context
        )
        await app.control_collaboration_request(
            RequestControl(
                operation=initialized.operation("cancel-held-export"),
                expected=admission.expected,
                expected_revision=snapshot.revision,
                kind="cancel",
            ),
            context=resolver.sender.context,
        )


async def answer(app, command, destination, access):
    """Elect the exported answer, and admit its delivery."""
    await app.publish_producer_outcome(command, destination=destination.operation, context=access)
    await admit_delivery(app, command, destination, access)


async def admit_delivery(app, command, destination, access):
    exported = await retained_export(app, command, destination)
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


async def native_record(app, intent):
    with read_scope(intent.request.ref.session_id):
        return await app.session_store.load_session_operation(
            intent.request.ref.session_id, operation_key(intent.request.ref.operation)
        )


@pytest.mark.parametrize("ending", ["cancelled", "excluded", "expired"])
@pytest.mark.parametrize("refused_at", ["first check", "admission"])
@pytest.mark.parametrize("lost", [None, "exclusion", "native fence"])
async def test_refused_export_turn_frees_the_only_slot(
    native_stores, monkeypatch, ending, refused_at, lost
):
    """``lost`` is the write at which the first host stops, and another one takes over."""
    (values, access), (other, _) = await two_producers(native_stores, monkeypatch)
    app, command, other_command = values[0], values[6], other[6]
    destination, other_destination = command.destinations[0], other_command.destinations[0]
    recovery, other_recovery = [await recovery_for(app, item) for item in (command, other_command)]
    participant = command.admission.prepared.recipient
    export_rule = HostProducerMaintenanceRule(
        HostProducerMaintenance(
            recovery=recovery, action="export", destination=destination.operation
        ),
        CONTEXT,
        access,
    )
    output_rule = HostProducerOutputRule(
        recovery, CONTEXT, access, (HostProducerDisclosure(destination.operation, access),)
    )
    other_rule = HostProducerMaintenanceRule(
        HostProducerMaintenance(
            recovery=other_recovery, action="exclude", destination=other_destination.operation
        ),
        CONTEXT,
    )

    async def other_served():
        snapshot = await inspected(app, other_recovery)
        return snapshot is not None and snapshot.destinations[0].delivery == "excluded"

    waiting, resume = hold_first_export(app, monkeypatch, destination, refused_at=refused_at)
    first = one_slot_host(app, participant, output_rules=(output_rule,))

    async def held():
        return waiting.is_set()

    with monkeypatch.context() as stopped:
        reached = asyncio.Event()
        if lost is not None:
            name = {
                "exclusion": "reconcile_producer_delivery",
                "native fence": "retire_unneeded_producer_export",
            }[lost]

            async def stop(*args, **kwargs):
                reached.set()
                raise ConnectionError("the first host stopped")

            stopped.setattr(reconciliation, name, stop)
        try:
            assert not await service_until(first, held)
            await end_interest(values, monkeypatch, ending)
        finally:
            resume.set()
        if lost is not None:

            async def write_reached():
                return reached.is_set()

            await service_until(first, write_reached)
            # The refusal alone, without a final record, never frees the turn.
            assert first.inspect().pending
            # The next host reads what is still owed, not an error.
            snapshot = await inspected(app, recovery)
            assert snapshot is not None and snapshot.destinations[0].export_cleanup is None

    host = first
    if lost is None:

        async def settled():
            return not first._owned.pending

        errors = await service_until(first, settled)
        assert any(isinstance(error, CollaborationConflict) for error in errors), errors
        intent = await retained_export(app, command, destination)
        assert intent.state == "prepared"
        assert (await native_record(app, intent))["mode"] == "producer_export_exclusion"
        await close_host(first)
    # A host keeps its rules, so this one also repeats the refused export.
    host = one_slot_host(app, participant, rules=(export_rule, other_rule))
    await service_until(host, other_served)
    await close_host(host)

    # Nothing can publish it now, whoever still holds the original request.
    intent = await retained_export(app, command, destination)
    exports = app._session_export_coordinator
    with pytest.raises(Exception):
        await exports.export(intent.request, context=access)
    assert (await native_record(app, intent))["mode"] == "producer_export_exclusion"
    if lost is not None:
        await close_host(first)


@pytest.mark.parametrize("ending", ["excluded", "expired"])
async def test_refused_delivery_turn_frees_the_only_slot(native_stores, monkeypatch, ending):
    values, access = await completed_export_scenario(native_stores, monkeypatch)
    app, command = values[0], values[6]
    destination = command.destinations[0]
    await app.export_producer_output(command, destination.operation, context=access)
    await app.publish_producer_outcome(command, destination=destination.operation, context=access)
    await end_interest(values, monkeypatch, ending)
    recovery = await recovery_for(app, command)
    host = one_slot_host(
        app,
        command.admission.prepared.recipient,
        rules=(
            HostProducerMaintenanceRule(
                HostProducerMaintenance(
                    recovery=recovery, action="deliver", destination=destination.operation
                ),
                CONTEXT,
                access,
            ),
        ),
    )

    deliver, refusals = maintenance.deliver_producer_output, []

    async def refused_delivery(*args, **kwargs):
        try:
            return await deliver(*args, **kwargs)
        except CollaborationConflict as error:
            refusals.append(error)
            raise

    monkeypatch.setattr(maintenance, "deliver_producer_output", refused_delivery)

    async def settled():
        return refusals and not host._owned.pending

    await service_until(host, settled)
    await close_host(host)
    snapshot = await inspected(app, recovery)
    assert snapshot.destinations[0].delivery == "excluded"


def hold_first_election(monkeypatch):
    """Stop the first election before it reads the clock, and record every one."""
    publish = maintenance.publish_producer_outcome
    chosen, resume = [], asyncio.Event()

    async def held(*args, destination_operation, **kwargs):
        chosen.append(destination_operation)
        if len(chosen) == 1:
            await resume.wait()
        return await publish(*args, destination_operation=destination_operation, **kwargs)

    monkeypatch.setattr(maintenance, "publish_producer_outcome", held)

    async def waiting():
        return bool(chosen)

    return chosen, waiting, resume


async def test_expired_election_frees_the_only_slot_for_the_request_expiry(
    native_stores, monkeypatch
):
    build = producers.output_scenario

    async def earlier_deadline(*args, **kwargs):
        """The destination's deadline comes 30 s before the request's own expiry."""
        values = list(await build(*args, **kwargs))
        item = values[6].destinations[0]
        attempt = item.attempt.model_copy(
            update={"deadline_at_ms": item.attempt.deadline_at_ms - 30_000}
        )
        values[6] = values[6].model_copy(
            update={"destinations": (item.model_copy(update={"attempt": attempt}),)}
        )
        return tuple(values)

    monkeypatch.setattr(producers, "output_scenario", earlier_deadline)
    (values, access), (other, _) = await two_producers(native_stores, monkeypatch)
    app, resolver, admission, _, _, _, command, _ = values
    destination, other_command = command.destinations[0], other[6]
    await app.export_producer_output(command, destination.operation, context=access)
    recovery, other_recovery = [await recovery_for(app, item) for item in (command, other_command)]
    chosen, waiting, resume = hold_first_election(monkeypatch)
    host = one_slot_host(
        app,
        command.admission.prepared.recipient,
        output_rules=(
            HostProducerOutputRule(
                recovery, CONTEXT, access, (HostProducerDisclosure(destination.operation, access),)
            ),
        ),
        rules=(
            HostProducerMaintenanceRule(
                HostProducerMaintenance(
                    recovery=other_recovery,
                    action="exclude",
                    destination=other_command.destinations[0].operation,
                ),
                CONTEXT,
            ),
        ),
        requests=(HostRequestMaintenanceSource(resolver.sender.context),),
    )

    async def request_state():
        request = await app.inspect_collaboration_request(
            admission.expected, context=resolver.sender.context
        )
        return request.state

    async def other_served():
        snapshot = await inspected(app, other_recovery)
        return snapshot is not None and snapshot.destinations[0].delivery == "excluded"

    async def expired():
        return await request_state() == "expired"

    try:
        await service_until(host, waiting)
        reach_deadline(monkeypatch, destination)
    finally:
        resume.set()
    errors = await service_until(host, other_served)
    assert any(isinstance(error, CollaborationConflict) for error in errors), errors
    for _ in range(5):
        await host.service_once()
    assert chosen == [destination.operation]
    assert await request_state() == "open"
    set_clock(monkeypatch, admission.expected.intent.selection.expires_at_ms + 1)
    await service_until(host, expired)
    await close_host(host)
    assert chosen == [destination.operation]


async def test_expired_election_leaves_the_answer_to_the_next_destination(
    native_stores, monkeypatch
):
    """The session may have one pending export, so the first one has to be cleared."""
    app, _, _, _, command, _, _, access = await completed_broadcast(
        native_stores, monkeypatch, answer="retained answer", earliest_first=True, max_pending=1
    )
    first, second = command.destinations
    await app.export_producer_output(command, first.operation, context=access)
    recovery = await recovery_for(app, command)
    chosen, waiting, resume = hold_first_election(monkeypatch)
    host = one_slot_host(
        app,
        command.admission.prepared.recipient,
        output_rules=(
            HostProducerOutputRule(
                recovery,
                CONTEXT,
                access,
                tuple(HostProducerDisclosure(item.operation, access) for item in (first, second)),
            ),
        ),
    )

    async def second_exported():
        return (await inspected(app, recovery)).destinations[1].export == "published"

    async def answered():
        return (await inspected(app, recovery)).request_state == "answered"

    try:
        await service_until(host, waiting)
        reach_deadline(monkeypatch, first)
    finally:
        resume.set()
    await service_until(host, second_exported)
    await service_until(host, answered)
    assert chosen == [first.operation, second.operation]
    assert (await inspected(app, recovery)).answer_destination == second.operation
    await close_host(host)


async def test_export_without_room_leaves_the_slot_to_the_turn_that_makes_room(
    native_stores, monkeypatch
):
    app, _, _, _, command, _, _, access = await completed_broadcast(
        native_stores, monkeypatch, answer="retained answer", max_pending=1
    )
    first, second = command.destinations
    await app.export_producer_output(command, first.operation, context=access)
    await exclude_destination(app, command, first)
    recovery = await recovery_for(app, command)

    def rule(action, destination, disclosure=None):
        return HostProducerMaintenanceRule(
            HostProducerMaintenance(
                recovery=recovery, action=action, destination=destination.operation
            ),
            CONTEXT,
            disclosure,
        )

    host = one_slot_host(
        app,
        command.admission.prepared.recipient,
        rules=(rule("export", second, access), rule("retire", first)),
    )

    async def second_exported():
        return (await inspected(app, recovery)).destinations[1].export == "published"

    errors = await service_until(host, second_exported)
    assert any(isinstance(error, SessionExportCapacityExceeded) for error in errors), errors
    await close_host(host)


async def test_release_that_never_reached_its_owner_is_not_started_after_close(
    native_stores, monkeypatch
):
    values, access = await completed_export_scenario(native_stores, monkeypatch)
    app, resolver, command = values[0], values[1], values[6]
    destination = command.destinations[0]
    await app.export_producer_output(command, destination.operation, context=access)
    await answer(app, command, destination, access)
    await app.deliver_producer_output(command, destination.operation, context=access)
    allow_release(resolver)
    recovery = await recovery_for(app, command)
    receiver = app._request_coordinator._registration.receiving_owner
    exports = app._session_export_coordinator
    read, settle = receiver._read_producer_export_settlement, exports.settle
    reading, closing, settled = asyncio.Event(), asyncio.Event(), []

    async def lost_read(*args, **kwargs):
        if not reading.is_set():
            reading.set()
            await closing.wait()
            raise ConnectionError("read lost")
        return await read(*args, **kwargs)

    async def tracked_settle(*args, **kwargs):
        settled.append(True)
        return await settle(*args, **kwargs)

    monkeypatch.setattr(receiver, "_read_producer_export_settlement", lost_read)
    monkeypatch.setattr(exports, "settle", tracked_settle)
    host = one_slot_host(
        app,
        command.admission.prepared.recipient,
        rules=(
            HostProducerMaintenanceRule(
                HostProducerMaintenance(
                    recovery=recovery, action="release_export", destination=destination.operation
                ),
                CONTEXT,
                access,
            ),
        ),
    )

    async def is_reading():
        return reading.is_set()

    await service_until(host, is_reading)
    host._owned.request_close()
    closing.set()
    await close_host(host)
    assert not settled
    assert (await inspected(app, recovery)).destinations[0].export_cleanup is None


@pytest.mark.parametrize("native_stores", ["sqlite"], indirect=True)
async def test_inspection_past_the_deadline_sees_an_election_that_won_in_time(
    native_stores, monkeypatch
):
    """Another process elects the answer after the first read of an inspection's snapshot."""
    values, access = await completed_export_scenario(native_stores, monkeypatch)
    app, command = values[0], values[6]
    destination = command.destinations[0]
    await app.export_producer_output(command, destination.operation, context=access)
    recovery = await recovery_for(app, command)
    participants, other = app._participant_coordinator, native_stores[2]()
    initialized = participants._ready()[1]
    read = readback.read_output_registration
    elected = []

    async def elect_meanwhile(*args, **kwargs):
        if not elected:
            elected.append(True)
            with monkeypatch.context() as other_process:
                other_process.setattr(participants, "_ready", lambda: (other, initialized))
                await app.publish_producer_outcome(
                    command, destination=destination.operation, context=access
                )
            reach_deadline(monkeypatch, destination)
        return await read(*args, **kwargs)

    monkeypatch.setattr(readback, "read_output_registration", elect_meanwhile)
    snapshot = await inspected(app, recovery)
    assert elected
    assert snapshot.request_state == "answered" or not snapshot.destinations[0].election_ended
    snapshot = await inspected(app, recovery)
    assert (snapshot.request_state, snapshot.destinations[0].election_ended) == ("answered", True)
