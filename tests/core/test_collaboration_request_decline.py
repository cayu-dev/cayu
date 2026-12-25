"""A recipient declines a request before anything was admitted for it."""

import asyncio
from contextlib import asynccontextmanager

import pytest
from tests.core.test_collaboration_request_qualification import anchor as anchor_of
from tests.core.test_collaboration_waits import wait_for
from tests.core.test_participant_identity import CONTEXT, app, stores
from tests.core.test_participant_lifecycle import change
from tests.core.test_prepared_admission_public import native_stores
from tests.core.test_request_planning_fresh import scenario as fresh_scenario
from tests.core.test_request_planning_public import complete_plan, scenario

from cayu.collaboration._contracts import CollaborationConflict, ExactMatch, ObjectRef
from cayu.collaboration._permits import ReceivingSettlementReceipt
from cayu.collaboration.access import CollaborationAccessDenied
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.planning import RequestPlanningControl
from cayu.collaboration.request_access import (
    RequestReceivingAuthorization,
    RequestReceivingOwner,
    RequestRegistration,
)
from cayu.collaboration.requests import (
    RequestAdmissionCommand,
    RequestControl,
    RequestOutcomeCommand,
)

__all__ = ["native_stores", "stores"]
pytestmark = pytest.mark.anyio


def outcome(command, *, revision=1, kind="declined", key="decline", initiator=None):
    return RequestOutcomeCommand(
        operation=command.operation.model_copy(update={"caller_key": key}),
        expected=command.expected,
        expected_revision=revision,
        outcome=kind,
        initiator=command.initiator if initiator is None else initiator,
    )


async def test_recipient_declines_an_unadmitted_request(stores):
    store = stores()
    application, resolver, command, _, provider = await scenario(store, "defer")
    initialized = await application.initialize_collaboration()
    recipient = command.expected.intent.selection.recipient.reference
    wait = wait_for(command, initialized)
    await application.register_collaboration_wait(wait, context=resolver.sender.context)
    declining = outcome(command)

    async def move(key, state):
        current = await application.inspect_participant(recipient, context=CONTEXT)
        await application.change_participant_lifecycle(
            change(
                initialized,
                recipient,
                key=key,
                revision=current.participant.lifecycle_revision,
                state=state,
            ),
            context=CONTEXT,
        )

    await move("drain", "draining")
    receipt = await application.publish_collaboration_outcome(
        declining, context=resolver.recipient.context
    )

    assert receipt.command == declining and receipt.revision == 2
    seen = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert seen.state == "declined" and seen.outcome == receipt
    assert seen.admission == "closed" and seen.delivery == "excluded"
    observed = await application.observe_collaboration_wait(wait, context=resolver.sender.context)
    assert observed.state == "elected" and observed.election.result == "failure"
    anchor = await anchor_of(store, initialized)
    assert anchor.reserved_operations == anchor.reserved_events == anchor.reserved_bytes == 0
    participant = await application.inspect_participant(recipient, context=CONTEXT)
    assert participant.outstanding_obligations == 0

    # The recipient has nothing left to settle, so it can finish retiring.
    await move("retire", "retired")
    reopened = app(
        stores(),
        application._participant_coordinator._registration,
        collaboration_requests=RequestRegistration(mandates=resolver, max_ttl_ms=60000),
    )
    await reopened.initialize_collaboration()
    assert (
        await reopened.publish_collaboration_outcome(declining, context=resolver.recipient.context)
        == receipt
    )
    assert provider.requests == []


class Receiver(RequestReceivingOwner):
    """A producer owner that authenticates its recipient's commands."""

    def __init__(self, owner):
        self._ref = ObjectRef(
            owner=owner, kind="receiver", object_id="producer", incarnation="one", revision=1
        )
        self.commands = []
        self.settles = False

    @property
    def ref(self):
        return self._ref

    @asynccontextmanager
    async def acquire(self, command, *, context):
        self.commands.append(command)
        yield RequestReceivingAuthorization(
            receiver=self.ref, command=command, expires_at_ms=4102444800000
        )

    async def settlement(self, command, expected, *, context):
        if not self.settles:
            return None
        return ReceivingSettlementReceipt(
            expected=expected,
            receiving_owner=self.ref.owner,
            receipt_id="producer-stopped",
            outcome="quiescent",
        )


async def with_receiver(store):
    application, resolver, command, _, _ = await scenario(store, "defer")
    initialized = await application.initialize_collaboration()
    receiver = Receiver(initialized.owner)
    receiving = app(
        store,
        application._participant_coordinator._registration,
        collaboration_requests=RequestRegistration(
            mandates=resolver, max_ttl_ms=60000, receiving_owner=receiver
        ),
    )
    await receiving.initialize_collaboration()
    return receiving, resolver, command, receiver, initialized


async def test_unadmitted_decline_does_not_ask_the_receiving_owner(stores):
    application, resolver, command, receiver, _ = await with_receiver(stores())
    receiver.settles = True
    receipt = await application.publish_collaboration_outcome(
        outcome(command), context=resolver.recipient.context
    )
    assert receipt.command.outcome == "declined"
    assert receiver.commands == []


async def test_receiving_owner_must_settle_the_work_it_deferred(stores):
    application, resolver, command, receiver, initialized = await with_receiver(stores())
    await application.admit_collaboration_request(
        RequestAdmissionCommand(
            operation=initialized.operation("producer-defer"),
            expected=command.expected,
            expected_revision=1,
            expected_input_revision=command.expected_input_revision,
            expected_input_sha256=command.expected_input_sha256,
            generation=1,
            decision="defer",
            evidence=(),
            initiator=command.initiator,
        ),
        context=resolver.recipient.context,
    )
    # A stale decline conflicts even where no receiving owner is registered.
    without_receiver = app(
        stores(),
        application._participant_coordinator._registration,
        collaboration_requests=RequestRegistration(mandates=resolver, max_ttl_ms=60000),
    )
    await without_receiver.initialize_collaboration()
    with pytest.raises(CollaborationConflict):
        await without_receiver.publish_collaboration_outcome(
            outcome(command, key="stale"), context=resolver.recipient.context
        )
    declining = outcome(command, revision=2)
    with pytest.raises(CollaborationUnavailable):
        await application.publish_collaboration_outcome(
            declining, context=resolver.recipient.context
        )
    seen = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert seen.state == "open" and seen.revision == 2
    receiver.settles = True
    receipt = await application.publish_collaboration_outcome(
        declining, context=resolver.recipient.context
    )
    assert receipt.command == declining and receiver.commands[-1] == declining


async def test_only_the_authorized_recipient_can_decline(stores):
    store = stores()
    application, resolver, command, _, _ = await scenario(store, "defer")
    as_sender = outcome(command, initiator=command.expected.initiator)
    with pytest.raises(CollaborationAccessDenied):
        await application.publish_collaboration_outcome(as_sender, context=resolver.sender.context)
    with pytest.raises(CollaborationConflict):
        await application.publish_collaboration_outcome(
            outcome(command), context=resolver.sender.context
        )
    # Readback access does not include permission to close the request.
    policy = application._participant_coordinator._registration.access_policy
    policy.denied = {"request_accept"}
    with pytest.raises(CollaborationAccessDenied):
        await application.publish_collaboration_outcome(
            outcome(command), context=resolver.recipient.context
        )
    policy.denied = set()
    resolver.recipient.denied = True
    with pytest.raises(CollaborationAccessDenied):
        await application.publish_collaboration_outcome(
            outcome(command), context=resolver.recipient.context
        )
    resolver.recipient.denied = False
    allowed = resolver.recipient.resolution
    resolver.recipient.resolution = allowed.model_copy(
        update={
            "principal": allowed.principal.model_copy(
                update={
                    "actions": tuple(a for a in allowed.principal.actions if a != "prepare"),
                }
            )
        }
    )
    with pytest.raises(CollaborationAccessDenied):
        await application.publish_collaboration_outcome(
            outcome(command), context=resolver.recipient.context
        )
    resolver.recipient.resolution = allowed
    for kind in ("failed", "answered"):
        with pytest.raises((CollaborationConflict, CollaborationUnavailable, ValueError)):
            await application.publish_collaboration_outcome(
                outcome(command, kind=kind, key=kind), context=resolver.recipient.context
            )
    seen = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert seen.state == "open" and seen.revision == 1


async def test_declining_a_deferred_request_fences_its_plan(stores):
    store = stores()
    application, resolver, command, _, _ = await scenario(store, "defer")
    initialized = await application.initialize_collaboration()
    planned = await complete_plan(application, command, resolver.recipient.context)
    assert planned.state == "deferred"

    await application.publish_collaboration_outcome(
        outcome(command, revision=2), context=resolver.recipient.context
    )

    found = await application.lookup_collaboration_plan(command, context=resolver.recipient.context)
    assert isinstance(found, ExactMatch) and found.receipt.state == "cancelled"
    assert found.receipt.pending_stages == found.receipt.reserved_events == 0
    async with store._transaction(initialized.binding.application_scope, write=False) as tx:
        assert not await tx.scan_pending_request_plans(after=None, limit=1)
    anchor = await anchor_of(store, initialized)
    assert anchor.reserved_operations == anchor.reserved_events == anchor.reserved_bytes == 0


@pytest.mark.parametrize("winner", ["admission", "cancel"])
async def test_decision_committed_during_a_decline_wins(stores, monkeypatch, winner):
    store = stores()
    application, resolver, command, _, _ = await scenario(store, "defer")
    initialized = await application.initialize_collaboration()
    acquire = resolver.recipient.acquire
    raced = False

    @asynccontextmanager
    async def lose_the_race(context):
        nonlocal raced
        if not raced:
            raced = True
            if winner == "admission":
                await complete_plan(application, command, resolver.recipient.context)
            else:
                await application.control_collaboration_request(
                    RequestControl(
                        operation=initialized.operation("cancel"),
                        expected=command.expected,
                        expected_revision=1,
                        kind="cancel",
                    ),
                    context=resolver.sender.context,
                )
        async with acquire(context) as resolution:
            yield resolution

    monkeypatch.setattr(resolver.recipient, "acquire", lose_the_race)
    with pytest.raises(CollaborationConflict):
        await application.publish_collaboration_outcome(
            outcome(command), context=resolver.recipient.context
        )
    seen = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert seen.revision == 2 and seen.outcome is None
    assert seen.state == ("open" if winner == "admission" else "cancelled")
    participant = await application.inspect_participant(
        command.expected.intent.selection.recipient.reference, context=CONTEXT
    )
    assert participant.outstanding_obligations == (1 if winner == "admission" else 0)


async def test_simultaneous_decline_and_cancel_settle_once(stores):
    store = stores()
    application, resolver, command, _, _ = await scenario(store, "defer")
    initialized = await application.initialize_collaboration()
    results = await asyncio.gather(
        application.publish_collaboration_outcome(
            outcome(command), context=resolver.recipient.context
        ),
        application.control_collaboration_request(
            RequestControl(
                operation=initialized.operation("cancel"),
                expected=command.expected,
                expected_revision=1,
                kind="cancel",
            ),
            context=resolver.sender.context,
        ),
        return_exceptions=True,
    )
    assert sum(isinstance(item, CollaborationConflict) for item in results) == 1, results
    assert sum(isinstance(item, BaseException) for item in results) == 1, results
    seen = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert seen.revision == 2 and seen.state in {"declined", "cancelled"}
    anchor = await anchor_of(store, initialized)
    assert anchor.reserved_operations == anchor.reserved_events == anchor.reserved_bytes == 0


async def test_decline_during_recipient_creation_keeps_its_cleanup(native_stores, monkeypatch):
    application, resolver, command, provider, _, _, preparation = await fresh_scenario(
        native_stores
    )
    entered, release = asyncio.Event(), asyncio.Event()
    prepare = native_stores[1]._prepare_session_creation_target

    async def held(target, *, authority):
        entered.set()
        await release.wait()
        return await prepare(target, authority=authority)

    monkeypatch.setattr(native_stores[1], "_prepare_session_creation_target", held)
    application._request_coordinator._owners.observation_timeout = 180
    planning = asyncio.create_task(
        application.plan_collaboration_request(command, context=resolver.recipient.context)
    )
    try:
        await asyncio.wait_for(entered.wait(), 90)
        await application.publish_collaboration_outcome(
            outcome(command), context=resolver.recipient.context
        )
        found = await application.lookup_collaboration_plan(
            command, context=resolver.recipient.context
        )
        # The session store has not yet said whether a child was created.
        assert found.receipt.state == "cancelled" and found.receipt.pending_stages == 1
    finally:
        release.set()
        results = await asyncio.gather(planning, return_exceptions=True)
    assert not isinstance(results[0], asyncio.CancelledError)
    settled = await complete_plan(application, command, resolver.recipient.context, reconcile=True)
    assert settled.state == "cancelled" and settled.pending_stages == 0
    assert isinstance(settled.control, RequestPlanningControl)
    decision = await native_stores[1].read_session_creation_decision(preparation.creation)
    assert isinstance(decision, ExactMatch)
    seen = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert seen.state == "declined" and seen.admission_operation is None
    assert provider.requests == []
