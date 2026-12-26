"""Finite broadcast repairs only unresolved receiving responsibilities."""

import asyncio
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from itertools import permutations

import pytest
from tests.core import test_prepared_admission_public as preparations
from tests.core import test_producer_output_contracts as scenarios
from tests.core.test_participant_identity import CONTEXT
from tests.core.test_participant_identity import registration as participant_registration
from tests.core.test_prepared_admission_public import native_stores as native_stores

from cayu.collaboration import memory
from cayu.collaboration._contracts import (
    MAX_EXCHANGED_TEXT_BYTES,
    CollaborationConflict,
    ExactMatch,
    ObjectRef,
    OwnerRef,
)
from cayu.collaboration._producer_acceptance import ProducerOutputAcceptanceReader
from cayu.collaboration._producer_contracts import ProducerExportRecord, ProducerOutputRegistration
from cayu.collaboration._producer_delivery_store import read_delivery
from cayu.collaboration._producer_export_store import read_export
from cayu.collaboration._session_export_output import output_bytes
from cayu.collaboration._session_export_store import EXPORT_RESERVATION_BYTES, digest
from cayu.collaboration.exports import (
    RequestExportCapacityExceeded,
    SessionExportAccessContext,
)
from cayu.collaboration.mandates import ResourceSelector
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.peer_content import PeerContentReference
from cayu.collaboration.requests import RequestControl
from cayu.providers.base import ModelStreamEvent
from cayu.sessions import RunRequest
from cayu.sessions.context_views import RecipientSessionCreationRequest
from cayu.storage import _collaboration_repository


async def completed_broadcast(
    native_stores,
    monkeypatch,
    *,
    answer,
    max_retained_bytes=None,
    max_pending=None,
    third=False,
    earliest_first=False,
):
    """A completed producer that owes its answer to two recipients, or three sessions."""
    exports = scenarios.output_exports
    setup = preparations.setup

    async def broadcast_setup(store):
        registration = participant_registration()
        registration = replace(
            registration,
            bootstrap=registration.bootstrap.model_copy(
                update={
                    "limits": registration.bootstrap.limits.model_copy(
                        update={"retained_bytes": 16 * 1024 * 1024}
                    )
                }
            ),
        )
        return await setup(store, reg=registration)

    monkeypatch.setattr(preparations, "setup", broadcast_setup)

    def two_readers(initialized, request, resolver, **kwargs):
        registration = exports(initialized, request, resolver, **kwargs)
        recipient = resolver.recipient.context.participant
        limits = registration.limits
        if max_retained_bytes is not None:
            limits = limits.model_copy(update={"max_retained_bytes": max_retained_bytes})
        if max_pending is not None:
            limits = limits.model_copy(update={"max_pending": max_pending})
        return replace(
            registration,
            limits=limits,
            readers=(
                *registration.readers,
                ProducerOutputAcceptanceReader(
                    **kwargs,
                    namespace=initialized.operation("producer-reader"),
                    audience=OwnerRef(
                        application_scope=initialized.owner.application_scope,
                        owner_id=recipient.participant_id,
                        incarnation=recipient.incarnation,
                    ),
                ),
            ),
        )

    monkeypatch.setattr(scenarios, "output_exports", two_readers)
    (
        app,
        resolver,
        admission,
        provider,
        session,
        initialized,
        proposal,
        execution,
    ) = await scenarios.output_scenario(native_stores, with_exports=True)
    second_recipient = admission.prepared.recipient
    second_session, _ = await app.create_recipient_session(
        RecipientSessionCreationRequest(
            request=RunRequest(agent_name="reviewer", messages=[]),
            creation_key="second-output-consumer:" + initialized.owner.application_scope,
            recipient=second_recipient,
        ),
        context=CONTEXT,
    )
    first = proposal.destinations[0]
    second = first.model_copy(
        update={
            "operation": initialized.operation("second-output-destination"),
            "recipient": second_recipient,
            "attempt": first.attempt.model_copy(
                update={
                    "deadline_at_ms": first.attempt.deadline_at_ms - 1,
                    "append_key": first.attempt.append_key.model_copy(
                        update={
                            "consumer_id": second_recipient.participant_id,
                            "consumer_participant_incarnation": second_recipient.incarnation,
                            "target_session_id": second_session.id,
                            "target_session_instance_id": second_session.instance_id,
                        }
                    ),
                    "target_run_epoch": second_session.run_epoch,
                    "target_transcript_cursor": len(
                        await native_stores[1].load_transcript(second_session.id)
                    ),
                }
            ),
        }
    )
    destinations = (first, second)
    if third:
        third_session, _ = await app.create_recipient_session(
            RecipientSessionCreationRequest(
                request=RunRequest(agent_name="reviewer", messages=[]),
                creation_key="third-output-consumer:" + initialized.owner.application_scope,
                recipient=second_recipient,
            ),
            context=CONTEXT,
        )
        attempt = second.attempt
        destinations += (
            second.model_copy(
                update={
                    "operation": initialized.operation("third-output-destination"),
                    "attempt": attempt.model_copy(
                        update={
                            "deadline_at_ms": attempt.deadline_at_ms - 1,
                            "append_key": attempt.append_key.model_copy(
                                update={
                                    "target_session_id": third_session.id,
                                    "target_session_instance_id": third_session.instance_id,
                                }
                            ),
                            "target_run_epoch": third_session.run_epoch,
                        }
                    ),
                }
            ),
        )
    if earliest_first:
        destinations = destinations[::-1]
    proposal = ProducerOutputRegistration.model_validate(
        proposal.model_copy(
            update={
                "destinations": destinations,
                "limits": proposal.limits.model_copy(
                    update={
                        "destinations": len(destinations),
                        "output_bytes": MAX_EXCHANGED_TEXT_BYTES,
                    }
                ),
            }
        )
    )
    monkeypatch.setattr(app._request_coordinator._owners, "observation_timeout", 60)
    monkeypatch.setattr(app._session_export_coordinator.owners, "observation_timeout", 60)
    await app.register_producer_output(proposal, execution, context=resolver.recipient.context)
    resolution = resolver.recipient.resolution
    actions = tuple(
        dict.fromkeys((*resolution.principal.actions, "execute", "source", "expose", "publish"))
    )
    audiences = (
        initialized.owner,
        *(
            OwnerRef(
                application_scope=initialized.owner.application_scope,
                owner_id=destination.recipient.participant_id,
                incarnation=destination.recipient.incarnation,
            )
            for destination in proposal.destinations[:2]  # A third has the second's recipient.
        ),
    )
    resource = ResourceSelector(
        resource=ObjectRef(
            owner=initialized.owner,
            kind="session_transcript_row",
            object_id=session.id,
            incarnation=session.instance_id,
            revision=3,
        )
    )
    resolver.recipient.resolution = resolution.model_copy(
        update={
            "principal": resolution.principal.model_copy(
                update={"actions": actions, "audiences": audiences}
            ),
            "chain": resolution.chain.model_copy(
                update={
                    "entries": tuple(
                        entry.model_copy(
                            update={
                                "actions": actions,
                                "audiences": audiences,
                                "resources": (resource,),
                                "restrictions": entry.restrictions.model_copy(
                                    update={"channels": ("prompt", "source")}
                                ),
                            }
                        )
                        for entry in resolution.chain.entries
                    )
                }
            ),
        }
    )
    provider._batches = ((ModelStreamEvent.text_delta(answer), ModelStreamEvent.completed()),)
    async for _ in app.execute_producer_output(
        proposal,
        execution,
        context=CONTEXT,
        producer_context=resolver.recipient.context,
    ):
        pass
    completion = await app.retain_producer_completion(proposal, context=CONTEXT)
    assert completion.output.disposition == "answer"
    context = SessionExportAccessContext(
        principal=resolver.recipient.context.principal, mandate=resolver.recipient.context
    )
    return app, resolver, provider, initialized, proposal, second_recipient, completion, context


@pytest.mark.anyio
@pytest.mark.parametrize("second_expires", [False, True, "unprepared"])
async def test_finite_broadcast_repairs_only_unresolved_recipient(
    native_stores, monkeypatch, second_expires
):
    answer = "retained broadcast"
    (
        app,
        resolver,
        provider,
        initialized,
        proposal,
        second_recipient,
        completion,
        context,
    ) = await completed_broadcast(native_stores, monkeypatch, answer=answer)
    first, second = proposal.destinations
    policy = app._session_export_coordinator.registration.policy
    for destination in proposal.destinations:
        exported = await app.export_producer_output(
            proposal, destination.operation, context=context
        )
        source = await app.lookup_session_export(exported.request, context=context)
        assert isinstance(source, ExactMatch)
        policy.register_export(
            source.receipt,
            payload_sha256=digest({"text": answer, "artifact_commitments": []}),
            consumer_id=destination.recipient.participant_id,
        )
    policy.allowed_receipts.add(proposal.operation.caller_key)
    outcome = await app.publish_producer_outcome(
        proposal, destination=first.operation, context=context
    )
    assert outcome.command.outcome == "answered"
    append = app.append_peer_content
    entered = []
    fail_second = True

    async def interrupt_second(request, **kwargs):
        entered.append(request.append_key.consumer_id)
        if fail_second and request.append_key.consumer_id == second_recipient.participant_id:
            raise RuntimeError("receiver unavailable before append")
        return await append(request, **kwargs)

    monkeypatch.setattr(app, "append_peer_content", interrupt_second)
    accepted_first = await app.deliver_producer_output(proposal, first.operation, context=context)
    assert accepted_first.receipt.status == "appended"
    if second_expires == "unprepared":
        from tests.core.producer_broadcast_cleanup import settle_broadcast

        from cayu.collaboration import ProducerDeliveryRecovery

        pending = await app.pending_producer_outputs(
            proposal.admission.prepared.recipient, context=CONTEXT
        )
        token = next(
            item.recovery
            for item in pending.items
            if item.recovery.registration == proposal.operation
        )
        recovery = ProducerDeliveryRecovery(**token.model_dump(), destination=second.operation)
        excluded = await app.reconcile_producer_delivery(recovery, context=CONTEXT, exclude=True)
        assert excluded.state == "excluded"
        assert await app.reconcile_producer_delivery(recovery, context=CONTEXT) == excluded
        await settle_broadcast(
            app,
            proposal,
            resolver,
            context,
            completion,
            provider,
            deliveries=(accepted_first, None),
        )
        assert entered == [first.recipient.participant_id]
        return
    with pytest.raises(CollaborationUnavailable):
        await app.deliver_producer_output(proposal, second.operation, context=context)
    async with native_stores[2]()._transaction(
        initialized.owner.application_scope, write=False
    ) as tx:
        pending = await read_delivery(tx, proposal, second, redactor=app._secret_redactor)
        retained_first = await read_delivery(tx, proposal, first, redactor=app._secret_redactor)
    assert pending.receipt is None and retained_first == accepted_first
    assert await native_stores[1].read_peer_content_attempt(pending.append) is None
    fail_second = False
    # A genuine current receiving-policy refusal is recipient-specific. The
    # already accepted sibling is not redelivered, and the refused attempt
    # retains its original durable identity for later authorized repair.
    policy.denied_consumers.add(second_recipient.participant_id)
    with pytest.raises(CollaborationUnavailable):
        await app.deliver_producer_output(proposal, second.operation, context=context)
    assert await native_stores[1].read_peer_content_attempt(pending.append) is None
    assert (
        await app.deliver_producer_output(proposal, first.operation, context=context)
        == accepted_first
    )
    async with native_stores[2]()._transaction(
        initialized.owner.application_scope, write=False
    ) as tx:
        refused = await read_delivery(tx, proposal, second, redactor=app._secret_redactor)
    assert refused.receipt is None
    assert refused.operation == pending.operation and refused.append == pending.append
    policy.denied_consumers.clear()
    assert (
        await app.deliver_producer_output(proposal, first.operation, context=context)
        == accepted_first
    )
    with monkeypatch.context() as receiving_clock:
        if second_expires:
            # Expire only this destination, at the native queue transaction's
            # authoritative clock. The sibling's later deadline is still live.
            fixed_now = datetime.fromtimestamp(second.attempt.deadline_at_ms / 1000, UTC)
            if native_stores[3][0] == "postgres":

                async def store_time(_cur):
                    return fixed_now

                receiving_clock.setattr(native_stores[1], "_session_store_now", store_time)
            else:
                receiving_clock.setattr(native_stores[1], "_ownership_clock", lambda: fixed_now)
        accepted_second = await app.deliver_producer_output(
            proposal, second.operation, context=context
        )
    assert accepted_second.receipt.status == ("excluded" if second_expires else "appended")
    if second_expires:
        assert accepted_second.receipt.reason == "delivery_deadline_expired"
    assert (
        await app.deliver_producer_output(proposal, first.operation, context=context)
        == accepted_first
    )
    assert (
        await app.deliver_producer_output(proposal, second.operation, context=context)
        == accepted_second
    )
    assert (
        accepted_second.operation == pending.operation and accepted_second.append == pending.append
    )
    assert entered == [
        first.recipient.participant_id,
        second_recipient.participant_id,
        second_recipient.participant_id,
        second_recipient.participant_id,
    ]
    assert len(provider.requests) == 1
    from tests.core.producer_broadcast_cleanup import settle_broadcast

    await settle_broadcast(
        app,
        proposal,
        resolver,
        context,
        completion,
        provider,
        deliveries=(accepted_first, accepted_second),
    )


async def exclude_destination(app, proposal, destination):
    from cayu.collaboration import ProducerDeliveryRecovery

    pending = await app.pending_producer_outputs(
        proposal.admission.prepared.recipient, context=CONTEXT
    )
    token = next(
        item.recovery for item in pending.items if item.recovery.registration == proposal.operation
    )
    recovery = ProducerDeliveryRecovery(**token.model_dump(), destination=destination.operation)
    excluded = await app.reconcile_producer_delivery(recovery, context=CONTEXT, exclude=True)
    assert excluded.state == "excluded"


async def close_without_delivery(app, proposal, destination):
    await exclude_destination(app, proposal, destination)
    return await app.retire_producer_export(proposal, destination.operation, context=CONTEXT)


# Each export charges 64 KiB, and a stored answer adds its own bytes. The limits hold
# neither, one and both of the answers beside the two exports.
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("answer", "max_retained_bytes", "published"),
    [
        ("short", 131_072, 2),
        ("x" * 20_480, 131_072, 0),
        ("x" * 20_480, 160_000, 1),
        ("x" * 20_480, 175_000, 2),
    ],
    ids=["short", "neither", "first", "both"],
)
async def test_long_broadcast_leaves_every_destination_publishable_or_closable(
    native_stores, monkeypatch, answer, max_retained_bytes, published
):
    app, _, _, _, proposal, _, _, context = await completed_broadcast(
        native_stores, monkeypatch, answer=answer, max_retained_bytes=max_retained_bytes
    )
    policy = app._session_export_coordinator.registration.policy
    results = []
    for destination in proposal.destinations:
        try:
            exported = await app.export_producer_output(
                proposal, destination.operation, context=context
            )
        except RequestExportCapacityExceeded as error:
            assert error.reason == "retained_capacity"
            with pytest.raises(RequestExportCapacityExceeded) as replayed:
                await app.export_producer_output(proposal, destination.operation, context=context)
            assert replayed.value.reason == "retained_capacity"
            # Without this evidence the request could neither publish nor fail.
            assert (await retained_export(app, proposal, destination)).rejection is not None
            results.append(None)
        else:
            source = await app.lookup_session_export(exported.request, context=context)
            policy.register_export(
                source.receipt,
                payload_sha256=PeerContentReference.of(answer).content_sha256,
                consumer_id=destination.recipient.participant_id,
            )
            results.append(exported)
    policy.allowed_receipts.add(proposal.operation.caller_key)
    first = proposal.destinations[0]
    outcome = await app.publish_producer_outcome(
        proposal, **({"destination": first.operation} if results[0] else {}), context=context
    )
    assert outcome.command.outcome == ("answered" if results[0] else "failed")
    for destination, result in zip(proposal.destinations, results, strict=True):
        if result is None:
            retired = await close_without_delivery(app, proposal, destination)
            assert retired.state == "excluded"
        else:
            delivered = await app.deliver_producer_output(
                proposal, destination.operation, context=context
            )
            assert delivered.receipt.status == "appended"
    if not any(results):
        final = await app.settle_producer_output(proposal, context=CONTEXT)
        assert final.delivery == "excluded"
    assert (
        await app.publish_producer_outcome(
            proposal, **({"destination": first.operation} if results[0] else {}), context=context
        )
    ) == outcome
    assert [result is not None for result in results] == [
        index < published for index in range(len(results))
    ]


LONG_ANSWER = "x" * 20_480
STORED_ANSWER = len(output_bytes({"text": LONG_ANSWER}))
TWO_EXPORTS = 2 * EXPORT_RESERVATION_BYTES


# The limits hold the two exports and only the answers that are already stored. So a
# sibling counted wrongly, either way, changes whether the other answer is published.
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("sibling", "stored_answers", "published"),
    [
        ("no_intent", 0, False),
        ("prepared", 0, False),
        ("published", 2, True),
        ("delivered", 2, True),
        ("retired", 2, True),
        ("rejected", 1, True),
        ("excluded_without_intent", 0, True),
        ("excluded_after_intent", 0, True),
        ("excluded_and_closed", 0, True),
        ("excluded_while_counting", 0, True),
        ("expired", 0, True),
        ("request_closed", 0, True),
    ],
)
async def test_long_answer_leaves_room_only_for_a_sibling_that_can_still_export(
    native_stores, monkeypatch, sibling, stored_answers, published
):
    app, resolver, _, initialized, proposal, _, _, context = await completed_broadcast(
        native_stores,
        monkeypatch,
        answer=LONG_ANSWER,
        max_retained_bytes=TWO_EXPORTS + stored_answers * STORED_ANSWER,
    )
    live, other = proposal.destinations
    exports = app._session_export_coordinator

    async def export(destination):
        return await app.export_producer_output(proposal, destination.operation, context=context)

    if sibling in ("prepared", "excluded_after_intent", "excluded_and_closed"):

        async def unavailable(*args, **kwargs):
            raise RuntimeError("export owner unavailable before admission")

        with monkeypatch.context() as fault:
            fault.setattr(exports, "export", unavailable)
            with pytest.raises(CollaborationUnavailable):
                await export(other)
    if sibling in ("published", "delivered", "retired"):
        exported = await export(other)
        if sibling == "delivered":
            source = await app.lookup_session_export(exported.request, context=context)
            policy = exports.registration.policy
            policy.register_export(
                source.receipt,
                payload_sha256=PeerContentReference.of(LONG_ANSWER).content_sha256,
                consumer_id=other.recipient.participant_id,
            )
            policy.allowed_receipts.add(proposal.operation.caller_key)
            await app.publish_producer_outcome(
                proposal, destination=other.operation, context=context
            )
            delivered = await app.deliver_producer_output(
                proposal, other.operation, context=context
            )
            assert delivered.receipt.status == "appended"
        elif sibling == "retired":
            retired = await close_without_delivery(app, proposal, other)
            assert retired.state == "retired"
    elif sibling == "rejected":
        with monkeypatch.context() as fault:
            projector = type(exports.registration.projectors[0])
            fault.setattr(projector, "validate", lambda *_: False)
            with pytest.raises(CollaborationUnavailable):
                await export(other)
        assert (await retained_export(app, proposal, other)).rejection is not None
    elif sibling in ("excluded_without_intent", "excluded_after_intent"):
        await exclude_destination(app, proposal, other)
    elif sibling == "excluded_and_closed":
        assert (await close_without_delivery(app, proposal, other)).state == "excluded"
    elif sibling == "excluded_while_counting":
        count = exports.unreserved_exports
        counts = []

        async def count_then_exclude(*args):
            counts.append(await count(*args))
            if len(counts) == 1:
                await exclude_destination(app, proposal, other)
            return counts[-1]

        monkeypatch.setattr(exports, "unreserved_exports", count_then_exclude)
    elif sibling == "expired":
        reach_deadline(monkeypatch, other)
    elif sibling == "request_closed":
        # The live export is admitted by now; the closed request admits no other.
        count = exports.unreserved_exports

        async def close_then_count(*args):
            admission = proposal.admission.expected
            snapshot = await app.inspect_collaboration_request(
                admission, context=resolver.sender.context
            )
            await app.control_collaboration_request(
                RequestControl(
                    operation=initialized.operation("close-while-counting"),
                    expected=admission,
                    expected_revision=snapshot.revision,
                    kind="cancel",
                ),
                context=resolver.sender.context,
            )
            return await count(*args)

        monkeypatch.setattr(exports, "unreserved_exports", close_then_count)

    if published:
        assert (await export(live)).state == "published"
        return
    with pytest.raises(RequestExportCapacityExceeded) as refused:
        await export(live)
    assert refused.value.reason == "retained_capacity"
    assert (await retained_export(app, proposal, live)).rejection is not None


def set_clock(monkeypatch, now):
    async def now_ms(_tx):
        return now

    for repository in (memory._MemoryRepository, _collaboration_repository._SQLRepository):
        monkeypatch.setattr(repository, "now_ms", now_ms)


def reach_deadline(monkeypatch, destination):
    set_clock(monkeypatch, destination.attempt.deadline_at_ms)


# A publishes a long answer and B a short one. C's export call has passed its last check
# in the producer's owner and waits before native admission. C then becomes ineligible
# (x), is fenced (f) or resumes (r). B takes its 64 KiB whether it is reserved or charged, so
# orders that start with B add nothing, and x adds nothing once C is admitted.
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("order", "ending"),
    [
        *(
            ("".join(order), "excluded")
            for order in permutations("abxr")
            if order[0] != "b" and order.index("x") < order.index("r")
        ),
        ("rabx", "excluded"),
        ("arbx", "excluded"),
        ("abrx", "excluded"),
        ("xarb", "expired"),
        ("xfarb", "expired"),
        ("xafrb", "excluded"),
        # Here C waits between its check at native admission and that commit.
        ("xarb", "excluded while admitting"),
    ],
)
async def test_late_admission_never_takes_room_that_was_given_away(
    native_stores, monkeypatch, order, ending
):
    app, _, _, _, proposal, _, _, context = await completed_broadcast(
        native_stores,
        monkeypatch,
        answer="answer",
        max_retained_bytes=4 * EXPORT_RESERVATION_BYTES,
        third=True,
    )
    a, b, c = proposal.destinations
    exports = app._session_export_coordinator
    projector = type(exports.registration.projectors[0])
    text = "short"
    monkeypatch.setattr(projector, "project", lambda *_: {"text": text})
    monkeypatch.setattr(projector, "validate", lambda *_: True)
    held = "export"
    if ending == "excluded while admitting":
        held = "publish"
        # This policy admits one holder at a time, which no contract promises.
        monkeypatch.setattr(exports.registration.policy, "lock", nullcontext())
    proceed = getattr(exports, held)
    waiting, resume = asyncio.Event(), asyncio.Event()

    async def hold_first(*args, **kwargs):
        # The namespace is published before the admission.
        if not waiting.is_set() and (held == "export" or "admission" in args[4]):
            waiting.set()
            await resume.wait()
        return await proceed(*args, **kwargs)

    monkeypatch.setattr(exports, held, hold_first)

    async def export(destination):
        try:
            return await app.export_producer_output(
                proposal, destination.operation, context=context
            )
        except (CollaborationConflict, CollaborationUnavailable) as error:
            return error

    late = asyncio.create_task(export(c))
    await asyncio.wait_for(waiting.wait(), 60)
    results = {}
    try:
        for step in order:
            if step == "a":
                text = "x" * 96 * 1024
                results["a"] = await export(a)
                text = "short"
            elif step == "b":
                results["b"] = await export(b)
            elif step == "r":
                resume.set()
                results["c"] = await late
            elif step == "f":
                assert (await close_without_delivery(app, proposal, c)).state == "excluded"
            elif ending == "expired":
                reach_deadline(monkeypatch, c)
            else:
                await exclude_destination(app, proposal, c)
    finally:
        resume.set()
        await asyncio.gather(late, return_exceptions=True)

    # C counts for A only while it can still be admitted, or once it has been.
    ended_first = order.index("x") < order.index("r")
    assert getattr(results["b"], "state", None) == "published", results["b"]
    if ended_first and order.index("x") < order.index("a"):
        assert getattr(results["a"], "state", None) == "published", results["a"]
    else:
        assert isinstance(results["a"], RequestExportCapacityExceeded), results["a"]
        assert results["a"].reason == "retained_capacity"
        assert (await retained_export(app, proposal, a)).rejection is not None
    if ended_first:
        assert not isinstance(results["c"], ProducerExportRecord)
        assert (await close_without_delivery(app, proposal, c)).state == "excluded"
    else:
        assert getattr(results["c"], "state", None) == "published", results["c"]


async def retained_export(app, proposal, destination):
    store, initialized = app._participant_coordinator._ready()
    async with store._transaction(initialized.owner.application_scope, write=False) as tx:
        return await read_export(tx, proposal, destination, redactor=app._secret_redactor)
