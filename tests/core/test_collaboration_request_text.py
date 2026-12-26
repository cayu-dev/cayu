"""Every accepted request can be planned, answered and closed, whatever its text holds."""

import json
import re
from contextlib import suppress
from dataclasses import replace
from hashlib import sha256

import pytest
from tests.core import test_collaboration_request_foundation as foundation
from tests.core import test_request_planning_continue as prepared
from tests.core import test_request_planning_fork as fork
from tests.core import test_request_planning_fresh as fresh
from tests.core.test_collaboration_request_foundation import (
    REDACTOR,
    accept,
    accept_in_transaction,
    public_setup,
)
from tests.core.test_collaboration_waits import wait_for
from tests.core.test_participant_identity import CONTEXT, app, stores
from tests.core.test_prepared_admission_public import native_stores
from tests.core.test_request_planning_public import complete_plan, complete_plan_by_transitions

from cayu.agents import AgentSpec
from cayu.collaboration import RequestTooLarge
from cayu.collaboration._contracts import (
    CollaborationConflict,
    CollaborationContractError,
    ExactMatch,
    ExactNotFound,
    ExactUnavailable,
)
from cayu.collaboration._preparation import contract_bytes
from cayu.collaboration._request_text import _owner_prefix, stored_policy
from cayu.collaboration.access import CollaborationAccessDenied
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.planning import (
    RequestPlanningControl,
    RequestPlanningDecline,
    RequestPlanningDefer,
    RequestPlanningFresh,
    RequestPlanningRule,
    RequestPlanningTimer,
    planning_policy_commitment,
)
from cayu.collaboration.requests import CollaborationRequest, RequestControl
from cayu.messages import Message
from cayu.sessions import RunRequest
from cayu.sessions._external_content import ExternalContent, ExternalContentRef
from cayu.sessions.context_views import RecipientSessionCreationRequest
from cayu.vaults.redaction import SecretRedactor

__all__ = ["native_stores", "stores"]
pytestmark = pytest.mark.anyio

SCENARIOS = {"fresh": fresh.scenario, "fork": fork.scenario, "continue": prepared.scenario}
TEXTS = {
    "ascii": "a" * 16_384,
    "quotes": '"\n' * 8192,
    "four-byte": "\U0001f600" * 16_384,
}


def use_text(monkeypatch, text, *, prompt=False):
    """Give the shared scenarios this request text, and it as the recipient's input."""

    def request(**fields):
        return CollaborationRequest(**{**fields, "content": text})

    monkeypatch.setattr(foundation, "CollaborationRequest", request)
    if prompt:
        plain = Message.text.__func__

        def message(cls, role, value):
            return plain(cls, role, text if value in ("input", "new child input") else value)

        monkeypatch.setattr(Message, "text", classmethod(message))


def register(application, command, **changes):
    """Register the same policy with these changes, and name it in the command."""
    policies = application._request_coordinator._planning_policies
    policies[command.policy] = policies[command.policy].model_copy(update=changes)
    digest = planning_policy_commitment(policies[command.policy], redactor=REDACTOR)
    return command.model_copy(update={"policy_sha256": digest})


async def with_earlier_commitment(application, command, *, prompt="a" * 4300, **changes):
    """This command as computed now, and as an earlier version computed it.

    A rule for a later input holds a prompt long enough to be kept apart now, and short
    enough for an earlier version to have kept the whole policy.
    """
    preparation = await application.prepare_recipient_creation(
        RecipientSessionCreationRequest(
            request=RunRequest(agent_name="reviewer", messages=[Message.text("user", prompt)]),
            creation_key="later-input:" + command.operation.namespace_incarnation,
            recipient=command.expected.intent.selection.recipient.reference,
        ),
        context=CONTEXT,
    )
    rule = RequestPlanningRule(
        input_revision=1, proposal=RequestPlanningFresh(preparation=preparation)
    )
    command = register(application, command, rules=(rule,), **changes)
    policy = application._request_coordinator._planning_policies[command.policy]
    whole = sha256(contract_bytes(policy, redactor=REDACTOR)).hexdigest()
    assert command.policy_sha256 != whole
    return command, command.model_copy(update={"policy_sha256": whole})


def cancellation(command, initialized, *, revision):
    return RequestControl(
        operation=initialized.operation("cancel-long-request"),
        expected=command.expected,
        expected_revision=revision,
        kind="cancel",
    )


async def kept_text(store, command):
    operation = command.expected.operation
    async with store._transaction(operation.application_scope, write=False) as tx:
        return await tx.get_text(
            _owner_prefix(operation) + command.expected.intent.request.content.sha256
        )


async def released_text(store, operation):
    async with store._transaction(operation.application_scope, write=True) as tx:
        return await tx.delete_texts(_owner_prefix(operation))


@pytest.mark.parametrize("prompt", [False, True], ids=["apart", "in-prompt"])
@pytest.mark.parametrize("kind", ["fresh", "fork"])
@pytest.mark.parametrize("text", ["a" * 8192, *TEXTS.values()], ids=["ascii-8192", *TEXTS])
async def test_longest_request_is_planned_admitted_and_cancelled(
    native_stores, monkeypatch, text, kind, prompt
):
    use_text(monkeypatch, text, prompt=prompt)
    application, resolver, command, _, initialized, *_ = await SCENARIOS[kind](native_stores)
    admitted = await complete_plan(application, command, resolver.recipient.context)
    assert admitted.state == "admitted" and admitted.pending_stages == 0
    assert await complete_plan(application, command, resolver.recipient.context) == admitted
    closed = await application.control_collaboration_request(
        cancellation(command, initialized, revision=2), context=resolver.sender.context
    )
    assert closed.state == "cancelled"


# The shared journeys below assert their own complete outcome. Each runs here with text
# that no record can repeat, as the request's text and as the recipient's first input.
@pytest.mark.parametrize("kind", ["fresh", "fork"])
async def test_pruning_a_planned_request_deletes_its_text(native_stores, monkeypatch, kind):
    use_text(monkeypatch, TEXTS["four-byte"], prompt=True)
    operations = []
    scenario = SCENARIOS[kind]
    module = {"fresh": fresh, "fork": fork}[kind]

    async def observed(*args, **kwargs):
        values = await scenario(*args, **kwargs)
        operations.append(values[2].expected.operation)
        assert await kept_text(native_stores[0], values[2]) == TEXTS["four-byte"]
        return values

    monkeypatch.setattr(module, "scenario", observed)
    if kind == "fresh":
        await fresh.test_fresh_root_closure_prunes_planning_before_creation_permit(native_stores)
    else:
        await fork.test_terminal_fork_plan_prunes_before_both_view_permits(native_stores, 32)
    assert await released_text(native_stores[0], operations[0]) == 0


@pytest.mark.parametrize("kind", ["fresh", "fork"])
async def test_a_restarted_planner_reads_the_prompt_back(
    native_stores, tmp_path, monkeypatch, kind
):
    use_text(monkeypatch, TEXTS["quotes"], prompt=True)
    if kind == "fresh":
        await fresh.test_fresh_lost_ack_reconciles_exact_child_in_reconstructed_application(
            native_stores, monkeypatch, "adopted"
        )
    else:
        await fork.test_lost_selection_ack_recovers_one_step_at_a_time_after_reconstruction(
            native_stores, tmp_path, monkeypatch
        )


async def test_an_expired_plan_settles_without_its_prompt(native_stores, tmp_path, monkeypatch):
    use_text(monkeypatch, TEXTS["four-byte"], prompt=True)
    await fork.test_expired_fork_recovery_excludes_unstarted_creation(
        native_stores, tmp_path, monkeypatch
    )


async def test_a_host_answers_a_long_request_from_its_plan(native_stores, monkeypatch):
    from tests.core import test_collaboration_host_producer_recovery as host

    use_text(monkeypatch, TEXTS["quotes"], prompt=True)
    await host.test_host_recovers_planner_input_before_first_producer_attachment(
        native_stores, monkeypatch, False
    )


@pytest.mark.parametrize(
    "journey", [("continue", "answer"), ("fresh", "outcome"), ("decline", "outcome")]
)
async def test_a_long_request_reaches_every_outcome(stores, monkeypatch, journey):
    use_text(monkeypatch, TEXTS["four-byte"])
    await foundation.test_admission_progress_outcome_and_observation_are_exactly_replayable(
        stores, *journey
    )


async def test_a_long_request_expires(stores, monkeypatch):
    use_text(monkeypatch, TEXTS["quotes"])
    await foundation.test_expiry_equality_and_control_before_deadline(stores)


@pytest.mark.parametrize("text", TEXTS.values(), ids=TEXTS)
async def test_text_is_read_back_exactly_by_who_may_inspect_the_request(stores, monkeypatch, text):
    use_text(monkeypatch, text)
    store = stores()
    application, resolver, values = await public_setup(store)
    receipt = await application.accept_collaboration_request(values[4], context=resolver.context)
    named = receipt.expected.intent.request.content
    assert named == ExternalContentRef.of(text)
    assert (
        await application.accept_collaboration_request(values[4], context=resolver.context)
        == receipt
    )
    # The retained form replays the same operation, and other text does not.
    assert (
        await application.accept_collaboration_request(
            receipt.expected.intent.request, context=resolver.context
        )
        == receipt
    )
    with pytest.raises(CollaborationConflict):
        await application.accept_collaboration_request(
            values[4].model_copy(update={"content": text[:-1] + "b"}), context=resolver.context
        )
    snapshot = await application.inspect_collaboration_request(
        receipt.expected, context=resolver.context
    )
    assert snapshot.receipt == receipt
    read = application.read_collaboration_request_text
    assert await read(receipt.expected, context=resolver.context) == text

    reopened = app(
        stores(),
        application._participant_coordinator._registration,
        collaboration_requests=application._request_coordinator._registration,
    )
    await reopened.initialize_collaboration()
    read = reopened.read_collaboration_request_text
    assert await read(receipt.expected, context=resolver.context) == text
    # A name is not permission, and one request's name reads nothing of another's.
    with pytest.raises(CollaborationUnavailable):
        await read(
            receipt.expected, context=resolver.context, content=ExternalContentRef.of("other")
        )
    resolver.denied = True
    with pytest.raises(CollaborationAccessDenied):
        await read(receipt.expected, context=resolver.context)
    resolver.denied = False
    secretive = app(
        stores(),
        application._participant_coordinator._registration,
        collaboration_requests=application._request_coordinator._registration,
    )
    secretive._request_coordinator._redactor = SecretRedactor((text[-32:],))
    await secretive.initialize_collaboration()
    with pytest.raises(CollaborationContractError):
        await secretive.read_collaboration_request_text(receipt.expected, context=resolver.context)


@pytest.mark.parametrize("damage", ["missing", "changed"])
async def test_a_request_with_damaged_text_refuses_the_read_and_still_closes(
    stores, monkeypatch, damage
):
    use_text(monkeypatch, TEXTS["ascii"])
    store = stores()
    application, resolver, values = await public_setup(store)
    receipt = await application.accept_collaboration_request(values[4], context=resolver.context)
    operation = receipt.expected.operation
    async with store._transaction(operation.application_scope, write=True) as tx:
        await tx.delete_texts(_owner_prefix(operation))
        if damage == "changed":
            await tx.put_text(
                ExternalContent(
                    owner_kind="collaboration_request",
                    owner_key=_owner_prefix(operation)
                    + receipt.expected.intent.request.content.sha256,
                    session_id=None,
                    body="b" * 16_384,
                )
            )
    with pytest.raises(CollaborationUnavailable) as refused:
        await application.read_collaboration_request_text(
            receipt.expected, context=resolver.context
        )
    assert "missing or damaged" in str(refused.value.__cause__)
    closed = await application.control_collaboration_request(
        cancellation(receipt, values[1], revision=1), context=resolver.context
    )
    assert closed.state == "cancelled"


async def interrupted_plan(application, command, context, monkeypatch):
    """Retain a plan whose recipient can't be created, and return its record."""

    async def missing(expected, content):
        raise CollaborationUnavailable("Stored request text is missing or damaged.")

    monkeypatch.setattr(application._request_coordinator, "planning_text", missing)
    with pytest.raises(CollaborationUnavailable):
        await application.plan_collaboration_request(command, context=context)
    found = await application.lookup_collaboration_plan(command, context=context)
    assert isinstance(found, ExactMatch) and found.receipt.state == "preparing"
    return found.receipt


async def cancelled_plan(application, command, context, *, revision):
    cancelled = await complete_plan(
        application,
        RequestPlanningControl(
            expected=command,
            expected_revision=revision,
            kind="cancelled",
            initiator=command.initiator,
        ),
        context,
        control=True,
    )
    assert cancelled.state == "cancelled" and cancelled.pending_stages == 0
    return cancelled


async def test_a_missing_prompt_leaves_a_plan_and_request_that_can_be_closed(
    native_stores, monkeypatch
):
    use_text(monkeypatch, TEXTS["ascii"], prompt=True)
    application, resolver, command, provider, initialized, *_ = await fresh.scenario(native_stores)
    context = resolver.recipient.context
    retained = await interrupted_plan(application, command, context, monkeypatch)
    await cancelled_plan(application, command, context, revision=retained.revision)
    closed = await application.control_collaboration_request(
        cancellation(command, initialized, revision=1), context=resolver.sender.context
    )
    assert closed.state == "cancelled" and provider.requests == []


def test_longer_text_is_refused_by_limit_and_size():
    fields = json.loads(
        '{"operation": null, "kind": "question", "sender": null, "target": null,'
        ' "inputs": [], "context_hint": null, "delivery_contract": null, "output_contract": null,'
        ' "independence_policy": null, "disclosure_policy": null, "ttl_ms": 1,'
        ' "cancellation": "detach"}'
    )
    for size in (16_385, 1_000_000):
        with pytest.raises(ValueError, match=rf"{size} characters, over the limit of 16384"):
            CollaborationRequest(**fields, content="a" * size)


async def test_a_refused_request_stores_nothing(stores, monkeypatch):
    use_text(monkeypatch, TEXTS["ascii"])
    store = stores()
    application, resolver, values = await public_setup(store)
    scope = values[1].binding.application_scope

    async def anchor():
        async with store._transaction(scope, write=False) as tx:
            return await tx.get("anchors", ())

    before = await anchor()
    too_long = values[4].model_copy(update={"content": "a" * 16_385})
    with pytest.raises(RequestTooLarge) as refused:
        await application.accept_collaboration_request(too_long, context=resolver.context)
    assert (refused.value.reason, refused.value.size, refused.value.limit) == (
        "text_characters",
        16_385,
        16_384,
    )
    contract = values[4].delivery_contract
    # Escaped identities can still fill a record that carries no text at all.
    crowded = values[4].model_copy(
        update={
            "inputs": tuple(
                contract.model_copy(update={"object_id": f"{index:03}" + '"' * 500})
                for index in range(32)
            )
        }
    )
    async with store._transaction(scope, write=True) as tx:
        with pytest.raises(RequestTooLarge, match="over the limit of 65536") as refused:
            await accept_in_transaction(
                store,
                tx,
                values[1],
                crowded,
                values[5],
                sender=values[2],
                recipient=values[3],
                authority=resolver.resolution,
                authority_expires_at_ms=2**52,
                redactor=REDACTOR,
            )
    assert refused.value.reason == "request_bytes" and refused.value.size > 65_536
    # A name alone is not a request.
    with pytest.raises(CollaborationContractError):
        await application.accept_collaboration_request(
            values[4].model_copy(update={"content": ExternalContentRef.of("a" * 9000)}),
            context=resolver.context,
        )
    assert await anchor() == before
    assert await released_text(store, values[4].operation) == 0


@pytest.mark.parametrize("kind", ["fresh", "fork"])
async def test_a_plan_that_cannot_fit_is_refused_before_anything_is_retained(
    native_stores, monkeypatch, kind
):
    application, resolver, command, *_ = await SCENARIOS[kind](native_stores)
    limits = command.limits.model_copy(update={"max_record_bytes": 45_000})
    narrow = command.model_copy(update={"limits": limits})
    with pytest.raises(RequestTooLarge, match="over the limit of 45000") as refused:
        await application.plan_collaboration_request(narrow, context=resolver.recipient.context)
    assert refused.value.reason == "planning_bytes" and refused.value.size > 45_000
    found = await application.lookup_collaboration_plan(narrow, context=resolver.recipient.context)
    assert isinstance(found, ExactNotFound)
    await decline(application, resolver, command)


async def test_a_plan_is_refused_first_for_each_record_it_would_need(native_stores):
    application, resolver, command, *_ = await prepared.scenario(native_stores)
    context = resolver.recipient.context
    application._request_coordinator._owners.observation_timeout = 180

    async def refused(limit):
        limits = command.limits.model_copy(update={"max_record_bytes": limit})
        narrow = command.model_copy(update={"limits": limits})
        with pytest.raises(RequestTooLarge) as error:
            await application.plan_collaboration_request(narrow, context=context)
        assert error.value.reason == "planning_bytes" and error.value.limit == limit
        found = await application.lookup_collaboration_plan(narrow, context=context)
        assert isinstance(found, ExactNotFound)
        return error.value.size

    # The plan's own record comes first. With just enough room for it, the admission is next.
    plan = await refused(10_000)
    assert await refused(plan) > plan
    await decline(application, resolver, command)


async def decline(application, resolver, command):
    from tests.core.test_collaboration_request_decline import outcome

    snapshot = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    assert snapshot.revision == 1 and snapshot.admission == "undecided"
    declined = await application.publish_collaboration_outcome(
        outcome(command), context=resolver.recipient.context
    )
    assert declined.command.outcome == "declined"


@pytest.mark.parametrize("kind", ["fresh", "fork", "continue", "defer"])
async def test_a_plan_is_refused_first_when_its_admission_would_not_fit_the_request(
    native_stores, monkeypatch, kind
):
    from cayu.collaboration import _request_store

    application, resolver, command, *_ = await SCENARIOS["continue" if kind == "defer" else kind](
        native_stores
    )
    application._request_coordinator._owners.observation_timeout = 180
    if kind == "defer":
        deadline = command.deadline_at_ms
        command = register(
            application,
            command,
            default=RequestPlanningDefer(
                prerequisite=RequestPlanningTimer(not_before_ms=1, deadline_at_ms=deadline)
            ),
        )
    snapshot = await application.inspect_collaboration_request(
        command.expected, context=resolver.sender.context
    )
    # The largest request that could have been accepted: its admission adds an operation.
    limit = _request_store._largest_control_record(snapshot, REDACTOR)
    with monkeypatch.context() as full:
        full.setattr(_request_store, "MAX_ENVELOPE_BYTES", limit)
        with pytest.raises(RequestTooLarge) as refused:
            await application.plan_collaboration_request(
                command, context=resolver.recipient.context
            )
    assert refused.value.reason == "request_bytes" and refused.value.size > limit
    found = await application.lookup_collaboration_plan(command, context=resolver.recipient.context)
    assert isinstance(found, ExactNotFound)
    await decline(application, resolver, command)


async def test_a_longer_prompt_is_refused_by_limit_and_size(native_stores, monkeypatch):
    use_text(monkeypatch, "short")
    application, *_, creation, _ = await fresh.scenario(native_stores)
    longer = creation.request.model_copy(update={"messages": [Message.text("user", "a" * 200_000)]})
    with pytest.raises(RequestTooLarge, match=r"over the limit of 131072 \(prompt_bytes\)"):
        await application.prepare_recipient_creation(
            replace(creation, request=longer), context=CONTEXT
        )


async def test_several_long_requests_share_one_wait(stores, monkeypatch):
    use_text(monkeypatch, TEXTS["four-byte"])
    application, resolver, values = await public_setup(stores())
    receipts = [
        await application.accept_collaboration_request(
            values[4].model_copy(update={"operation": values[1].operation(f"target-{index}")}),
            context=resolver.context,
        )
        for index in range(3)
    ]
    for index, receipt in enumerate(receipts):
        await application.control_collaboration_request(
            RequestControl(
                operation=values[1].operation(f"cancel-{index}"),
                expected=receipt.expected,
                expected_revision=1,
                kind="cancel",
            ),
            context=resolver.context,
        )
    wait = wait_for(
        receipts[0],
        values[1],
        predicate="ALL_SETTLED",
        targets=tuple(receipt.expected for receipt in receipts),
    )
    await application.register_collaboration_wait(wait, context=resolver.context)
    observed = await application.observe_collaboration_wait(wait, context=resolver.context)
    assert observed.state == "elected" and observed.election.result == "settled"


async def test_stored_text_counts_against_the_owner_and_is_released_with_it(stores, monkeypatch):
    use_text(monkeypatch, TEXTS["four-byte"])
    operations = []
    setup = foundation.public_setup

    async def observed(store, **kwargs):
        values = await setup(store, **kwargs)
        operations.append((store, values[2][4].operation))
        return values

    monkeypatch.setattr(foundation, "public_setup", observed)
    store = stores()
    values = await foundation.setup(store)

    async def retained():
        async with store._transaction(values[1].binding.application_scope, write=False) as tx:
            return (await tx.get("anchors", ()))["retained_bytes"]

    before = await retained()
    await accept(store, values)
    assert await retained() - before > len(TEXTS["four-byte"].encode())
    await foundation.test_settled_request_namespace_can_be_pruned_in_small_batches(stores)
    assert await released_text(*operations[0]) == 0


async def test_short_requests_keep_their_released_form(stores, monkeypatch):
    use_text(monkeypatch, "a" * 2000)
    store = stores()
    values = await foundation.setup(store)
    accepted = await accept(store, values)
    request = accepted.receipt.expected.intent.request
    assert request == values[4] and request.content == "a" * 2000
    encoded = contract_bytes(request, redactor=REDACTOR)
    assert b'"content":"' + b"a" * 2000 + b'"' in encoded
    assert await released_text(store, values[4].operation) == 0


async def test_a_long_request_kept_whole_by_an_earlier_release_still_replays(stores, monkeypatch):
    from cayu.collaboration import _request_text

    use_text(monkeypatch, "a" * 8192)
    store = stores()
    application, resolver, values = await public_setup(store)
    with monkeypatch.context() as released:
        released.setattr(_request_text, "INLINE_COMMAND_BYTES", 64 * 1024)
        receipt = await application.accept_collaboration_request(
            values[4], context=resolver.context
        )
    assert receipt.expected.intent.request.content == "a" * 8192
    assert (
        await application.accept_collaboration_request(values[4], context=resolver.context)
        == receipt
    )
    read = application.read_collaboration_request_text
    assert await read(receipt.expected, context=resolver.context) == "a" * 8192
    closed = await application.control_collaboration_request(
        cancellation(receipt, values[1], revision=1), context=resolver.context
    )
    assert closed.state == "cancelled"


@pytest.mark.parametrize("close", [False, True], ids=["admitted", "cancelled"])
async def test_a_policy_digest_from_an_earlier_release_still_plans(
    native_stores, monkeypatch, close
):
    # Long enough to be kept apart now, and short enough to have been planned whole.
    use_text(monkeypatch, "a" * 4300, prompt=True)
    foundation_request = CollaborationRequest

    def short(**fields):
        return foundation_request(**{**fields, "content": "short"})

    monkeypatch.setattr(foundation, "CollaborationRequest", short)
    application, resolver, command, *_ = await fresh.scenario(native_stores)
    policy = application._request_coordinator._planning_policies[command.policy]
    whole = sha256(contract_bytes(policy, redactor=SecretRedactor())).hexdigest()
    assert planning_policy_commitment(policy, redactor=SecretRedactor()) != whole
    earlier = command.model_copy(update={"policy_sha256": whole})
    if close:
        # A policy kept whole needs no stored text, so stop at the recipient instead.
        async def unavailable(*args, **kwargs):
            raise CollaborationUnavailable("Recipient creation is unavailable.")

        with monkeypatch.context() as interrupted:
            interrupted.setattr(application, "create_recipient_session", unavailable)
            with pytest.raises(CollaborationUnavailable):
                await application.plan_collaboration_request(
                    earlier, context=resolver.recipient.context
                )
        found = await application.lookup_collaboration_plan(
            command, context=resolver.recipient.context
        )
        assert isinstance(found, ExactMatch) and found.receipt.state == "preparing"
        control = RequestPlanningControl(
            expected=command,
            expected_revision=found.receipt.revision,
            kind="cancelled",
            initiator=command.initiator,
        )
        # The control is kept with the plan's own command, whichever name closed it.
        with suppress(CollaborationUnavailable):
            await application.control_collaboration_plan(
                control, context=resolver.recipient.context
            )
        found = await application.lookup_collaboration_plan(
            command, context=resolver.recipient.context
        )
        assert isinstance(found, ExactMatch)
        assert found.receipt.control == control.model_copy(update={"expected": earlier})
        await cancelled_plan(
            application, earlier, resolver.recipient.context, revision=control.expected_revision
        )
        return
    admitted = await complete_plan(application, earlier, resolver.recipient.context)
    assert admitted.state == "admitted"
    kept = admitted.decision.preparation.request_json
    assert type(kept) is str and re.search("a{4300}", kept)
    # The commitment of the same policy, computed again by this version, names that plan.
    assert await complete_plan(application, command, resolver.recipient.context) == admitted
    found = await application.lookup_collaboration_plan(command, context=resolver.recipient.context)
    assert isinstance(found, ExactMatch) and found.receipt == admitted


PASSED = {
    "fresh": [
        ("evaluating", 0, 0),
        ("decided", 0, 0),
        ("preparing", 1, 1),
        ("preparing", 1, 0),
        ("preparing", 2, 1),
        ("admitted", 2, 0),
    ],
    "fork": [
        ("evaluating", 0, 0),
        ("decided", 0, 0),
        ("preparing", 1, 1),
        ("preparing", 2, 2),
        ("preparing", 2, 1),
        ("preparing", 2, 0),
        ("preparing", 3, 1),
        ("admitted", 3, 0),
    ],
    "continue": [
        ("evaluating", 0, 0),
        ("decided", 0, 0),
        ("preparing", 1, 1),
        ("admitted", 1, 0),
    ],
    "defer": [("evaluating", 0, 0), ("decided", 0, 0), ("deferred", 0, 0)],
    "decline": [("evaluating", 0, 0), ("decided", 0, 0), ("declined", 0, 0)],
}


@pytest.mark.parametrize("kind", list(PASSED))
async def test_a_plan_from_an_earlier_release_resumes_wherever_it_stopped(
    native_stores, monkeypatch, kind
):
    scenario = SCENARIOS.get(kind, prepared.scenario)
    application, resolver, command, *rest = await scenario(native_stores)
    if scenario is prepared.scenario:
        application.register_provider(rest[1], default=True)
        application.register_agent(AgentSpec(name="reviewer", model="model"))
    changes = {}
    if kind == "defer":
        timer = RequestPlanningTimer(not_before_ms=1, deadline_at_ms=command.deadline_at_ms)
        changes["default"] = RequestPlanningDefer(prerequisite=timer)
    elif kind == "decline":
        changes["default"] = RequestPlanningDecline(reason="unsupported_request")
    command, earlier = await with_earlier_commitment(application, command, **changes)
    context = resolver.recipient.context
    record, passed = await complete_plan_by_transitions(
        application, native_stores[0], earlier, command, context, monkeypatch
    )
    assert passed == PASSED[kind]
    assert record.receipt.command == earlier
    assert await complete_plan(application, command, context) == record
    assert await complete_plan(application, earlier, context) == record


async def test_a_lookup_checks_the_kept_policy_whichever_digest_names_it(
    native_stores, monkeypatch
):
    from cayu.collaboration._planning_store import names_retained_plan

    application, resolver, command, *_ = await fresh.scenario(native_stores)
    secret = "first private line\nsecond private line"
    command, earlier = await with_earlier_commitment(
        application,
        command,
        prompt=secret + "a" * 4300,
        default=RequestPlanningDecline(reason="unsupported_request"),
    )
    context = resolver.recipient.context
    record = await complete_plan(application, earlier, context)
    for name in (command, earlier):
        found = await application.lookup_collaboration_plan(name, context=context)
        assert isinstance(found, ExactMatch) and found.receipt == record
        assert names_retained_plan(name, record.receipt, redactor=REDACTOR)
    # Only the decoded prompt shows it: the record holds the prompt escaped twice.
    knows = SecretRedactor([secret])
    monkeypatch.setattr(application._request_coordinator, "_redactor", knows)
    for name in (command, earlier):
        found = await application.lookup_collaboration_plan(name, context=context)
        assert isinstance(found, ExactUnavailable)
        with pytest.raises(CollaborationContractError):
            names_retained_plan(name, record.receipt, redactor=knows)


@pytest.mark.parametrize("kind", ["fresh", "fork"])
async def test_a_registered_policy_must_hold_its_prompts(native_stores, monkeypatch, kind):
    use_text(monkeypatch, "a" * 9000, prompt=True)
    application, _, command, *_ = await SCENARIOS[kind](native_stores)
    registered = application._request_coordinator._registration
    policy = application._request_coordinator._planning_policies[command.policy]
    kept, prompts = stored_policy(policy, redactor=REDACTOR)
    assert prompts and planning_policy_commitment(kept, redactor=REDACTOR) == command.policy_sha256
    # A plan's own copy names a prompt that only its own request holds.
    with pytest.raises(CollaborationContractError, match="requires its complete prompts"):
        app(
            native_stores[0],
            application._participant_coordinator._registration,
            collaboration_requests=replace(registered, planning_policies=(kept,)),
        )


async def test_a_host_resumes_a_plan_from_an_earlier_release(native_stores, monkeypatch):
    from tests.core.test_collaboration_host_planning import drive_host_plan

    from cayu.collaboration._host_producer_recovery import read_admitted_producer_plan

    def stoppable(**fields):
        return CollaborationRequest(**{**fields, "cancellation": "stop"})

    monkeypatch.setattr(foundation, "CollaborationRequest", stoppable)
    application, resolver, command, *_ = await fresh.scenario(native_stores)
    command, earlier = await with_earlier_commitment(application, command)
    context = resolver.recipient.context
    monkeypatch.setattr(application._request_coordinator._owners, "observation_timeout", 180)

    async def unavailable(*args, **kwargs):
        raise CollaborationUnavailable("Recipient creation is unavailable.")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(application, "create_recipient_session", unavailable)
        with pytest.raises(CollaborationUnavailable):
            await application.plan_collaboration_request(earlier, context=context)
    record = await drive_host_plan(application, command, context)
    assert record.state == "admitted" and record.receipt.command == earlier
    admission = await application.recover_collaboration_admission(
        await application.inspect_collaboration_request(command.expected, context=context),
        context=context,
    )
    assert isinstance(admission, ExactMatch)

    async def read(expected):
        return await read_admitted_producer_plan(
            application, admission.receipt, context=context, expected_plan=expected
        )

    assert await read(command) == await read(earlier) == record
    another = command.model_copy(update={"expected_revision": command.expected_revision + 1})
    with pytest.raises(CollaborationUnavailable, match="another exact plan"):
        await read(another)
