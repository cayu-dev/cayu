"""A FORK recipient answers with its own output, never with the history it inherited."""

from functools import partial

import pytest
from pydantic import ValidationError
from tests.core import test_producer_output_contracts as contracts
from tests.core.producer_export_scenario import completed_export_scenario
from tests.core.producer_fork_scenario import SOURCE_ANSWER
from tests.core.test_participant_identity import CONTEXT
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_budget_refusal import authorize_execution

from cayu.collaboration import ProducerOutputProposal, ProducerOutputRegistration
from cayu.collaboration._contracts import MAX_EXCHANGED_TEXT_BYTES
from cayu.collaboration._host_producer_recovery import recover_planned_execution
from cayu.collaboration._session_export_store import source_digest
from cayu.collaboration.access import CollaborationAccessDenied
from cayu.collaboration.exports import SessionExportAccessContext
from cayu.collaboration.prepared_admission import ForkRecipientAdmissionTarget
from cayu.collaboration.requests import RequestAdmissionCommand
from cayu.events import EventType
from cayu.providers.base import ModelStreamEvent
from cayu.sessions import EventQuery, TranscriptQuery

pytestmark = pytest.mark.anyio

OWN_ANSWER = "the fork's own answer"


@pytest.fixture
def fork_scenarios(monkeypatch):
    """Run an existing producer journey with a FORK recipient in place of a FRESH one."""
    from tests.core import (
        test_producer_rebound_terminal as rebound,
    )
    from tests.core import (
        test_producer_stream_abandonment as abandonment,
    )

    forked = partial(contracts.output_scenario, fork=True)
    for module in (contracts, rebound, abandonment):
        monkeypatch.setattr(module, "output_scenario", forked)


async def inherited_answer(sessions, session_id):
    """The source's answer, as the row the fork starts with."""
    records = (await sessions.query_transcript(TranscriptQuery(session_id=session_id))).records
    (row,) = [
        record
        for record in records
        if record.message.role == "assistant"
        and any(getattr(part, "text", None) == SOURCE_ANSWER for part in record.message.content)
    ]
    return row, records


async def interaction_result(sessions, session_id, kind):
    (record,) = await sessions.query_events(EventQuery(session_id=session_id, event_type=kind))
    return tuple(record.event.payload[f"result_transcript_{edge}"] for edge in ("start", "end"))


def export_context(resolver):
    return SessionExportAccessContext(
        principal=resolver.recipient.context.principal, mandate=resolver.recipient.context
    )


@pytest.mark.parametrize("planned", [False, True])
async def test_fork_answer_names_only_the_forks_own_row(native_stores, monkeypatch, planned):
    values, context = await completed_export_scenario(
        native_stores, monkeypatch, visible_text=OWN_ANSWER, planned=planned, fork=True
    )
    app, resolver, admission, provider, session, _, proposal, execution = values
    sessions = native_stores[1]
    assert isinstance(proposal.admission.prepared.target, ForkRecipientAdmissionTarget)
    inherited, records = await inherited_answer(sessions, session.id)
    own = records[-1]
    assert own.index > inherited.index
    # The model saw the inherited answer; it is still not this session's output.
    assert SOURCE_ANSWER in provider.requests[0].model_dump_json()

    output = (await app.retain_producer_completion(proposal, context=CONTEXT)).output
    assert output.source_indices == (own.index,)
    assert output.source_commitment == "sha256:" + source_digest((own,))
    # Both rows carry this interaction's ID, so the ID alone cannot tell them apart.
    assert inherited.interaction_id == own.interaction_id == output.interaction_id
    assert await interaction_result(sessions, session.id, EventType.INTERACTION_COMPLETED) == (
        own.index,
        own.index,
    )

    destination = proposal.destinations[0]
    exported = await app.export_producer_output(proposal, destination.operation, context=context)
    assert exported.request.source_indices == (own.index,)
    projector = app._session_export_coordinator.projectors[destination.projector]
    assert projector.calls == 1
    elected = await app.publish_producer_outcome(
        proposal, destination=destination.operation, context=context
    )
    assert elected.command.outcome == "answered"
    for value in (output, exported, elected):
        assert SOURCE_ANSWER not in value.model_dump_json()

    if planned:
        # The plan keeps only the new input, and its source view is already released.
        admitted = await app.collaboration_admission_reader().lookup(
            admission, context=resolver.recipient.context
        )
        recovered = await recover_planned_execution(
            app, admitted.receipt, context=resolver.recipient.context
        )
        assert recovered.request.messages == execution.request.messages
        assert recovered.request.session_id == session.id


@pytest.mark.parametrize(
    "answer", [OWN_ANSWER, "x" * MAX_EXCHANGED_TEXT_BYTES], ids=["short", "long"]
)
async def test_fork_answer_is_delivered_to_the_requesting_session(
    native_stores, monkeypatch, answer
):
    from tests.core import test_producer_public_flow as public_flow

    monkeypatch.setattr(
        public_flow, "completed_export_scenario", partial(completed_export_scenario, fork=True)
    )
    await public_flow.test_public_producer_output_reaches_recipient_provider_without_private_parts(
        native_stores, monkeypatch, False, answer
    )


async def test_fork_closed_before_its_session_starts_has_no_result(native_stores):
    values = await contracts.output_scenario(native_stores, with_exports=True, fork=True)
    app, resolver, _, provider, session, _, proposal, execution = values
    calls = len(provider.requests)
    await app.register_producer_output(proposal, execution, context=resolver.recipient.context)
    authorize_execution(resolver)
    stream = app.execute_producer_output(
        proposal, execution, context=CONTEXT, producer_context=resolver.recipient.context
    )
    async for event in stream:
        if event.type is EventType.INTERACTION_STARTED:
            break
    await stream.aclose()
    assert len(provider.requests) == calls
    # The input is now in the transcript twice, and both copies hold the inherited answer.
    assert await interaction_result(
        native_stores[1], session.id, EventType.INTERACTION_INTERRUPTED
    ) == (None, None)


@pytest.mark.parametrize("ending", ["empty", "error"])
async def test_fork_without_an_answer_does_not_fall_back_to_the_inherited_one(
    native_stores, monkeypatch, ending
):
    values = await contracts.output_scenario(native_stores, with_exports=True, fork=True)
    app, resolver, _, provider, session, _, proposal, execution = values
    monkeypatch.setattr(app._request_coordinator._owners, "observation_timeout", 60)
    provider._batches = (
        (
            *(
                (ModelStreamEvent.error("failed", cause=ValueError("failed")),)
                if ending == "error"
                else ()
            ),
            ModelStreamEvent.completed(),
        ),
    )
    await app.register_producer_output(proposal, execution, context=resolver.recipient.context)
    authorize_execution(resolver)
    try:
        async for _ in app.execute_producer_output(
            proposal, execution, context=CONTEXT, producer_context=resolver.recipient.context
        ):
            pass
    except Exception:
        assert ending == "error"
    sessions = native_stores[1]
    await inherited_answer(sessions, session.id)
    output = (await app.retain_producer_completion(proposal, context=CONTEXT)).output
    assert output.disposition == ("failed" if ending == "error" else "empty")
    assert output.source_indices == () and output.source_commitment is None
    kind = EventType.INTERACTION_FAILED if ending == "error" else EventType.INTERACTION_COMPLETED
    assert await interaction_result(sessions, session.id, kind) == (None, None)
    elected = await app.publish_producer_outcome(proposal, context=export_context(resolver))
    assert elected.command.outcome == "failed" and elected.command.export is None
    settled = await app.settle_producer_output(proposal, context=CONTEXT)
    assert settled.delivery == "excluded"
    await sessions.delete_session(session.id)
    assert await app.settle_producer_output(proposal, context=CONTEXT) == settled


async def test_fork_with_resources_is_refused(native_stores):
    values = await contracts.output_scenario(native_stores, fork=True)
    app, resolver, _, provider, _, _, proposal, execution = values
    target = proposal.admission.prepared.target
    adopted = {
        "owner": target.creation.receiving_owner.model_dump(mode="json"),
        "operation": proposal.operation.model_dump(mode="json"),
        "template_commitment": "sha256:" + "0" * 64,
        "transfer_commitment": "sha256:" + "0" * 64,
        "preparation_commitment": "sha256:" + "0" * 64,
    }
    data = proposal.model_dump(mode="json")
    data["admission"]["prepared"]["target"]["resources"] = [adopted]
    with pytest.raises(ValidationError, match="resource-free prepared FRESH or FORK"):
        ProducerOutputRegistration.model_validate(data)
    with pytest.raises(CollaborationAccessDenied, match="resource-free FRESH or FORK"):
        await app.prepare_producer_output(
            ProducerOutputProposal(
                operation=proposal.operation,
                admission=RequestAdmissionCommand.model_validate(data["admission"]),
                binding_incarnation=proposal.binding_incarnation,
                limits=proposal.limits,
                destinations=proposal.destinations,
            ),
            execution,
            context=resolver.recipient.context,
        )
    assert not provider.requests


@pytest.mark.parametrize("gate", ["input", "approval"])
async def test_fork_pauses_for_a_person_and_then_answers(
    native_stores, monkeypatch, fork_scenarios, gate
):
    await contracts.test_producer_human_pause_is_not_failure(native_stores, gate, monkeypatch)


@pytest.mark.parametrize(
    ("termination", "gate", "closure"),
    [
        ("failure", "input", "cancel"),
        ("stop", "input", "cancel"),
        ("stop_paused", "input", "cancel"),
        ("stop_paused", "approval", "expire"),
    ],
)
async def test_fork_ends_after_a_pause(
    native_stores, monkeypatch, fork_scenarios, termination, gate, closure
):
    from tests.core.test_producer_rebound_terminal import (
        test_rebound_producer_terminal_and_progress,
    )

    await test_rebound_producer_terminal_and_progress(
        native_stores, monkeypatch, termination, gate, closure
    )


@pytest.mark.parametrize("termination", ["close", "cancel"])
async def test_fork_stream_abandonment_keeps_cleanup_owned(
    native_stores, monkeypatch, fork_scenarios, termination
):
    from tests.core.test_producer_stream_abandonment import (
        test_public_producer_stream_close_after_dispatch_keeps_cleanup_owned,
    )

    await test_public_producer_stream_close_after_dispatch_keeps_cleanup_owned(
        native_stores, monkeypatch, termination
    )


async def test_cancel_before_launch_excludes_the_fork(native_stores, monkeypatch, fork_scenarios):
    await contracts.test_cancelled_control_retains_native_exclusion_owner(
        native_stores, monkeypatch, "exclude"
    )


@pytest.mark.parametrize(
    ("before_output", "recovery_mode", "human_gate"),
    [(False, "complete", False), (True, "host", False), (True, "complete", True)],
)
async def test_another_process_recovers_the_fork(
    tmp_path, request, before_output, recovery_mode, human_gate
):
    from tests.core.test_producer_native_recovery import (
        test_sigkill_producer_native_recovery_settles_original_invocation,
    )

    await test_sigkill_producer_native_recovery_settles_original_invocation(
        "sqlite", before_output, recovery_mode, human_gate, tmp_path, request, fork=True
    )
