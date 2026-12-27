"""A producer that answers but cannot save its workspace settles as a failed producer."""

import asyncio
import contextlib

import pytest
from tests.core.producer_export_scenario import completed_export_scenario
from tests.core.test_participant_identity import CONTEXT
from tests.core.test_participant_identity import app as make_app
from tests.core.test_peer_content import QualifiedPeerProvider
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_budget_refusal import authorize_execution
from tests.core.test_producer_output_contracts import output_scenario

from cayu import AgentSpec
from cayu.approvals import UserInputResponse
from cayu.collaboration import ParticipantLifecycleChange
from cayu.collaboration._contracts import MAX_EXCHANGED_TEXT_BYTES
from cayu.collaboration._producer_settlement import prepare_producer_cleanup
from cayu.collaboration.exports import SessionExportAccessContext
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.peer_content import PeerContentReference
from cayu.collaboration.requests import RequestControl
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments._completed_turn_copy_back import copy_back_outcome, note_workspace_saved
from cayu.environments.bindings import BoundWorkspace, WorkspaceBinding
from cayu.events import EventType
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._session_outcome_publication import SessionOutcomePublication
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import InterruptSessionRequest
from cayu.sessions._producer_checkpoint import attachment_operation_key, workspace_owed_key
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.tools.user_input import UserInputTool


class WorkspaceSaveBinding(WorkspaceBinding):
    """A completion-critical workspace whose save fails until ``saves`` is set."""

    def __init__(self):
        self.saves = False
        self.attempts = 0
        self.outcomes = []
        self.copied_back = False
        self.before_finalize = None

    async def bind(self, workspace, runner, **unused):
        return BoundWorkspace(workspace=workspace, runner=runner)

    async def finalize(self, bound, *, outcome=None, metadata=None):
        self.attempts += 1
        self.outcomes.append(outcome)
        if self.before_finalize is not None:
            await self.before_finalize()
        if not self.saves:
            raise RuntimeError("The workspace could not be published.")
        # Like a binding that copies edits back only from a completed run.
        self.copied_back = copy_back_outcome(outcome) == "completed"
        if self.copied_back:
            note_workspace_saved()
        return None

    def _completion_requires_successful_finalization(self, bound):
        return True

    def _completion_finalization_recovery_state(self, bound):
        return {"target": "one"}

    async def _recover_completion_finalization(
        self, workspace, runner, *, recovery_state, **unused
    ):
        assert recovery_state == {"target": "one"}
        return BoundWorkspace(workspace=workspace, runner=runner)


ENVIRONMENT = EnvironmentSpec(
    name="unsaved",
    execution_profile_identity=ExecutionProfileBehaviorIdentity(
        name="tests:unsaved-workspace", behavior_version="1", implementation_version="1"
    ),
)
ANSWER = (ModelStreamEvent.text_delta("answer"), ModelStreamEvent.completed())


async def answering_producer(
    native_stores,
    monkeypatch,
    binding,
    *,
    provider_events=ANSWER,
    tools=(),
    config=None,
    environment=None,
):
    (
        app,
        resolver,
        _admission,
        _provider,
        session,
        initialized,
        command,
        execution,
    ) = await output_scenario(
        native_stores,
        with_exports=True,
        provider_events=provider_events,
        tools=tools,
        config=config,
        environment=environment or Environment(ENVIRONMENT, binding=binding),
    )
    monkeypatch.setattr(app._request_coordinator._owners, "observation_timeout", 60)
    await app.register_producer_output(command, execution, context=resolver.recipient.context)
    authorize_execution(resolver)

    async def execute():
        return [
            event.type
            async for event in app.execute_producer_output(
                command, execution, context=CONTEXT, producer_context=resolver.recipient.context
            )
        ]

    execute.execution = execution
    return app, resolver, session, initialized, command, execute


async def another_worker(native_stores, monkeypatch, lost, binding):
    """Another worker over the same stores, and its provider."""
    worker = make_app(
        native_stores[2](),
        lost._participant_coordinator._registration,
        session_store=native_stores[1],
        budget_ledger=lost.budget_ledger,
        budget_binding_receiver=lost.budget_binding_receiver,
        enable_common_root_budget_binding=True,
        collaboration_requests=lost._request_coordinator._registration,
        session_exports=lost._session_export_coordinator.registration,
    )
    provider = QualifiedPeerProvider((), name="provider")
    worker.register_provider(provider, default=True)
    worker.register_environment(Environment(ENVIRONMENT, binding=binding), default=True)
    worker.register_agent(AgentSpec(name="reviewer", model="model", system_prompt="system"))
    await worker.initialize_collaboration()
    monkeypatch.setattr(worker._request_coordinator._owners, "observation_timeout", 60)
    return worker, provider


async def recovering_worker(
    native_stores, monkeypatch, lost, session, *, saves=False, binding=None
):
    """Recover the session in another worker over the same stores."""
    if binding is None:
        binding = WorkspaceSaveBinding()
        binding.saves = saves
    worker, provider = await another_worker(native_stores, monkeypatch, lost, binding)
    result = await worker.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=session.id), context=CONTEXT
    )
    assert not provider.requests
    return worker, result.actions


def cancel(initialized, command, revision):
    return RequestControl(
        operation=initialized.operation("cancel-unsaved-producer"),
        expected=command.admission.expected,
        expected_revision=revision,
        kind="cancel",
    )


async def obligations(app, command):
    return (
        await app.inspect_participant(command.admission.prepared.recipient, context=CONTEXT)
    ).outstanding_obligations


@pytest.mark.anyio
@pytest.mark.parametrize("closing", ["publish", "cancel"])
async def test_answer_without_saved_workspace_settles_as_failed(
    native_stores, monkeypatch, closing
):
    binding = WorkspaceSaveBinding()
    app, resolver, session, initialized, command, execute = await answering_producer(
        native_stores, monkeypatch, binding
    )
    events = await execute()
    assert EventType.INTERACTION_COMPLETED in events and events[-1] is EventType.SESSION_FAILED

    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "failed"
    if closing == "publish":
        disclosure = SessionExportAccessContext(
            principal=resolver.recipient.context.principal, mandate=resolver.recipient.context
        )
        elected = await app.publish_producer_outcome(command, context=disclosure)
        assert elected.command.outcome == "failed"
    else:
        request = await app.inspect_collaboration_request(
            command.admission.expected, context=resolver.sender.context
        )
        closed = await app.control_collaboration_request(
            cancel(initialized, command, request.revision), context=resolver.sender.context
        )
        assert closed.state == "cancelled"
        serviced = await app.service_producer_disposition(command, context=CONTEXT)
        assert serviced.disposition == "invocation_released"
    final = await app.settle_producer_output(command, context=CONTEXT)
    assert final.delivery == "excluded"
    inspection = await app.inspect_participant(
        command.admission.prepared.recipient, context=CONTEXT
    )
    assert inspection.outstanding_obligations == 0
    retired = await app.change_participant_lifecycle(
        ParticipantLifecycleChange(
            operation=initialized.operation("retire-unsaved-producer"),
            participant=inspection.participant.reference,
            expected_lifecycle_revision=inspection.participant.lifecycle_revision,
            state="retired",
        ),
        context=CONTEXT,
    )
    assert retired.participant.lifecycle == "retired"
    assert (await native_stores[1].load(session.id)).status == "failed"
    if closing == "publish":
        # The unsaved workspace stays owned for recovery, but one failed retry is
        # enough for a shutdown to report it.
        attempts = binding.attempts
        started = asyncio.get_running_loop().time()
        assert await app.drain_environment_cleanups(timeout_s=60) is False
        assert asyncio.get_running_loop().time() - started < 30
        assert binding.attempts == attempts + 1


@pytest.mark.anyio
@pytest.mark.parametrize("saved", ["after_cleanup", "during_cleanup"])
async def test_worker_lost_before_workspace_save_settles_after_recovery(
    native_stores, monkeypatch, saved
):
    lost_binding = WorkspaceSaveBinding()
    app, resolver, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, lost_binding
    )
    sessions = native_stores[1]
    saving, lost = asyncio.Event(), asyncio.Event()

    async def hang():
        saving.set()
        await lost.wait()

    lost_binding.before_finalize = hang
    running = asyncio.create_task(execute())
    try:
        await asyncio.wait_for(saving.wait(), 120)
        # The answer exists, but the session can still fail.
        assert (await sessions.load(session.id)).status == "running"
        with pytest.raises(CollaborationUnavailable):
            await app.retain_producer_completion(command, context=CONTEXT)

        worker, actions = await recovering_worker(native_stores, monkeypatch, app, session)
        assert actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert (await sessions.load(session.id)).status == "failed"

        completion = await worker.retain_producer_completion(command, context=CONTEXT)
        assert completion.output.disposition == "failed"
        disclosure = SessionExportAccessContext(
            principal=resolver.recipient.context.principal, mandate=resolver.recipient.context
        )
        elected = await worker.publish_producer_outcome(command, context=disclosure)
        assert elected.command.outcome == "failed"
        repaired = (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,)
        if saved == "during_cleanup":
            # The source accepts the unsaved invocation, then the save succeeds.
            await prepare_producer_cleanup(worker, command)
            _, actions = await recovering_worker(
                native_stores, monkeypatch, app, session, saves=True
            )
            assert actions == repaired
        final = await worker.settle_producer_output(command, context=CONTEXT)
        assert final.delivery == "excluded"
        if saved == "after_cleanup":
            # Settling the producer must not give up the only copy of its workspace.
            _, actions = await recovering_worker(
                native_stores, monkeypatch, app, session, saves=True
            )
            assert actions == repaired
        assert await worker.settle_producer_output(command, context=CONTEXT) == final
        # The lost worker never returned. Repeating its execution call runs nothing
        # and settles the execution permit it left behind.
        with pytest.raises(ExecutionProfileMismatchError):
            async for _ in worker.execute_producer_output(
                command,
                execute.execution,
                context=CONTEXT,
                producer_context=resolver.recipient.context,
            ):
                pass
        assert await obligations(worker, command) == 0
    finally:
        lost.set()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.anyio
async def test_interrupted_workspace_save_settles_as_stopped(native_stores, monkeypatch):
    binding = WorkspaceSaveBinding()
    app, resolver, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, binding
    )
    saving, never = asyncio.Event(), asyncio.Event()

    async def hang():
        saving.set()
        await never.wait()

    binding.before_finalize = hang
    running = asyncio.create_task(execute())
    await asyncio.wait_for(saving.wait(), 120)
    async for _ in app.interrupt_session(
        InterruptSessionRequest(session_id=session.id, reason="stop")
    ):
        pass
    await running
    assert (await native_stores[1].load(session.id)).status == "interrupted"

    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "stopped"
    disclosure = SessionExportAccessContext(
        principal=resolver.recipient.context.principal, mandate=resolver.recipient.context
    )
    await app.publish_producer_outcome(command, context=disclosure)
    await app.settle_producer_output(command, context=CONTEXT)
    assert await obligations(app, command) == 0


@pytest.mark.anyio
@pytest.mark.parametrize("event", ["stored", "lost"])
async def test_a_stop_from_another_process_during_the_save_keeps_the_answer(
    native_stores, monkeypatch, event
):
    sessions, binding = native_stores[1], WorkspaceSaveBinding()
    binding.saves = True
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, binding
    )
    other, _ = await another_worker(native_stores, monkeypatch, app, WorkspaceSaveBinding())
    stops, unresolved = [], []

    async def stop():
        async for _ in other.interrupt_session(
            InterruptSessionRequest(session_id=session.id, reason="stop")
        ):
            pass

    async def stop_during_the_save():
        stops.append(asyncio.create_task(stop()))
        async with asyncio.timeout(60):
            while (await sessions.load(session.id)).status == "running":
                await asyncio.sleep(0.01)

    binding.before_finalize = stop_during_the_save
    emit, publish = (
        RuntimeEventWriter.emit,
        SessionOutcomePublication._publish_stop_over_completion,
    )

    async def lose(writer, stored, *args, **kwargs):
        if event == "lost" and stored.type is EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED:
            raise OSError("the event could not be stored")
        return await emit(writer, stored, *args, **kwargs)

    async def publish_stop(publication, *args):
        # The save alone decides nothing, also not once the status says ``interrupted``: only
        # the stop's own event ends the session.
        load = type(sessions).load

        async def load_interrupted(store, session_id):
            return (await load(store, session_id)).model_copy(
                update={"status": SessionStatus.INTERRUPTED}
            )

        for read in (load, load_interrupted):
            with monkeypatch.context() as patch, pytest.raises(CollaborationUnavailable):
                patch.setattr(type(sessions), "load", read)
                await app.retain_producer_completion(command, context=CONTEXT)
        unresolved.append(True)
        async for published in publish(publication, *args):
            yield published

    monkeypatch.setattr(RuntimeEventWriter, "emit", lose)
    monkeypatch.setattr(SessionOutcomePublication, "_publish_stop_over_completion", publish_stop)
    await execute()
    await asyncio.gather(*stops)
    assert unresolved == [True]
    assert (await sessions.load(session.id)).status == "interrupted"
    assert binding.outcomes == ["completed"] and binding.copied_back
    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "answer"


@pytest.mark.anyio
@pytest.mark.parametrize("settled", ["unsaved", "never_published"])
async def test_answer_is_unresolved_until_its_interaction_settles(
    native_stores, monkeypatch, settled
):
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, WorkspaceSaveBinding()
    )
    sessions = native_stores[1]
    retain = type(sessions)._retain_native_producer_output
    early = []

    async def retain_then_observe(store, *args, **kwargs):
        output = await retain(store, *args, **kwargs)
        if output is not None and not early:
            early.extend(
                await asyncio.gather(
                    app.retain_producer_completion(command, context=CONTEXT),
                    return_exceptions=True,
                )
            )
            if settled == "never_published":
                raise RuntimeError("The interaction could not be published.")
        return output

    monkeypatch.setattr(type(sessions), "_retain_native_producer_output", retain_then_observe)
    await execute()
    assert [type(value) for value in early] == [CollaborationUnavailable]
    assert (await sessions.load(session.id)).status == "failed"
    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "failed"


@pytest.mark.anyio
@pytest.mark.parametrize("resumed", ["answers", "fails"])
async def test_resumed_producer_without_saved_workspace_settles_as_failed(
    native_stores, monkeypatch, resumed
):
    binding = WorkspaceSaveBinding()
    # A pause ends the run too, so its save has to succeed.
    binding.saves = True
    question = ModelStreamEvent.tool_call(
        name="ask_user", id="question", arguments={"question": "Continue?"}
    )
    app, resolver, session, _, command, execute = await answering_producer(
        native_stores,
        monkeypatch,
        binding,
        provider_events=(
            (question, ModelStreamEvent.completed()),
            ANSWER
            if resumed == "answers"
            else (ModelStreamEvent.error("The model failed."), ModelStreamEvent.completed()),
        ),
        tools=(UserInputTool(),),
    )
    await execute()
    sessions = native_stores[1]
    admitted = (await sessions.load(session.id)).run_epoch
    pending = await sessions.query_events(
        EventQuery(session_id=session.id, event_types=(EventType.SESSION_AWAITING_USER_INPUT,))
    )
    binding.saves = False
    # A resumed run that keeps an unsaved workspace also reports, after its last
    # event, that it could not release its run fence.
    with contextlib.suppress(RuntimeError):
        async for _ in app.resolve_user_input(
            UserInputResponse(
                session_id=session.id, input_id=pending[0].event.payload["input_id"], answer="yes"
            ),
            context=CONTEXT,
        ):
            pass
    failed = await sessions.load(session.id)
    assert failed.status == "failed" and failed.run_epoch > admitted

    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "failed"
    assert completion.output.run_epoch == failed.run_epoch
    disclosure = SessionExportAccessContext(
        principal=resolver.recipient.context.principal, mandate=resolver.recipient.context
    )
    elected = await app.publish_producer_outcome(command, context=disclosure)
    assert elected.command.outcome == "failed"
    if resumed == "answers":
        await app.settle_producer_output(command, context=CONTEXT)
        assert await obligations(app, command) == 0


@pytest.mark.anyio
async def test_long_answer_is_delivered_once_its_workspace_is_saved(native_stores, monkeypatch):
    binding = WorkspaceSaveBinding()
    binding.saves = True
    answer = "x" * MAX_EXCHANGED_TEXT_BYTES
    values, context = await completed_export_scenario(
        native_stores,
        monkeypatch,
        visible_text=answer,
        output_bytes=MAX_EXCHANGED_TEXT_BYTES,
        environment=Environment(EnvironmentSpec(name="unsaved"), binding=binding),
    )
    app, _, _, _, session, _, command, _ = values
    owed = workspace_owed_key(attachment_operation_key(command))
    assert await native_stores[1].load_session_operation(session.id, owed) is not None
    assert binding.attempts == 1

    destination = command.destinations[0]
    exported = await app.export_producer_output(command, destination.operation, context=context)
    assert await app.read_session_export(exported.request, context=context) == {"text": answer}
    elected = await app.publish_producer_outcome(
        command, destination=destination.operation, context=context
    )
    assert elected.command.outcome == "answered"
    source = await app.lookup_session_export(exported.request, context=context)
    reference = PeerContentReference.of(answer)
    policy = app._session_export_coordinator.registration.policy
    policy.register_export(
        source.receipt,
        payload_sha256=reference.content_sha256,
        consumer_id=destination.recipient.participant_id,
    )
    policy.allowed_receipts.add(command.operation.caller_key)
    delivered = await app.deliver_producer_output(command, destination.operation, context=context)
    assert delivered.receipt.status == "appended"
    assert delivered.receipt.occurrence.payload == reference


@pytest.mark.anyio
async def test_session_with_saved_workspace_can_be_deleted_after_settlement(
    native_stores, monkeypatch
):
    binding = WorkspaceSaveBinding()
    binding.saves = True
    app, resolver, session, initialized, command, execute = await answering_producer(
        native_stores, monkeypatch, binding
    )
    assert (await execute())[-1] is EventType.SESSION_COMPLETED
    completion = await app.retain_producer_completion(command, context=CONTEXT)
    assert completion.output.disposition == "answer"
    request = await app.inspect_collaboration_request(
        command.admission.expected, context=resolver.sender.context
    )
    await app.control_collaboration_request(
        cancel(initialized, command, request.revision), context=resolver.sender.context
    )
    await app.service_producer_disposition(command, context=CONTEXT)
    final = await app.settle_producer_output(command, context=CONTEXT)
    assert final.delivery == "excluded"
    # The erasure check is the released one, so a rolled-back worker accepts this too.
    owed = workspace_owed_key(attachment_operation_key(command))
    assert await native_stores[1].load_session_operation(session.id, owed) is not None
    await native_stores[1].delete_session(session.id)
    assert await native_stores[1].load(session.id) is None
