"""Input queued behind an answer ends its session, but doesn't take the answer back."""

import asyncio
import contextlib

import pytest
from tests.core._execution_profile_fixtures import versioned_test_provider_identity
from tests.core.producer_export_scenario import completed_export_scenario
from tests.core.test_participant_identity import CONTEXT
from tests.core.test_peer_content import QualifiedPeerProvider
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_unsaved_workspace import (
    ENVIRONMENT,
    WorkspaceSaveBinding,
    answering_producer,
    recovering_worker,
)
from tests.environments.test_aws_lambda_microvm_factory import (
    REGION,
    LambdaWorld,
    _identity,
    call,
)

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.configuration import CayuConfig
from cayu.egress.transitions import _EGRESS_AUTHORITY_PARKED_OUTCOME
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments.aws_lambda_microvm import LambdaMicroVMLifecycleBinding
from cayu.environments.bindings import SyncBinding
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.runners import LambdaMicroVMRunner
from cayu.runtime import _completed_producer_turn as completed_turn
from cayu.runtime import _producer_output_store as native
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.runtime._session_interruption_cleanup import SessionInterruptionCleanup
from cayu.sessions import InterruptSessionRequest
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.messaging import (
    EnqueueSessionMessageRequest,
    SessionMessageDeliveryMode,
    SessionMessageQuery,
)
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.tools import Tool, ToolResult, ToolSpec
from cayu.workspaces import LocalWorkspace

REPAIRED = (IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,)
QUEUED = "producer_completed_with_queued_messages"


def queue_behind_answer(monkeypatch, *, before=lambda: None):
    """Queue a message just before the answer is retained."""
    execute, retain = CayuApp.execute_producer_output, native.retain_native_output
    executing = []

    def remember(app, *args, **kwargs):
        executing.append(app)
        return execute(app, *args, **kwargs)

    async def queue_first(store, session_id, **kwargs):
        before()
        await executing[0].enqueue_session_message(
            EnqueueSessionMessageRequest(
                session_id=session_id,
                idempotency_key="behind-the-answer",
                content="Read this in your next turn.",
                delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
            )
        )
        return await retain(store, session_id, **kwargs)

    monkeypatch.setattr(CayuApp, "execute_producer_output", remember)
    monkeypatch.setattr(native, "retain_native_output", queue_first)


async def interruptions(sessions, session):
    records = await sessions.query_events(
        EventQuery(session_id=session.id, event_types=(EventType.SESSION_INTERRUPTED,))
    )
    return [record.event.payload for record in records]


async def assert_still_queued(sessions, session):
    assert (await sessions.load(session.id)).status == "interrupted"
    queue = await sessions.inspect_session_messages(SessionMessageQuery(session_id=session.id))
    assert [record.status.value for record in queue.records] == ["queued"]


async def disposition(app, command):
    return (await app.retain_producer_completion(command, context=CONTEXT)).output.disposition


class OutcomeRecordingSync(SyncBinding):
    """An application's own binding, which knows only the documented outcomes."""

    def __init__(self, **options):
        super().__init__(**options)
        self.outcomes = []

    async def finalize(self, bound, *, outcome=None, metadata=None):
        self.outcomes.append(outcome)
        return await super().finalize(bound, outcome=outcome, metadata=metadata)


def park_for_egress_adoption(monkeypatch):
    """Finalize as if the session's sandbox were parked for a new egress authority."""
    finalize = EnvironmentLifecycle._finalize_binding_with_disposal_checkpoint

    async def finalize_parked(lifecycle, *args, outcome, **kwargs):
        return await finalize(lifecycle, *args, outcome=_EGRESS_AUTHORITY_PARKED_OUTCOME, **kwargs)

    monkeypatch.setattr(
        EnvironmentLifecycle, "_finalize_binding_with_disposal_checkpoint", finalize_parked
    )


@pytest.mark.anyio
@pytest.mark.parametrize("parked", [False, True])
async def test_answer_with_queued_input_is_delivered_with_its_edits(
    native_stores, monkeypatch, tmp_path, parked
):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    queue_behind_answer(monkeypatch, before=lambda: (target / "edit.txt").write_text("edited"))
    if parked:
        park_for_egress_adoption(monkeypatch)
    binding = OutcomeRecordingSync(
        target_workspace=LocalWorkspace(target, workspace_id="target"), sync_back="on_success"
    )
    values, context = await completed_export_scenario(
        native_stores,
        monkeypatch,
        visible_text="answer",
        environment=Environment(
            EnvironmentSpec(name="synced"),
            workspace=LocalWorkspace(source, workspace_id="source"),
            binding=binding,
        ),
    )
    app, _, _, _, session, _, command, _ = values
    assert (source / "edit.txt").read_text() == "edited"
    # The sandbox still follows its session, which waits for its queued input.
    assert binding.outcomes == [_EGRESS_AUTHORITY_PARKED_OUTCOME if parked else "interrupted"]
    assert await disposition(app, command) == "answer"
    destination = command.destinations[0].operation
    exported = await app.export_producer_output(command, destination, context=context)
    assert await app.read_session_export(exported.request, context=context) == {"text": "answer"}
    elected = await app.publish_producer_outcome(command, destination=destination, context=context)
    assert elected.command.outcome == "answered"
    await assert_still_queued(native_stores[1], session)


@pytest.mark.anyio
@pytest.mark.parametrize("saves", [True, False])
@pytest.mark.parametrize("last_step", [False, True])
async def test_workspace_save_decides_answer_with_queued_input(
    native_stores, monkeypatch, saves, last_step
):
    binding = WorkspaceSaveBinding()
    binding.saves = saves
    queue_behind_answer(monkeypatch)
    app, _, session, _, command, execute = await answering_producer(
        native_stores,
        monkeypatch,
        binding,
        config=CayuConfig.model_validate({"run": {"max_steps": 1}}) if last_step else None,
    )
    # An unsaved workspace also keeps its run fence, which the run reports at its end.
    with contextlib.nullcontext() if saves else contextlib.suppress(RuntimeError):
        await execute()
    (ended,) = await interruptions(native_stores[1], session)
    if last_step:
        assert (ended["interruption_type"], ended["limit"]) == ("limit_reached", "model_steps")
    else:
        assert ended["reason"] == QUEUED
    assert await disposition(app, command) == ("answer" if saves else "stopped")
    if not saves:
        # A later save keeps the edits. It can't bring back an answer reported as lost.
        binding.saves = True
        assert await app.drain_environment_cleanups(timeout_s=60) is True
        assert await disposition(app, command) == "stopped"
    assert set(binding.outcomes) == {"interrupted"} and binding.copied_back
    await assert_still_queued(native_stores[1], session)


@pytest.mark.anyio
@pytest.mark.parametrize("recovery", ["saves", "fails", "finishes_disposal"])
async def test_recovery_saves_workspace_of_answer_with_queued_input(
    native_stores, monkeypatch, recovery
):
    lost_binding = WorkspaceSaveBinding()
    queue_behind_answer(monkeypatch)
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, lost_binding
    )
    saving, lost = asyncio.Event(), asyncio.Event()

    async def hang():
        saving.set()
        await lost.wait()

    lost_binding.before_finalize = hang
    running = asyncio.create_task(execute())
    try:
        await asyncio.wait_for(saving.wait(), 120)
        # The session is already interrupted, but nothing tells yet how the save ends.
        await assert_still_queued(native_stores[1], session)
        with pytest.raises(CollaborationUnavailable):
            await disposition(app, command)

        binding = WorkspaceSaveBinding()
        binding.saves = recovery != "fails"
        if recovery == "finishes_disposal":
            # The lost worker had copied the edits back and was removing its container.
            async def disposed(*args, **kwargs):
                return True

            monkeypatch.setattr(EnvironmentLifecycle, "recover_completion_disposal", disposed)
        worker, actions = await recovering_worker(
            native_stores, monkeypatch, app, session, binding=binding
        )
        if recovery == "fails":
            assert actions == (IncompleteSessionRecoveryAction.FAILED,)
            assert await disposition(worker, command) == "stopped"
            binding = WorkspaceSaveBinding()
            binding.saves = True
            worker, actions = await recovering_worker(
                native_stores, monkeypatch, app, session, binding=binding
            )
        assert actions == REPAIRED
        assert binding.outcomes == ([] if recovery == "finishes_disposal" else ["interrupted"])
        assert binding.copied_back is (recovery != "finishes_disposal")
        (ended,) = await interruptions(native_stores[1], session)
        assert ended["reason"] == QUEUED and ended["recovered"] is True
        assert await disposition(worker, command) == (
            "stopped" if recovery == "fails" else "answer"
        )
        await assert_still_queued(native_stores[1], session)
    finally:
        lost.set()
        await asyncio.gather(running, return_exceptions=True)


class Look(Tool):
    spec = ToolSpec(name="look", description="Look.", input_schema={"type": "object"})

    async def run(self, ctx, args):
        return ToolResult(content="Seen.")


async def drain(stream):
    async for _ in stream:
        pass


async def request_stop(app, session, reason):
    async for _ in app.interrupt_session(
        InterruptSessionRequest(session_id=session.id, reason=reason)
    ):
        pass


def before_interruption(monkeypatch, step):
    """Run ``step`` after the turn completed and before its session is interrupted."""
    handle = SessionInterruptionCleanup.handle_session_interrupted_preserving_failure

    async def handle_after(cleanup, **kwargs):
        await step()
        return await handle(cleanup, **kwargs)

    monkeypatch.setattr(
        SessionInterruptionCleanup, "handle_session_interrupted_preserving_failure", handle_after
    )


@pytest.mark.anyio
async def test_worker_lost_before_the_save_leaves_no_answer(native_stores, monkeypatch):
    # Without a finalization marker, recovery needs the same provider and environment.
    monkeypatch.setattr(
        QualifiedPeerProvider,
        "execution_profile_identity",
        property(versioned_test_provider_identity),
        raising=False,
    )
    queue_behind_answer(monkeypatch)
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, WorkspaceSaveBinding()
    )
    interrupted, lost = asyncio.Event(), asyncio.Event()

    async def hang(*args, **kwargs):
        interrupted.set()
        await lost.wait()

    monkeypatch.setattr(app._environment_lifecycle, "finalize_terminal_event", hang)
    running = asyncio.create_task(execute())
    try:
        await asyncio.wait_for(interrupted.wait(), 120)
        binding = WorkspaceSaveBinding()
        binding.saves = True
        worker, _ = await recovering_worker(
            native_stores, monkeypatch, app, session, binding=binding
        )
        # Nothing recorded how to reconnect the workspace, so it was not saved.
        assert binding.attempts == 0
        assert await disposition(worker, command) == "stopped"
        await assert_still_queued(native_stores[1], session)
    finally:
        lost.set()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("requested", "reason"),
    [("before_the_save", "stop"), ("before_the_save", QUEUED), ("during_the_save", "stop")],
)
async def test_operator_stop_of_answer_with_queued_input(
    native_stores, monkeypatch, requested, reason
):
    binding = WorkspaceSaveBinding()
    binding.saves = True
    queue_behind_answer(monkeypatch)
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, binding
    )
    stops = []

    async def stop():
        stops.append(asyncio.create_task(request_stop(app, session, reason)))
        if requested == "before_the_save":
            async with asyncio.timeout(60):
                while (await native_stores[1].load(session.id)).status == "running":
                    await asyncio.sleep(0.01)
        else:
            await asyncio.sleep(0.2)

    if requested == "before_the_save":
        before_interruption(monkeypatch, stop)
    else:
        binding.before_finalize = stop
    await execute()
    await asyncio.gather(*stops)
    (ended,) = await interruptions(native_stores[1], session)
    if requested == "before_the_save":
        assert ended["reason"] == reason
    else:
        # The session was interrupted before the request, which found nothing to stop.
        assert ended["reason"] == QUEUED
    assert binding.outcomes == ["interrupted"] and binding.copied_back
    assert await disposition(app, command) == "answer"
    await assert_still_queued(native_stores[1], session)


@pytest.mark.anyio
@pytest.mark.parametrize("lost", ["before_the_save", "during_the_save", "half_published"])
async def test_recovery_of_a_stopped_answer_ends_as_its_worker_would_have(
    native_stores, monkeypatch, lost
):
    """An operator's stop after the answer keeps it, whoever publishes the stop."""
    monkeypatch.setattr(
        QualifiedPeerProvider,
        "execution_profile_identity",
        property(versioned_test_provider_identity),
        raising=False,
    )
    sessions = native_stores[1]
    lost_binding = WorkspaceSaveBinding()
    lost_binding.saves = True
    queue_behind_answer(monkeypatch)
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, lost_binding
    )
    reached, never, stops = asyncio.Event(), asyncio.Event(), []

    async def hang(*args, **kwargs):
        reached.set()
        await never.wait()

    async def stop():
        stops.append(asyncio.create_task(request_stop(app, session, "stop")))
        async with asyncio.timeout(60):
            while (await sessions.load(session.id)).status == "running":
                await asyncio.sleep(0.01)

    before_interruption(monkeypatch, stop)
    if lost == "before_the_save":
        monkeypatch.setattr(app._environment_lifecycle, "finalize_terminal_event", hang)
    elif lost == "during_the_save":
        lost_binding.before_finalize = hang
    else:
        transition = type(sessions).transition_status_and_checkpoint

        async def write(store, session_id, *, to_status, **kwargs):
            if to_status == "interrupted" and not reached.is_set():
                await hang()
            return await transition(store, session_id, to_status=to_status, **kwargs)

        monkeypatch.setattr(type(sessions), "transition_status_and_checkpoint", write)
    running = asyncio.create_task(execute())
    try:
        await asyncio.wait_for(reached.wait(), 120)
        assert (await sessions.load(session.id)).status == "interrupting"
        checkpoint = await sessions.load_checkpoint(session.id)
        marker = checkpoint.get("pending_completion_finalization")
        assert (marker is not None) is (lost == "during_the_save")
        assert marker is None or marker[completed_turn.TURN_COMPLETED_KEY] is True
        if lost == "half_published":
            # The lost worker had recorded that the workspace was saved.
            assert await disposition(app, command) == "answer"
        else:
            with pytest.raises(CollaborationUnavailable):
                await disposition(app, command)
        binding = WorkspaceSaveBinding()
        binding.saves = True
        worker, actions = await recovering_worker(
            native_stores, monkeypatch, app, session, binding=binding
        )
        finalized = (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        half = lost == "half_published"
        assert actions == (finalized if half else (*finalized, *REPAIRED))
        # The surviving worker of an operator's stop saves it as interrupted, too.
        assert binding.outcomes == ([] if half else ["interrupted"])
        assert (binding.copied_back, lost_binding.copied_back) == (not half, half)
        (ended,) = await interruptions(sessions, session)
        assert ended["reason"] == "stop"
        assert await disposition(worker, command) == "answer"
        await assert_still_queued(sessions, session)
    finally:
        never.set()
        for stop_task in stops:
            stop_task.cancel()
        await asyncio.gather(running, *stops, return_exceptions=True)


@pytest.mark.anyio
async def test_microvm_of_answer_with_queued_input_is_suspended(
    native_stores, monkeypatch, tmp_path
):
    world = LambdaWorld(tmp_path)
    microvm_id = _identity(world)["microvm_id"]
    runner = await LambdaMicroVMRunner.from_existing(
        microvm_id,
        region_name=REGION,
        client=world.model,
        endpoint_transport=world.sidecars,
        close_action="none",
        poll_interval_s=0,
        default_cwd=str(world.disk),
    )
    queue_behind_answer(monkeypatch)
    app, _, session, _, command, execute = await answering_producer(
        native_stores, monkeypatch, LambdaMicroVMLifecycleBinding(runner, durable_disposal=True)
    )
    await execute()
    # The queued input continues in the same MicroVM, whose disk holds the edits.
    assert world.state(microvm_id) == "SUSPENDED"
    assert await disposition(app, command) == "answer"
    await assert_still_queued(native_stores[1], session)


@pytest.mark.anyio
@pytest.mark.parametrize("producer", [True, False])
async def test_unreadable_turn_leaves_a_save_that_is_retried(native_stores, monkeypatch, producer):
    binding = WorkspaceSaveBinding()
    binding.saves = True
    read, failures = completed_turn._producer_turn_completed, []

    async def fail_once(*args, **kwargs):
        if not failures:
            failures.append(True)
            raise RuntimeError("The session store is unavailable.")
        return await read(*args, **kwargs)

    monkeypatch.setattr(completed_turn, "_producer_turn_completed", fail_once)
    config = CayuConfig.model_validate({"run": {"max_steps": 1}})
    if producer:
        queue_behind_answer(monkeypatch)
        app, _, session, _, command, execute = await answering_producer(
            native_stores, monkeypatch, binding, config=config
        )
        session_id = session.id
        running = execute()
    else:
        session_id = "at-its-step-limit"
        app = CayuApp(session_store=native_stores[1], enable_logging=False, config=config)
        app.register_provider(ScriptedModelProvider([call("look")]), default=True)
        app.register_environment(Environment(ENVIRONMENT, binding=binding), default=True)
        app.register_agent(AgentSpec(name="worker", model="scripted"), tools=[Look()])
        running = drain(
            app.run(
                RunRequest(
                    session_id=session_id,
                    agent_name="worker",
                    messages=[Message.text("user", "plan")],
                )
            )
        )
    with contextlib.suppress(RuntimeError):
        await running
    assert failures and binding.attempts == 0
    assert (await native_stores[1].load(session_id)).status == "interrupted"
    assert await app.drain_environment_cleanups(timeout_s=60) is True
    assert binding.outcomes == ["interrupted"] and binding.copied_back is producer
    if producer:
        assert await disposition(app, command) == "stopped"
