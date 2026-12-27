# ruff: noqa: F401, F811 (`world` is a fixture)
"""An attempt that ``run_once`` replaces is closed for good, whoever tries to continue it.

Each way into a session is tried on an attempt that ended by itself: before ``run_once``
looks at it, between that look and the closing, and after the next attempt ran. Whatever
comes first wins, and the work never goes on in both.
"""

from __future__ import annotations

import ast
import asyncio
import re
import shutil
from pathlib import Path
from types import MethodType

import pytest
from tests.core.test_environment_allocation_record_faults import Factory
from tests.core.test_environment_allocation_record_faults import World as Containers
from tests.core.test_run_once_attempt_states import (
    BACKENDS,
    _failed,
    _Post,
    _result_never_stored,
    process,
    world,
)

import cayu
from cayu import Message, ResumeRequest, SessionStatus
from cayu.budgets import RunLimits
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.environments.factory import EnvironmentFactory, EnvironmentFactoryResult
from cayu.events import Event, EventType
from cayu.runtime._own_ending import INPUT_EVENT_TYPES, _its_environments_are_gone
from cayu.runtime._session_abandonment import abandoned_session_record
from cayu.sessions import (
    EnqueueSessionMessageRequest,
    EventOrder,
    EventQuery,
    ForkSessionRequest,
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    SessionClosedConflict,
    SessionStore,
    idempotent_runs,
    run_once_attempt_id,
)
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY, SessionPosition
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY
from cayu.sessions.outside_content import OutsideContent, deliver_outside_content
from cayu.tasks import InMemoryTaskStore, TaskStatus
from cayu.tasks.dispatch import DispatchRequest, TaskStoreDispatcher
from cayu.tasks.queries import TaskQuery
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import ToolEffect
from cayu.tools.rounds import ToolRoundRecoveryRequest
from cayu.tools.tool_runs import ToolPlace
from cayu.workspaces import LocalWorkspace

MORE = [Message.text("user", "Go on.")]


async def _drain(stream):
    return [event async for event in stream]


async def _resume(world):
    await _drain(world.app.resume(ResumeRequest(session_id=world.name, messages=MORE)))


async def _dispatch(world):
    request = DispatchRequest(session_id=world.name, messages=MORE, dispatch_id="more")
    await world.app.dispatch(request)


async def _message(world):
    await world.app.enqueue_session_message(
        EnqueueSessionMessageRequest(
            session_id=world.name,
            idempotency_key="more",
            content="Go on.",
            delivery_mode="on_idle",
            admit_idle=True,
        )
    )


async def _outside_content(world):
    content = OutsideContent(session_id=world.name, key="mail", title="A mail", data={"a": 1})
    await deliver_outside_content(world.app, content)


async def _custom_event(world):
    event = Event(type="custom.example.note", session_id=world.name)
    await world.app.session_store.append_event(world.name, event)


async def _fork(world):
    copy = f"{world.name}-fork"
    await _drain(
        world.app.fork_session(ForkSessionRequest(source_session_id=world.name, session_id=copy))
    )
    await _drain(world.app.resume(ResumeRequest(session_id=copy, messages=MORE)))


async def _close(world):
    await world.app.close_session(world.name, reason="Not wanted.")


async def _abandon(world):
    await world.app.abandon_session(world.name)


async def _interrupt(world):
    await _drain(world.app.interrupt_session(InterruptSessionRequest(session_id=world.name)))


async def _recover(world):
    await world.app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=world.name, inactive_for_seconds=0)
    )


async def _model_calls(world, name):
    records = await world.store.query_events(EventQuery(session_id=name))
    return sum(record.event.type == EventType.MODEL_STARTED for record in records)


async def _ended(world, ends, **options):
    if ends is SessionStatus.FAILED:
        world.build("fail", "fail", "fail", "fail", **options)
        await world.ask(attempts=1)
    else:
        world.build("post", "post", "fail", "fail", "fail", **options)
        await world.ask(attempts=1, limits=RunLimits(max_tool_calls=1))
    assert (await world.store.load(world.name)).status is ends


async def _tried(way, world):
    try:
        await way(world)
    except Exception as refused:
        return refused
    return None


# What came first and held the next attempt back: an input that arrived before the check, or
# before the closing. Nothing arrives by the others. A dispatch that still waits in the
# queue has not arrived, and a fork made before the check is a session below this one.
ARRIVES = {_resume, _message, _outside_content, _custom_event}
# After the closing these are refused, and the refusal says where the work went on.
CONTINUES = {_resume, _message, _outside_content}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ends", [SessionStatus.FAILED, SessionStatus.INTERRUPTED])
@pytest.mark.parametrize("when", ["before", "in the gap", "after"])
@pytest.mark.parametrize(
    "way",
    [
        _resume,
        _dispatch,
        _message,
        _outside_content,
        _custom_event,
        _fork,
        _close,
        _abandon,
        _interrupt,
        _recover,
    ],
)
def test_the_work_never_goes_on_in_both(way, when, ends, backend, world) -> None:
    async def scenario(world):
        queue = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(queue)
        await _ended(world, ends, task_store=queue, dispatcher=dispatcher)
        calls, close = await _model_calls(world, world.name), world.store.close_ended_session
        refused = None

        async def try_and_close(*args, **kwargs):
            nonlocal refused
            world.store.close_ended_session = close
            refused = await _tried(way, world)
            return await close(*args, **kwargs)

        if when == "before":
            await _tried(way, world)
        elif when == "in the gap":
            world.store.close_ended_session = try_and_close
        outcome = await world.ask(attempts=2)
        if when == "after":
            refused = await _tried(way, world)
        handled = await dispatcher.process_next(world.app, worker_id="worker")
        assert (handled is not None) is (way is _dispatch)
        assert await dispatcher.process_next(world.app, worker_id="worker") is None

        held = when != "after" and (
            way in ARRIVES
            or (way is _close and ends is SessionStatus.INTERRUPTED)
            or (way is _fork and when == "before")
        )
        second = run_once_attempt_id(world.name, 2)
        assert outcome.session_id == (world.name if held else second)
        assert (await world.store.load(second) is None) is held
        if not held:
            assert await _model_calls(world, world.name) == calls
            assert (await world.store.load(world.name)).status is ends
        if when == "after" and way in CONTINUES:
            assert isinstance(refused, SessionClosedConflict)
            assert second in str(refused) and "Fork" in str(refused)
        if way is _dispatch:
            [task] = await queue.list_tasks(TaskQuery())
            assert task.status is TaskStatus.FAILED
        if way is _fork:
            assert refused is None and await _model_calls(world, f"{world.name}-fork") > 0

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("ends", [SessionStatus.FAILED, SessionStatus.INTERRUPTED])
def test_a_caller_that_stopped_after_the_closing_and_a_sweep(ends, backend, world) -> None:
    async def scenario(world):
        await _ended(world, ends)
        with pytest.MonkeyPatch.context() as patch:

            async def stop(app, request):
                raise asyncio.CancelledError

            patch.setattr(idempotent_runs, "run_to_completion", stop)
            with pytest.raises(asyncio.CancelledError):
                await world.ask(attempts=2)
        checkpoint = await world.store.load_checkpoint(world.name)
        assert ABANDONED_SESSION_CHECKPOINT_KEY in checkpoint
        events = await world.store.query_events(EventQuery(session_id=world.name))
        assert await world.app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        assert await world.store.query_events(EventQuery(session_id=world.name)) == events
        assert (await world.ask(attempts=1)).status is ends  # It can still be read.
        # Closed already, it owes the next attempt.
        second = run_once_attempt_id(world.name, 2)
        assert (await world.ask(attempts=2)).session_id == second

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_sweep_leaves_a_replaced_attempt_with_a_kept_round_alone(backend, world) -> None:
    async def scenario(world):
        await _result_never_stored("none")(world)
        assert (await world.ask()).session_id == run_once_attempt_id(world.name, 2)
        events = await world.store.query_events(EventQuery(session_id=world.name))
        await world.app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert await world.store.query_events(EventQuery(session_id=world.name)) == events

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_parent_closes_over_a_replaced_attempt(backend, world) -> None:
    async def scenario(world):
        parent = f"{world.name}-parent"
        world.build(*["post"] * 8)
        limits = RunLimits(max_tool_calls=1)
        above = world.request(limits=limits).model_copy(update={"session_id": parent})
        await _drain(world.app.run(above))
        child = await world.ask(attempts=2, limits=limits, parent_session_id=parent)
        assert child.session_id == run_once_attempt_id(world.name, 2)
        await world.app.close_session(parent, reason="Not wanted.")
        assert (await world.store.load(parent)).status is SessionStatus.FAILED
        assert (await world.store.load(world.name)).status is SessionStatus.INTERRUPTED
        assert (await world.store.load(child.session_id)).status is SessionStatus.FAILED

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_store_closes_only_what_was_read(backend, world) -> None:
    async def scenario(world):
        await _failed(world)
        store = world.store
        session = await store.load(world.name)
        [last] = await store.query_events(
            EventQuery(session_id=world.name, order_by=EventOrder.SEQUENCE_DESC, limit=1)
        )
        position = SessionPosition.of(session, last.sequence)
        before = await store.load_checkpoint(world.name)

        async def close(position, reason="one"):
            record = abandoned_session_record(
                reason=reason, metadata={}, tool_round={}, unknown_tool_calls=[]
            )
            return await store.close_ended_session(world.name, position=position, record=record)

        others = {
            "instance_id": "another",
            "status": SessionStatus.INTERRUPTED,
            "run_epoch": session.run_epoch + 1,
            "last_event_sequence": last.sequence - 1,
        }
        assert set(others) == set(SessionPosition._fields)
        for field, other in others.items():
            assert not await close(position._replace(**{field: other}))
        await _custom_event(world)
        assert not await close(position)
        assert await store.load_checkpoint(world.name) == before
        [last] = await store.query_events(
            EventQuery(session_id=world.name, order_by=EventOrder.SEQUENCE_DESC, limit=1)
        )
        position = position._replace(last_event_sequence=last.sequence)
        assert await close(position)
        assert await close(position, "two")  # Closed is closed, and the first record stays.
        checkpoint = await store.load_checkpoint(world.name)
        record = checkpoint.pop(ABANDONED_SESSION_CHECKPOINT_KEY)
        assert record["reason"] == "one" and checkpoint == before
        assert (await store.load(world.name)).status is SessionStatus.FAILED
        with pytest.raises(KeyError):
            await store.close_ended_session("missing", position=position, record=record)

    world(scenario, backend)


def test_a_store_that_cannot_close_a_session_gets_no_further_attempt(world) -> None:
    async def scenario(world):
        await _failed(world)
        world.store.close_ended_session = MethodType(SessionStore.close_ended_session, world.store)
        assert (await world.ask()).session_id == world.name

    world(scenario, "memory")


class _PlainFactory(EnvironmentFactory):
    """Makes a sandbox and has no way to say later what became of it."""

    secret_resolution_scope = "static"

    async def create(self, request):
        made = Environment(EnvironmentSpec(name=request.environment_name))
        return EnvironmentFactoryResult(environment=made)


def _recorded_factory():
    return Factory(Containers(), by_name=False, attests=True, keeps_interrupted=True)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("factory", "scope", "ends", "again"),
    [
        (_recorded_factory, "session", SessionStatus.FAILED, True),
        # It stays for a resume.
        (_recorded_factory, "session", SessionStatus.INTERRUPTED, False),
        # Nothing records what became of these.
        (_PlainFactory, "parent", SessionStatus.FAILED, False),
        (_PlainFactory, "parent", SessionStatus.INTERRUPTED, False),
        (_PlainFactory, "session", SessionStatus.FAILED, False),
        (_PlainFactory, "session", SessionStatus.INTERRUPTED, False),
    ],
)
def test_a_sandbox_not_known_to_be_removed_is_not_left_behind(
    factory, scope, ends, again, backend, world
) -> None:
    async def scenario(world):
        # A shared or recorded allocation needs one of the stores as it is.
        world.store.__class__ = type(world.store).__base__
        build = world.build

        def with_sandbox(*steps, **options):
            build(*steps, **options)
            world.app.register_environment_factory(
                EnvironmentSpec(name="box"), factory(), default=True, allocation_scope=scope
            )

        world.build = with_sandbox
        await _ended(world, ends)
        outcome = await world.ask(attempts=2)
        assert outcome.session_id == (run_once_attempt_id(world.name, 2) if again else world.name)
        if ends is SessionStatus.INTERRUPTED:
            await world.app.close_session(world.name, reason="Not wanted.")

    world(scenario, backend)


def test_every_start_of_a_sandbox_needs_its_ending() -> None:
    def happened(kind, environment="box", **payload):
        return Event(type=kind, session_id="s", environment_name=environment, payload=payload)

    start = happened(EventType.ENVIRONMENT_FACTORY_STARTED)
    made = happened(EventType.ENVIRONMENT_FACTORY_COMPLETED, allocation_id="one")
    failed = happened(EventType.ENVIRONMENT_FACTORY_FAILED, allocation_id="one")
    not_made = happened(EventType.ENVIRONMENT_FACTORY_FAILED)
    unnamed = happened(EventType.ENVIRONMENT_FACTORY_COMPLETED)

    def step(phase, allocation="one"):
        return happened(EventType.ENVIRONMENT_ALLOCATION, phase=phase, allocation_id=allocation)

    other = step("prepared", "two")
    gone = [
        [],
        # The worker was lost at any point, and recovery removed the sandbox.
        [start, step("prepared"), step("never_created")],
        [start, step("prepared"), step("acknowledged"), step("disposed")],
        # It was reconnected before.
        [start, step("prepared"), made, start, step("disposed")],
        [start, step("prepared"), made, start, unnamed, step("disposed")],
        [start, step("prepared"), made, start, not_made, step("disposed")],
        # It was replaced, and so was its successor.
        [start, step("prepared"), made, start, step("disposed"), other, step("disposed", "two")],
        [start, step("prepared"), made, step("disposed")],
        [start, step("prepared"), failed, step("never_created")],
    ]
    kept = [
        [start],
        [start, not_made],
        [start, unnamed],
        [start, start, step("prepared"), step("disposed")],
        [start, step("prepared"), step("acknowledged"), start],
        [start, step("prepared"), made, start, unnamed],
        [start, step("prepared"), made, start, step("disposed"), other],
        [start, made],
        [start, failed],
        [start, step("prepared"), step("acknowledged")],
        [start, step("disposed")],  # An earlier one's ending answers no start.
        [start, made, step("disposed"), start, step("prepared", "two")],
        [start, made, step("disposed"), start],
        [start, made, step("added_later")],
        [start, happened(EventType.ENVIRONMENT_FACTORY_FAILED, "another")],
    ]
    assert all(_its_environments_are_gone({}, events) for events in gone)
    assert not any(_its_environments_are_gone({}, events) for events in kept)
    # One that a session below it was given is in the checkpoint of the session that owns it.
    assert not _its_environments_are_gone({"shared_environment_allocations": {}}, [])


def test_an_attempt_that_still_owes_its_files_is_returned(tmp_path, world) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()

    class Offline(SyncBinding):
        async def finalize(self, bound, *, outcome=None, metadata=None):
            raise OSError("The source is offline.")

    async def scenario(world):
        world.build("post", "post")
        environment = Environment(
            EnvironmentSpec(name="box"),
            workspace=LocalWorkspace(source, workspace_id="source"),
            binding=Offline(target_workspace=LocalWorkspace(target, workspace_id="target")),
        )
        world.app.register_environment(environment, default=True)
        post = world.post.run

        async def write_and_post(ctx, args):
            (target / "work.txt").write_text("kept")
            return await post(ctx, args)

        world.post.run = write_and_post
        first = await world.ask(limits=RunLimits(max_tool_calls=1))
        # The next attempt would start from a clean workspace.
        assert first.session_id == world.name and (target / "work.txt").exists()

    world(scenario, "sqlite")


class _PostsInAPlace(_Post):
    """Posts through an inner tool of the same effect, in a workspace of its own."""

    def __init__(self, effect, folder) -> None:
        super().__init__(effect)
        self.inner = _Post(effect)
        self.inner.spec = self.inner.spec.model_copy(update={"name": "inner"})
        self.inner.runs_in_place = True
        self.runs_tools, self.folder = (self.inner,), folder

    async def run(self, ctx, args):
        place = ToolPlace("copy", LocalWorkspace(self.folder, workspace_id="copy"))
        return await ctx.tools.run("inner", {}, at=place, key="only")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("inner", [True, False], ids=["in a place", "direct"])
@pytest.mark.parametrize(
    ("effect", "ends", "again"),
    [
        # Nobody knows whether it posted, so no other attempt may post again.
        ("external", "cancelled", False),
        ("external", "broke", False),
        # It answered, and only the model failed after it.
        ("external", "answered", True),
        # Made to be repeated.
        ("idempotent", "cancelled", True),
        ("idempotent", "broke", True),
    ],
)
def test_an_inner_tools_effect_decides_as_a_direct_calls(
    effect, ends, again, inner, backend, world, tmp_path
) -> None:
    async def scenario(world):
        made = (lambda effect: _PostsInAPlace(effect, tmp_path)) if inner else _Post
        world.build("post", "fail", effect=effect, post=made)
        tool = world.post.inner if inner else world.post
        tool.blocks, tool.breaks = ends == "cancelled", ends == "broke"
        if ends == "cancelled":
            await world.start_and_cancel(tool.started)
        else:
            await world.ask(attempts=1)
        tool.blocks = tool.breaks = False
        events = await world.store.query_events(EventQuery(session_id=world.name))
        starts = [row for row in events if row.event.type == EventType.TOOL_PLACE_STARTED]
        assert len(starts) == inner and tool.started.is_set()
        world.model.steps.clear()
        tool.started.clear()
        outcome = await world.ask(attempts=2)
        assert outcome.session_id == (run_once_attempt_id(world.name, 2) if again else world.name)
        assert not tool.started.is_set()

    world(scenario, backend)


def test_no_tool_may_hide_a_stronger_effect_of_an_inner_one(tmp_path, world) -> None:
    """So an inner tool whose repeat isn't safe always has an outer call that says so."""

    async def scenario(world):
        def hidden(effect):
            tool = _PostsInAPlace("external", tmp_path)
            tool.spec = tool.spec.model_copy(update={"effect": ToolEffect(effect)})
            return tool

        for effect in ("none", "idempotent"):
            with pytest.raises(ValueError, match="weaker than external"):
                world.build("post", effect=effect, post=hidden)

    world(scenario, "memory")


# Every other event a session can have is the run's own. A new event type needs a decision:
# here, or in ``INPUT_EVENT_TYPES`` when it says that something else reached the session.
OWN_EVENT_TYPES = """
    workspace.checkpoint.updated session.started session.completed session.failed
    session.interrupted session.interruption_cascade_retry_requested
    session.interruption_cascade_completed session.interruption_cascade_failed
    session.awaiting_user_input session.checkpointed session.limit_reached
    session.execution_profile.decided session.execution_profile.rejected session.run_fenced
    turn.completed interaction.started interaction.paused interaction.completed
    interaction.failed interaction.interrupted budget.checked budget.limit_reached
    budget.reserved budget.reconciled budget.reservation_failed budget.reservation_released
    credential.proxy.checked credential.mode.selected egress.grant.minted egress.grant.revoked
    egress.request.authorized egress.request.denied egress.authority.requested
    egress.authority.authorized egress.authority.installing egress.authority.activated
    egress.authority.refused egress.authority.ambiguous mcp.manifest.checked
    mcp.manifest.blocked task.created task.started task.completed task.failed task.cancelled
    task.interrupted_handoff model.started model.text.delta model.thinking.delta
    model.hosted_tool_call model.citation model.completed model.auxiliary.attempt_started
    model.auxiliary.attempt_settled model.error model.http_cleanup model.retry
    model.attempt_discarded model.failover.selected model.failover.exhausted
    provider.operation.starting provider.operation.started provider.operation.progress
    provider.operation.cancel_requested provider.operation.cancel_resolved
    provider.operation.reconnect_scheduled provider.operation.reconnect_started
    provider.operation.recovery_required provider.operation.resolved
    provider.operation.reconciled request.footprint.recorded tool.exposure.recorded
    tool.grant.issued tool.grant.reused tool.grant.reconstructed tool.grant.expired
    tool.grant.revoked tool.grant.fork_reset tool.reference.consumed tool.reference.rejoined
    tool.reference.rejected structured_output.validated structured_output.validating
    structured_output.failed structured_output.retry context.compaction.started
    context.compaction.completed context.compaction.failed context.counted
    context.count.failed context.count.reconciled context.pressure.estimated
    context.pressure.reconciled context.overflow.detected context.overflow.recovering
    context.overflow.failed knowledge.lookup memory.recall.started memory.recall.completed
    memory.recall.failed memory.recall.admitted environment.binding.started
    environment.binding.completed environment.binding.failed
    environment.binding.finalize_started environment.binding.finalize_completed
    environment.binding.finalize_failed environment.factory.started
    environment.factory.completed environment.factory.failed environment.lifecycle.progress
    environment.lifecycle.transition environment.deferred environment.materialization.started
    custom.cayu.environment.allocation
    environment.materialization.completed environment.materialization.failed
    workspace.revision.observed workspace.mutation.recorded workspace.observation.finalized
    hook.started hook.completed hook.failed tool.call.started tool.call.completed
    tool.call.failed tool.effect.outcome_unknown tool.effect.cleanup.observed
    custom.cayu.tool.place.started custom.cayu.tool.place.not_started
    tool.call.blocked tool.call.approval_requested workflow.started workflow.step.started
    workflow.step.completed workflow.completed memory.search runner.exec.started
    runner.exec.completed runtime.sink.failed runtime.event_loop.lagged
    runtime.interaction_transition.acknowledgement_failed
"""


def test_every_event_type_is_the_runs_own_or_an_input() -> None:
    own = set(OWN_EVENT_TYPES.split())
    decided, known = own | INPUT_EVENT_TYPES, set(EventType)
    names = ", ".join(sorted(str(kind) for kind in known - decided))
    assert decided >= known, (
        f"Decide what {names} says about a session. run_once(attempts=N) starts another attempt "
        "only if the last one received nothing but its request. If the run writes this event "
        "about its own work, add it to OWN_EVENT_TYPES in this file. If it says that something "
        "else reached the session (a message, a decision, a resume, a fork), add it to "
        "INPUT_EVENT_TYPES in src/cayu/runtime/_own_ending.py. If you are not sure, choose "
        "INPUT_EVENT_TYPES: then such a session is returned, never run again."
    )
    assert decided == known, f"These event types no longer exist: {sorted(decided - known)}"
    both = own & INPUT_EVENT_TYPES
    assert not both, f"These event types are in both lists; keep one: {sorted(both)}"


# The words the runtime itself gives as a reason. A caller may use each of them.
RESERVED = [
    "superseded",
    "orphaned_session_reconciled",
    "continuation_recovered_abandoned_execution",
    "event_stream_closed",
    "task_cancellation_requested",
    "session_closed",
    "stranded_approval_denial",
    "limit_reached",
]
FORGED = {
    "next_session_id": "another",
    "stop_requested": False,
    "abandoned": True,
    "recovered": True,
    "orphan_reconciled": True,
    "interruption_type": "limit_reached",
}


async def _abandon_as(world, reason):
    world.build("post")
    world.post.breaks = True
    await world.ask(attempts=1)
    await world.app.abandon_session(world.name, reason=reason, metadata=FORGED)


async def _close_as(world, reason):
    world.build("post", policy=AlwaysRequireApprovalToolPolicy())
    await world.ask(attempts=1)
    await world.app.close_session(world.name, reason=reason)


async def _interrupt_as(world, reason):
    world.build("block")
    running = asyncio.create_task(world.ask(attempts=1))
    await world.model.started.wait()
    stop = InterruptSessionRequest(session_id=world.name, reason=reason, metadata=FORGED)
    await _drain(world.app.interrupt_session(stop))
    await running


@pytest.mark.parametrize("reason", RESERVED)
@pytest.mark.parametrize("give", [_abandon_as, _close_as, _interrupt_as])
def test_a_callers_words_start_no_attempt(give, reason, world) -> None:
    async def scenario(world):
        await give(world, reason)
        ended = (await world.store.load(world.name)).status
        assert ended in {SessionStatus.FAILED, SessionStatus.INTERRUPTED}
        assert (await world.ask()).session_id == world.name
        if give in (_abandon_as, _close_as):
            refused = await _tried(_resume, world)
            assert isinstance(refused, SessionClosedConflict) and "another" not in str(refused)

    world(scenario, "memory")


@pytest.mark.parametrize("process", ["sqlite"], indirect=True)
def test_a_recovery_by_hand_starts_no_attempt_whatever_its_words(process, tmp_path_factory) -> None:
    process.die(plan="post", dies_at="effect")
    for reason in RESERVED:
        copy = tmp_path_factory.mktemp("recover") / "copy"
        shutil.copytree(process.folder, copy)
        recovered = process.ask(copy, plan="post", do="recover", reason=reason, metadata=FORGED)
        assert recovered["first"] == "interrupted"
        assert process.ask(copy, plan="post")["session"] == process.first
    assert process.ask(plan="post")["session"] == process.second  # Settled by the runtime itself.


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_kept_round_cannot_bring_a_replaced_attempt_back(backend, world) -> None:
    async def scenario(world):
        await _result_never_stored("none")(world)
        kept = (await world.store.load_checkpoint(world.name))[PENDING_TOOL_ROUND_CHECKPOINT_KEY]
        [call] = kept["tool_calls"]

        async def recover(world):
            verified = ToolRoundRecoveryRequest(
                session_id=world.name,
                round_id=kept["tool_round_id"],
                tool_call_id=call["tool_call_id"],
                outcome="completed",
                message="Posted.",
            )
            await _drain(world.app.recover_tool_round(verified))

        assert (await world.ask(attempts=2)).session_id == run_once_attempt_id(world.name, 2)
        calls = await _model_calls(world, world.name)
        checkpoint = await world.store.load_checkpoint(world.name)
        assert PENDING_TOOL_ROUND_CHECKPOINT_KEY not in checkpoint
        assert checkpoint[ABANDONED_SESSION_CHECKPOINT_KEY]["tool_round"] == kept
        assert isinstance(await _tried(recover, world), SessionClosedConflict)
        await _fork(world)  # A fork goes on from it by hand.
        # Put back, as if the closing had left it: the store still lets nobody run it.
        await world.store.transform_checkpoint(
            world.name,
            lambda _, current: {**current, PENDING_TOOL_ROUND_CHECKPOINT_KEY: kept},
        )
        assert isinstance(await _tried(recover, world), SessionClosedConflict)
        assert await _model_calls(world, world.name) == calls
        assert (await world.store.load(world.name)).status is SessionStatus.FAILED

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_store_method_sets_a_closed_session_running(backend, world) -> None:
    async def scenario(world):
        await _failed(world)
        await world.ask(attempts=2)
        moves = {"from_statuses": {SessionStatus.FAILED}, "to_status": SessionStatus.RUNNING}
        store = world.store
        for move in (
            store.transition_status(world.name, **moves),
            store.transition_status_and_checkpoint(
                world.name, **moves, checkpoint_transform=lambda _, checkpoint: checkpoint
            ),
            store.transition_status_if_no_queued_messages(world.name, **moves),
        ):
            with pytest.raises(SessionClosedConflict):
                await move
        assert (await store.load(world.name)).status is SessionStatus.FAILED

    world(scenario, backend)


# What writes a session's status without the question, and why it needn't ask.
ASKS_NOBODY = {
    "sqlite_terminalize": "It only ends a session.",
    "postgres_terminalize": "It only ends a session.",
}


def _status_writers(source: str):
    """The functions that change the status of a stored session, each with its source."""

    module = ast.parse(source).body
    methods = [node for owner in module if isinstance(owner, ast.ClassDef) for node in owner.body]
    for function in [*module, *methods]:
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        text = ast.get_source_segment(source, function) or ""
        joined = " ".join(re.sub(r'"\s+f?"', "", text).split())
        if re.search(r"UPDATE cayu_sessions SET ([^\"]*, )?status = ", joined) or re.search(
            r'"status": (to_status|target_status|SessionStatus\.RUNNING,? "updated_at")', joined
        ):
            yield function.name, text


def test_every_write_of_a_running_status_asks_whether_the_session_is_closed() -> None:
    root = Path(cayu.__file__).parent
    stored = [p for p in root.glob("storage/*.py") if "UPDATE cayu_sessions" in p.read_text()]
    found: dict[str, set[str]] = {}
    for path in [*stored, *root.glob("sessions/*memory*.py")]:
        for name, text in _status_writers(path.read_text()):
            found.setdefault(path.name, set()).add(name)
            assert name in ASKS_NOBODY or re.search(
                r"\b(require_not_closed|require_ending_may_change)\(", text
            ), f"{path.name}: {name} can set a closed session running"
    # Each store has these four, and nothing else moves a session to another status.
    methods = {
        "publish_interaction_transition",
        "transition_status",
        "transition_status_and_checkpoint",
        "transition_status_if_no_queued_messages",
    }
    assert found.pop("_zero_work_interruption.py") == set(ASKS_NOBODY)
    assert set(found) == {"memory.py", "postgres.py", "sqlite.py"}
    assert all(names == methods for names in found.values()), found
