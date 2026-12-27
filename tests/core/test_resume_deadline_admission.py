"""Atomic resume deadline admission, source fences, terminal repair, adapters, and races."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from tests.core.test_continuation_deadlines import _app, _run, _settle
from tests.core.test_continuation_deadlines import skip_ahead as skip_ahead
from tests.core.test_sleep_until import _app as sleep_app
from tests.core.test_sleep_until import _Clock, _sleeping

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest, TurnRequest, send_turn
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.deadlines import (
    EXECUTION_DEADLINE_METADATA_KEYS,
    TASK_EVENT_BINDING_METADATA_KEY,
    ExecutionDeadline,
    ExecutionDeadlineExceeded,
    current_execution_deadline,
    execution_deadline_scope,
    task_event_deadline_scope,
)
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.bindings import BoundWorkspace, WorkspaceBinding
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime.execution_profiles import ExecutionProfileAdoptionIntent
from cayu.sessions import (
    InMemorySessionStore,
    ResumeRequest,
    SessionApprovalCheckpointPending,
    SessionExecutionInProgress,
    SessionRunFenced,
    SessionStatus,
    SessionStatusConflict,
    SessionWakeCheckpointPending,
)
from cayu.sessions._invocation_lifecycle import (
    AdmitInvocationCommand,
    InvocationLifecycleCommandConflict,
    _invocation_lifecycle_command_receipt,
    _require_receipt_result_matches_command,
)
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    SessionWakeNotContinued,
    TaskCreate,
    TaskRetryBudget,
    TaskStatus,
    run_task_worker,
)
from cayu.tasks.session_wakes import (
    SessionWakeOutcome,
    deliver_session_wake,
    session_wake_attempts,
)
from cayu.tasks.worker import complete_managed_task


def make_intent(key: str, reason: str = "Adopt once"):
    return ExecutionProfileAdoptionIntent(
        idempotency_key=key,
        reason=reason,
        requested_by=ResolutionActor(subject="maintainer", source=ResolutionActorSource.REQUEST),
    )


async def _drain_resume(app, session_id: str, **kwargs) -> list:
    return [
        event
        async for event in app.resume(
            ResumeRequest(
                session_id=session_id,
                messages=[Message.text("user", "follow-up")],
                **kwargs,
            )
        )
    ]


def _owned_session_store(backend: str, resources, stack: AsyncExitStack, request):
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return resources.own(SQLiteSessionStore(resources.path("sessions.db")))
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore

    pg = PostgresSessionStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )
    stack.push_async_callback(pg.close)
    return pg


def _owned_wake_stores(backend: str, resources, stack: AsyncExitStack, request, clock):
    sessions = _owned_session_store(backend, resources, stack, request)
    if backend == "memory":
        return sessions, InMemoryTaskStore(clock=clock)
    if backend == "sqlite":
        tasks = resources.own(SQLiteTaskStore(resources.path("tasks.db"), clock=clock))
        return sessions, tasks
    from cayu.storage.migrations import SchemaMode
    from cayu.storage.tasks_postgres import PostgresTaskStore

    dsn = request.getfixturevalue("postgres_dsn")
    tasks = PostgresTaskStore(dsn, clock=clock, schema_mode=SchemaMode.CREATE)
    stack.push_async_callback(tasks.close)
    return sessions, tasks


class _FlakyWakeBinding(WorkspaceBinding):
    def __init__(self) -> None:
        self.fail_next = False

    async def bind(self, workspace, runner, **kwargs):
        del kwargs
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("environment could not reconnect")
        return BoundWorkspace(workspace=workspace, source_workspace=workspace, runner=runner)

    async def finalize(self, bound, **kwargs):
        del bound, kwargs


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("wake_state", ["open", "handed_over"])
@pytest.mark.parametrize("mode", ["explicit", "worker_event"])
def test_refused_wake_resume_leaves_deadline_and_schedule_intact(
    backend, wake_state, mode, sqlite_resources, request
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            clock = _Clock(datetime.now(UTC))
            sessions, tasks = _owned_wake_stores(backend, resources, stack, request, clock)
            calls: list = []
            app = await stack.enter_async_context(
                sleep_app(sessions, tasks, clock, calls=calls, arguments={"duration_seconds": 600})
            )
            binding = _FlakyWakeBinding()
            app.register_environment(
                Environment(EnvironmentSpec(name="flaky"), binding=binding), default=True
            )
            sid = f"wake-dl-{backend}-{wake_state}-{mode}-{uuid4().hex[:8]}"
            run_deadline = (
                ExecutionDeadline.after(3600) if mode == "explicit" else ExecutionDeadline()
            )
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="sleeper",
                        session_id=sid,
                        messages=[Message.text("user", "sleep")],
                        execution_deadline=run_deadline,
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            cp = await sessions.load_checkpoint(sid)
            assert cp is not None and "pending_wake" in cp
            wake_id = cp["pending_wake"]["continuation"]["input_id"]

            if wake_state == "handed_over":
                clock.advance(601)
                binding.fail_next = True
                with pytest.raises(SessionWakeNotContinued):
                    await deliver_session_wake(app, session_id=sid, wake_id=wake_id)
                handed = await sessions.load_checkpoint(sid)
                assert handed is not None and "pending_wake" not in handed
                assert handed["pending_user_input"]["wake"] is not None

            before_session = await sessions.load(sid)
            before_cp = await sessions.load_checkpoint(sid)
            before_attempts = await session_wake_attempts(app, wake_id)
            assert before_session is not None

            if mode == "explicit":
                with pytest.raises(SessionWakeCheckpointPending):
                    await _drain_resume(app, sid, execution_deadline=ExecutionDeadline.after(120))
            else:
                worker_tasks = InMemoryTaskStore()
                task = await worker_tasks.create_task(
                    TaskCreate(type="tick", retry_budget=TaskRetryBudget(max_elapsed_seconds=120))
                )
                caught: list[BaseException] = []

                async def handle(runtime, claimed, worker_id):
                    try:
                        await send_turn(
                            runtime,
                            TurnRequest(
                                agent_name="sleeper",
                                session_id=sid,
                                messages=[Message.text("user", "event")],
                            ),
                        )
                    except BaseException as exc:
                        caught.append(exc)
                    await complete_managed_task(worker_tasks, claimed, worker_id, {"checked": True})

                assert (
                    await run_task_worker(app, worker_tasks, handle, worker_id="w", max_tasks=1)
                    == 1
                )
                assert (await worker_tasks.load_task(task.id)).status is TaskStatus.COMPLETED
                assert len(caught) == 1 and type(caught[0]) is ValueError
                assert "Cannot tighten" in str(caught[0])

            after_session = await sessions.load(sid)
            assert after_session is not None
            assert after_session.run_epoch == before_session.run_epoch
            assert after_session.metadata == before_session.metadata
            assert TASK_EVENT_BINDING_METADATA_KEY not in after_session.metadata
            assert await sessions.load_checkpoint(sid) == before_cp
            assert [a.id for a in await session_wake_attempts(app, wake_id)] == [
                a.id for a in before_attempts
            ]
            assert len(calls) == 1

            if wake_state == "open":
                clock.advance(601)
            assert (
                await deliver_session_wake(app, session_id=sid, wake_id=wake_id)
                is SessionWakeOutcome.CONTINUED
            )
            assert (await sessions.load(sid)).status is SessionStatus.COMPLETED
            assert len(calls) == 2

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("plan_kind", ["changed", "unchanged", "cleared"])
def test_same_epoch_deadline_edit_fences_atomic_resume(
    backend, plan_kind, sqlite_resources, request, monkeypatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = _owned_session_store(backend, resources, stack, request)
            app = await stack.enter_async_context(_app(store))
            sid = f"same-epoch-{backend}-{plan_kind}-{uuid4().hex[:8]}"
            await _run(app, sid, "plain", execution_deadline=ExecutionDeadline.after(600))
            before = await store.load(sid)
            assert before is not None
            intervening = ExecutionDeadline.after(900, source="operator")
            import cayu.runtime._invocation_lifecycle as lifecycle_mod

            original_apply = lifecycle_mod.apply_invocation_lifecycle_command
            edited = False

            async def edit_before_admit(target_store, command):
                nonlocal edited
                if (
                    not edited
                    and type(command) is AdmitInvocationCommand
                    and command.session_id == sid
                ):
                    edited = True
                    await store.replace_execution_deadline(
                        sid,
                        intervening,
                        expected_session_instance_id=before.instance_id,
                        expected_run_epoch=before.run_epoch,
                    )
                return await original_apply(target_store, command)

            monkeypatch.setattr(
                lifecycle_mod, "apply_invocation_lifecycle_command", edit_before_admit
            )
            opts = (
                {"execution_deadline": ExecutionDeadline.after(1200)}
                if plan_kind == "changed"
                else {"execution_deadline": ExecutionDeadline()}
                if plan_kind == "cleared"
                else {}
            )
            with pytest.raises(SessionRunFenced):
                await _drain_resume(app, sid, **opts)
            after = await store.load(sid)
            assert after is not None and after.run_epoch == before.run_epoch
            assert after.execution_deadline.expires_at == intervening.expires_at
            assert after.execution_deadline.source == "operator"

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_competing_resumes_rollback_and_ack_loss_preserve_exact_deadline(
    backend, sqlite_resources, request, monkeypatch
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = _owned_session_store(backend, resources, stack, request)
            observed: list[ExecutionDeadline] = []
            gate_active = False
            allow_finish = asyncio.Event()

            class _GatedProvider(ModelProvider):
                name = "gated-race"

                async def stream(self, req):
                    del req
                    observed.append(current_execution_deadline())
                    if gate_active:
                        await asyncio.wait_for(allow_finish.wait(), 5)
                    yield ModelStreamEvent.text_delta("ok")
                    yield ModelStreamEvent.completed()

            app = await stack.enter_async_context(
                CayuApp(session_store=store, enable_logging=False)
            )
            app.register_provider(_GatedProvider(), default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"))
            sid_race = f"race-dl-{backend}-{uuid4().hex[:8]}"
            sid_rb = f"rb-dl-{backend}-{uuid4().hex[:8]}"
            sid_ack = f"ack-dl-{backend}-{uuid4().hex[:8]}"

            # 1. Deterministic barrier race: hold winner in-flight until loser collides so
            #    loser never observes transient terminal persistence.
            await _run(app, sid_race, "plain", execution_deadline=ExecutionDeadline.after(600))
            observed.clear()
            dl_a = ExecutionDeadline.after(1200, source="caller_a")
            dl_b = ExecutionDeadline.after(1800, source="caller_b")
            orig_prepare = app._session_engine.prepare_resume
            entered, release = 0, asyncio.Event()

            async def barrier_prepare(**kwargs):
                nonlocal entered
                if kwargs["request"].session_id == sid_race:
                    entered += 1
                    if entered >= 2:
                        release.set()
                    await asyncio.wait_for(release.wait(), 5)
                return await orig_prepare(**kwargs)

            async def _raced_resume(deadline: ExecutionDeadline):
                try:
                    return await _drain_resume(app, sid_race, execution_deadline=deadline)
                except BaseException as exc:
                    allow_finish.set()
                    return exc

            gate_active = True
            with monkeypatch.context() as patched:
                patched.setattr(app._session_engine, "prepare_resume", barrier_prepare)
                try:
                    results = await asyncio.gather(_raced_resume(dl_a), _raced_resume(dl_b))
                finally:
                    release.set()
                    allow_finish.set()
                    gate_active = False
            assert entered == 2 and release.is_set()
            win_indices = [i for i, r in enumerate(results) if isinstance(r, list)]
            lose_indices = [i for i, r in enumerate(results) if isinstance(r, BaseException)]
            assert len(win_indices) == 1 and len(lose_indices) == 1
            winner_events = results[win_indices[0]]
            assert winner_events and winner_events[-1].type is EventType.SESSION_COMPLETED
            expected = (dl_a, dl_b)[win_indices[0]]
            assert isinstance(
                results[lose_indices[0]],
                (
                    InvocationLifecycleCommandConflict,
                    SessionRunFenced,
                    SessionStatusConflict,
                    SessionExecutionInProgress,
                ),
            )
            final_race = await store.load(sid_race)
            assert final_race.execution_deadline.expires_at == expected.expires_at
            assert final_race.execution_deadline.source == expected.source
            assert len(observed) == 1
            assert observed[0].expires_at == expected.expires_at
            assert observed[0].source == expected.source

            # 2. Rollback inside admission leaves deadline untouched (including clear).
            await _run(app, sid_rb, "plain", execution_deadline=ExecutionDeadline.after(600))
            rb_before = await store.load(sid_rb)
            import cayu.runtime._invocation_lifecycle as lifecycle_mod

            orig_receipt = lifecycle_mod.checkpoint_with_invocation_lifecycle_receipt

            def boom_on_admit_receipt(checkpoint, command, **kwargs):
                if type(command) is AdmitInvocationCommand and command.session_id == sid_rb:
                    raise RuntimeError("synthetic admission rollback")
                return orig_receipt(checkpoint, command, **kwargs)

            with monkeypatch.context() as patched:
                patched.setattr(
                    lifecycle_mod,
                    "checkpoint_with_invocation_lifecycle_receipt",
                    boom_on_admit_receipt,
                )
                with pytest.raises(RuntimeError, match="synthetic admission rollback"):
                    await _drain_resume(app, sid_rb, execution_deadline=ExecutionDeadline())
            rb_after = await store.load(sid_rb)
            assert rb_after.metadata == rb_before.metadata
            assert rb_after.run_epoch == rb_before.run_epoch

            # 3. Real post-commit ack loss raises after commit and replays via lifecycle failure handler.
            await _run(app, sid_ack, "plain", execution_deadline=ExecutionDeadline.after(600))
            owner = next(
                cls for cls in type(store).__mro__ if "admit_session_invocation" in cls.__dict__
            )
            orig_admit = owner.__dict__["admit_session_invocation"]
            lost_ack_fired = 0

            async def lose_ack_after_commit(target_store, session_id, *, admission):
                nonlocal lost_ack_fired
                result = await orig_admit(target_store, session_id, admission=admission)
                if target_store is store and session_id == sid_ack and lost_ack_fired == 0:
                    lost_ack_fired += 1
                    raise RuntimeError("simulated post-commit ack loss")
                return result

            with monkeypatch.context() as patched:
                patched.setattr(owner, "admit_session_invocation", lose_ack_after_commit)
                events = await _drain_resume(app, sid_ack, execution_deadline=ExecutionDeadline())
            assert lost_ack_fired == 1 and events[-1].type is EventType.SESSION_COMPLETED
            ack_after = await store.load(sid_ack)
            assert all(key not in ack_after.metadata for key in EXECUTION_DEADLINE_METADATA_KEYS)
            assert ack_after.execution_deadline.expires_at is None
            assert len(await store.load_transcript(sid_ack)) == 4

            # 4. Receiving-store clock expiry rejects unchanged and changed limits without writes.
            if backend in ("memory", "sqlite"):
                sid_clk = f"store-clock-{backend}-{uuid4().hex[:8]}"
                await _run(app, sid_clk, "plain", execution_deadline=ExecutionDeadline.after(600))
                clk_before = await store.load(sid_clk)
                clk_cp = await store.load_checkpoint(sid_clk)
                clk_tx = await store.load_transcript(sid_clk)
                with monkeypatch.context() as patched:
                    patched.setattr(
                        store,
                        "_ownership_clock",
                        lambda: datetime.now(UTC) + timedelta(seconds=700),
                    )
                    for req_dl in (None, ExecutionDeadline.after(300, source="fresh")):
                        with pytest.raises(ExecutionDeadlineExceeded) as exc_clk:
                            await _drain_resume(app, sid_clk, execution_deadline=req_dl)
                        assert exc_clk.value.diagnostics["remaining_seconds"] == 0.0
                clk_after = await store.load(sid_clk)
                assert (clk_after.status, clk_after.run_epoch, clk_after.metadata) == (
                    clk_before.status,
                    clk_before.run_epoch,
                    clk_before.metadata,
                )
                assert await store.load_checkpoint(sid_clk) == clk_cp
                assert await store.load_transcript(sid_clk) == clk_tx

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_event_rebind_and_blocked_race_and_legacy_adapter(
    backend, sqlite_resources, request, skip_ahead
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = _owned_session_store(backend, resources, stack, request)
            app = await stack.enter_async_context(_app(store))
            sid = f"rebind-{backend}-{uuid4().hex[:8]}"
            async with task_event_deadline_scope(
                ExecutionDeadline.after(60, source="task_event"), event_id="ev-1"
            ):
                await _run(app, sid, "plain")
            skip_ahead(120)
            async with task_event_deadline_scope(
                ExecutionDeadline.after(600, source="task_event"), event_id="ev-1"
            ):
                with pytest.raises(ExecutionDeadlineExceeded):
                    await _drain_resume(app, sid)
            async with task_event_deadline_scope(ExecutionDeadline(), event_id="ev-2"):
                events = await _drain_resume(app, sid)
            assert events[-1].type is EventType.SESSION_COMPLETED
            cleared = await store.load(sid)
            assert cleared.execution_deadline.expires_at is None
            assert TASK_EVENT_BINDING_METADATA_KEY not in cleared.metadata

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "phase,outcome",
    [
        (phase, outcome)
        for phase in ("initial", "before_repair", "before_claim")
        for outcome in (
            "in_flight",
            "tool",
            "exact",
            "mismatch",
            "different_key",
            "approval",
            "approval_mismatch",
        )
    ]
    + [
        (phase, outcome)
        for phase in ("stage_read", "failover_stage", "before_reconcile")
        for outcome in ("in_flight", "approval", "approval_actor")
    ],
)
def test_resume_competing_admission_on_checkpoint_reload(
    phase, outcome, sqlite_resources, monkeypatch
) -> None:
    from tests.runtime.runtime_tool_support import SideEffectTool

    from cayu.providers.base import _preflight_provider_portable_messages
    from cayu.sessions import ModelFailoverPolicy, ModelTarget
    from cayu.sessions.event_queries import EventQuery
    from cayu.tools import AlwaysRequireApprovalToolPolicy

    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = resources.own(SQLiteSessionStore(resources.path("sessions.db")))
            app = await stack.enter_async_context(
                CayuApp(session_store=store, enable_logging=False)
            )
            paused, release, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
            observed: list[ExecutionDeadline] = []
            stage_read = phase in ("stage_read", "failover_stage")
            dispatched, captured = asyncio.Event(), asyncio.Event()

            approval = outcome.startswith("approval")
            use_tool = approval or outcome == "tool"

            class GatedTool(SideEffectTool):
                async def run(self, ctx, args):
                    release.set()
                    await asyncio.wait_for(finish.wait(), 60)
                    return await super().run(ctx, args)

            class GatedProvider(ModelProvider):
                name = "gated"

                def preflight_portable_messages(self, *, model, messages, tools):
                    _preflight_provider_portable_messages(
                        model=model,
                        messages=messages,
                        tools=tools,
                        supports_system_messages=True,
                        supports_tool_history=True,
                        supports_tool_definitions=True,
                        supports_file_attachments=False,
                    )

                async def stream(self, request):
                    if paused.is_set():
                        observed.append(current_execution_deadline())
                        if stage_read:
                            dispatched.set()
                            await asyncio.wait_for(captured.wait(), 60)
                        if use_tool and len(observed) == 1:
                            yield ModelStreamEvent.tool_call(
                                id="call", name="side_effect", arguments={}
                            )
                            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
                            return
                        if outcome == "in_flight":
                            release.set()
                            await asyncio.wait_for(finish.wait(), 60)
                    yield ModelStreamEvent.text_delta("ok")
                    yield ModelStreamEvent.completed()

            app.register_provider(GatedProvider(), default=True)
            tool = GatedTool()
            app.register_agent(
                AgentSpec(name="plain", model="plain"),
                tools=[tool] if use_tool else [],
                tool_policy=AlwaysRequireApprovalToolPolicy() if approval else None,
            )
            sid = "checkpoint-reload"
            policy = None
            if phase == "failover_stage":
                policy = ModelFailoverPolicy(
                    fallbacks=(ModelTarget(provider_name="gated", model="fallback"),)
                )
            await _run(
                app, sid, "plain", execution_deadline=ExecutionDeadline.after(600), failover=policy
            )
            prior = await store.load(sid)
            winner = ExecutionDeadline.after(1200, source="winner")
            loser = ExecutionDeadline.after(1800, source="loser")

            win_request: dict = {"execution_deadline": winner}
            stale_request: dict = {"execution_deadline": loser}
            if outcome not in ("in_flight", "tool"):
                win_request["profile_adoption"] = make_intent("adopt")
                stale_request = win_request.copy()
                if outcome == "mismatch":
                    stale_request["execution_deadline"] = loser
                elif outcome == "different_key":
                    stale_request["profile_adoption"] = make_intent("other")
                elif outcome == "approval_mismatch":
                    stale_request["profile_adoption"] = make_intent("adopt", "Different reason")
                elif outcome == "approval_actor":
                    intent = make_intent("adopt")
                    actor = intent.requested_by.model_copy(update={"subject": "another"})
                    stale_request["profile_adoption"] = intent.model_copy(
                        update={"requested_by": actor}
                    )
            if policy is not None:
                win_request["failover"] = stale_request["failover"] = policy

            async def snapshot():
                return (
                    await store.load(sid),
                    await store.load_checkpoint(sid),
                    await store.load_transcript(sid),
                    await store.query_events(EventQuery(session_id=sid)),
                    await store.load_active_model_completion_stage(sid),
                )

            # Hold a real preflight result until the winner enters a model or
            # tool call, or releases its run after completion or approval pause.
            if phase == "initial":
                owner = app._session_engine
                method = "_latest_tool_exposure_profile_id"
            elif phase == "before_repair" or stage_read:
                owner = app._session_engine._model_completion_recovery
                method = "load_model_completion_boundary"
            else:
                owner = app._terminal_finalization
                method = "reconcile_before_continuation"
            original = getattr(owner, method)

            before = after = None

            async def pause_once(*args, **kwargs):
                nonlocal before
                if paused.is_set():
                    return await original(*args, **kwargs)
                if stage_read:
                    # Keep the real in-flight stage until the winner has paused.
                    load = store.load_active_model_completion_stage

                    async def hold_stage(sid):
                        nonlocal before
                        if paused.is_set():
                            return await load(sid)
                        paused.set()
                        await asyncio.wait_for(dispatched.wait(), 60)
                        active = await load(sid)
                        assert active.stage.source_run_epoch == prior.run_epoch + 1
                        captured.set()
                        await asyncio.wait_for(release.wait(), 60)
                        before = await snapshot()
                        return active

                    with monkeypatch.context() as patch:
                        patch.setattr(store, "load_active_model_completion_stage", hold_stage)
                        try:
                            return await original(*args, **kwargs)
                        finally:
                            captured.set()
                if phase != "before_reconcile":
                    result = await original(*args, **kwargs)
                paused.set()
                await asyncio.wait_for(release.wait(), 60)
                before = await snapshot()
                if phase == "before_reconcile":
                    return await original(*args, **kwargs)
                return result

            async def stale_resume():
                nonlocal after
                try:
                    return await _drain_resume(app, sid, **stale_request)
                finally:
                    try:
                        after = await snapshot()
                    finally:
                        finish.set()

            async def winning_resume():
                try:
                    await asyncio.wait_for(paused.wait(), 60)
                    return await _drain_resume(app, sid, **win_request)
                finally:
                    release.set()

            with monkeypatch.context() as patched:
                patched.setattr(owner, method, pause_once)
                stale, events = await asyncio.gather(
                    stale_resume(), winning_resume(), return_exceptions=True
                )
            terminal = EventType.SESSION_INTERRUPTED if approval else EventType.SESSION_COMPLETED
            assert isinstance(events, list) and events[-1].type is terminal, events
            assert before is not None and before == after
            if outcome in ("in_flight", "tool"):
                assert before[0].status is SessionStatus.RUNNING
                assert before[0].run_epoch == prior.run_epoch + 1
                if outcome == "tool":
                    assert "pending_tool_round" in before[1]
                    assert tool.calls == [{}]
            else:
                assert before[0].run_epoch == prior.run_epoch + 2
                if approval:
                    assert before[0].status is SessionStatus.INTERRUPTED
                    assert "pending_tool_approval" in before[1]
                    assert "session_run_operation" not in before[1]
                    with pytest.raises(SessionApprovalCheckpointPending):
                        await _drain_resume(app, sid)
                    assert await snapshot() == before
                    assert not tool.calls
                else:
                    assert before[0].status is SessionStatus.COMPLETED
            if outcome in ("exact", "approval"):
                decisions = [
                    record
                    for record in before[3]
                    if record.event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    and record.event.payload.get("idempotency_identity") == "adopt"
                ]
                assert len(decisions) == 1
                decision = decisions[0]
                payload = dict(decision.event.payload)
                payload.pop("adoption_request_fingerprint")
                assert isinstance(stale, list) and len(stale) == 1, stale
                assert stale[0].type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                assert stale[0].id == f"cayu_event_{decision.sequence}"
                assert stale[0].payload == payload
            elif outcome in ("mismatch", "approval_mismatch", "approval_actor"):
                assert isinstance(stale, ValueError), stale
                assert "idempotency key was already used for a different request" in str(stale)
            else:
                assert isinstance(stale, SessionRunFenced), stale
            saved = await store.load(sid)
            assert saved.run_epoch == prior.run_epoch + 2
            assert len(observed) == (2 if outcome == "tool" else 1)
            for deadline in (*observed, saved.execution_deadline):
                assert deadline.expires_at == winner.expires_at
                assert deadline.source == winner.source

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["before_activation", "after_activation", "missing"])
def test_interrupted_resume_checks_owner_when_interaction_closes(phase, monkeypatch) -> None:
    import contextvars

    from tests.core.test_model_completion_recovery import (
        _RecordingProvider,
        _register_runtime,
        _stage_completed_model_boundary,
    )

    from cayu.sessions.event_queries import EventQuery
    from cayu.sessions.interactions import InteractionStatus

    async def scenario() -> None:
        store = InMemorySessionStore()
        sid = "interrupted-resume"
        provider = _RecordingProvider(
            [[ModelStreamEvent.text_delta("continued"), ModelStreamEvent.completed()]]
        )
        staged = await _stage_completed_model_boundary(
            store, session_id=sid, provider_name=provider.name
        )

        async def snapshot():
            return (
                await store.load(sid),
                await store.load_checkpoint(sid),
                await store.load_transcript(sid),
                await store.query_events(EventQuery(session_id=sid)),
                await store.load_active_model_completion_stage(sid),
                await store.load_deferred_interaction_input(sid),
            )

        async with (
            _register_runtime(store, provider) as stale,
            _register_runtime(store, provider) as winner,
        ):
            await store.release_run_fence(sid)
            await store.update_status(sid, SessionStatus.INTERRUPTED)
            owner, method = (
                (stale._session_finalization, "activate_latest_open_interaction")
                if phase != "after_activation"
                else (stale._session_engine, "_require_active_egress_profile_cutover")
            )
            original = getattr(type(owner), method)
            before = None

            async def close_interaction():
                await original(owner, sid)
                closed = await owner.emit_interaction_state(
                    session=await store.load(sid),
                    registered_agent=stale._get_registered_agent("assistant"),
                    environment_name=None,
                    event_type=EventType.INTERACTION_COMPLETED,
                    status=InteractionStatus.COMPLETED,
                )
                assert closed is not None

            async def complete_first(self, *args, **kwargs):
                nonlocal before
                if self is owner and phase == "missing":
                    # Close the original interaction without a competing invocation.
                    await asyncio.create_task(close_interaction())
                elif self is owner:
                    events = await asyncio.create_task(
                        _drain_resume(winner, sid), context=contextvars.Context()
                    )
                    assert events[-1].type is EventType.SESSION_COMPLETED
                    before = await snapshot()
                return await original(self, *args, **kwargs)

            monkeypatch.setattr(type(owner), method, complete_first)
            if phase == "missing":
                with pytest.raises(RuntimeError, match="recovery state has no open interaction"):
                    await _drain_resume(stale, sid)
                assert not provider.requests
                active = await store.load_active_model_completion_stage(sid)
                assert active is not None and active.stage == staged.stage
                return
            with pytest.raises(SessionRunFenced):
                await _drain_resume(stale, sid)
            assert before is not None and before == await snapshot()
            assert before[4] is None
            assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_live_completion_absent_replaced_and_status_source_fences(monkeypatch) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        started, finish_live = asyncio.Event(), asyncio.Event()
        calls: list[ExecutionDeadline] = []

        class GatedProvider(ModelProvider):
            name = "gated"

            async def stream(self, request):
                calls.append(current_execution_deadline())
                if len(calls) == 1:
                    started.set()
                    await asyncio.wait_for(finish_live.wait(), 60)
                yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed()

        live_task: asyncio.Task[list] | None = None
        async with CayuApp(session_store=store, enable_logging=False) as app:
            app.register_provider(GatedProvider(), default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"))
            try:
                # 1. Live turn finishes between resume planning and prepare_resume -> SessionRunFenced.
                prior = ExecutionDeadline.after(3600, source="prior")
                live_task = asyncio.create_task(
                    _run(app, "live-race", "plain", execution_deadline=prior)
                )
                live_task.add_done_callback(lambda _t: started.set())
                await asyncio.wait_for(started.wait(), 60)
                if live_task.done():
                    await live_task
                    pytest.fail("live child exited before reaching provider")
                orig_prepare = app._session_engine.prepare_resume

                async def complete_live_before_prepare(**kwargs):
                    if kwargs["request"].session_id == "live-race":
                        finish_live.set()
                        await live_task
                    return await orig_prepare(**kwargs)

                with monkeypatch.context() as patched:
                    patched.setattr(
                        app._session_engine, "prepare_resume", complete_live_before_prepare
                    )
                    with pytest.raises(SessionRunFenced):
                        await _drain_resume(
                            app, "live-race", execution_deadline=ExecutionDeadline.after(120)
                        )
                assert len(calls) == 1
                assert (
                    await store.load("live-race")
                ).execution_deadline.expires_at == prior.expires_at

                # 2. Delete+recreate between initial load and planning never mixes instances.
                await _run(app, "recreated-mid", "plain")
                orig_fork_scope = app._fork_workspace_scope

                async def recreate_after_first_load(stored_session):
                    if stored_session is not None and stored_session.id == "recreated-mid":
                        await store.delete_session("recreated-mid")
                        await _run(app, "recreated-mid", "plain")
                    return await orig_fork_scope(stored_session)

                with monkeypatch.context() as patched:
                    patched.setattr(app, "_fork_workspace_scope", recreate_after_first_load)
                    with pytest.raises(SessionStatusConflict):
                        await _drain_resume(
                            app, "recreated-mid", execution_deadline=ExecutionDeadline.after(120)
                        )
                assert (await store.load("recreated-mid")).execution_deadline.expires_at is None

                # 3. Absent-then-appeared, replaced instance, and status change without epoch bump.
                async def mutate_before_prepare(**kwargs):
                    sid = kwargs["request"].session_id
                    if sid == "absent-then-new":
                        await _run(app, sid, "plain")
                    elif sid == "replaced-inst":
                        await store.delete_session(sid)
                        await _run(app, sid, "plain")
                    elif sid == "status-only":
                        await store.update_status(sid, SessionStatus.FAILED)
                    return await orig_prepare(**kwargs)

                await _run(app, "replaced-inst", "plain")
                await _run(app, "status-only", "plain")
                with monkeypatch.context() as patched:
                    patched.setattr(app._session_engine, "prepare_resume", mutate_before_prepare)
                    with pytest.raises(SessionStatusConflict):
                        await _drain_resume(app, "absent-then-new")
                    with pytest.raises(SessionStatusConflict):
                        await _drain_resume(app, "replaced-inst")
                    with pytest.raises(SessionRunFenced):
                        await _drain_resume(app, "status-only")
            finally:
                finish_live.set()
                if live_task is not None:
                    await asyncio.wait_for(asyncio.gather(live_task, return_exceptions=True), 5)

    asyncio.run(scenario())


async def seed_unfinalized(store: SQLiteSessionStore, app, sid: str) -> None:
    from tests.core._execution_profile_fixtures import (
        profiled_session_identity,
        run_request_with_registered_tool_ceiling,
    )

    await store.create(
        run_request_with_registered_tool_ceiling(
            app, agent_name="plain", session_id=sid, messages=[Message.text("user", "start")]
        ),
        identity=profiled_session_identity(
            provider_name="scripted", model="plain", agent_name="plain", app=app
        ),
    )
    await store.append_transcript_messages(sid, [Message.text("user", "start")])
    await store.append_event(
        sid, Event(type=EventType.SESSION_STARTED, session_id=sid, agent_name="plain")
    )
    await store.update_status(sid, SessionStatus.COMPLETED)


def test_own_and_competing_terminal_repair_deadline_ownership(sqlite_resources) -> None:
    from unittest.mock import patch

    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = resources.own(SQLiteSessionStore(resources.path("repair.db")))
            other_store = resources.own(SQLiteSessionStore(resources.path("repair.db")))
            app = await stack.enter_async_context(_app(store))
            other_app = await stack.enter_async_context(_app(other_store))

            # 1. Own terminal repair without user-supplied epoch carries explicit deadline.
            await seed_unfinalized(store, app, "own-repair")
            dl = ExecutionDeadline.after(240, source="repaired")
            events = await _drain_resume(app, "own-repair", execution_deadline=dl)
            assert events[-1].type is EventType.SESSION_COMPLETED
            saved = await store.load("own-repair")
            assert saved.execution_deadline.expires_at == dl.expires_at
            assert saved.execution_deadline.source == "repaired"

            # 2. Competitor advances epoch by +2 via external repair only -> SKIPPED_ACTIVE fences.
            await seed_unfinalized(store, app, "comp-repair")
            fin = app._terminal_finalization
            orig_repair = type(fin).repair_owned

            async def competitor_repairs_first(self, **kwargs):
                if self is fin:
                    await other_app._terminal_finalization.repair_owned(
                        session=kwargs["session"],
                        inactive_for_seconds=None,
                        previous_status=SessionStatus.COMPLETED,
                        required_run_epoch=kwargs["required_run_epoch"],
                    )
                return await orig_repair(self, **kwargs)

            with (
                patch.object(type(fin), "repair_owned", competitor_repairs_first),
                pytest.raises(SessionRunFenced, match="expected run epoch"),
            ):
                await _drain_resume(
                    app, "comp-repair", execution_deadline=ExecutionDeadline.after(240)
                )
            comp = await store.load("comp-repair")
            assert comp.run_epoch == 2 and comp.execution_deadline.expires_at is None

    asyncio.run(scenario())


@pytest.mark.parametrize("key", ["adopt", "other"])
def test_keyed_resume_losing_terminal_repair_replays_only_exact_decision(
    key, sqlite_resources, monkeypatch
) -> None:
    from cayu.sessions.event_queries import EventQuery

    def make_app(store):
        app = CayuApp(session_store=store, enable_logging=False)
        provider = ScriptedModelProvider(
            [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="plain", model="plain"))
        return app

    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = resources.own(SQLiteSessionStore(resources.path("repair.db")))
            other = resources.own(SQLiteSessionStore(resources.path("repair.db")))
            app = await stack.enter_async_context(make_app(store))
            winner = await stack.enter_async_context(make_app(other))
            sid = "keyed-repair"
            await seed_unfinalized(store, app, sid)
            finalization = app._terminal_finalization
            repair = type(finalization).repair_owned
            decisions = []

            async def complete_first(self, **kwargs):
                if self is finalization:
                    events = await _drain_resume(
                        winner, sid, expected_run_epoch=0, profile_adoption=make_intent("adopt")
                    )
                    assert events[-1].type is EventType.SESSION_COMPLETED
                    decisions.extend(
                        record
                        for record in await other.query_events(EventQuery(session_id=sid))
                        if record.event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    )
                return await repair(self, **kwargs)

            monkeypatch.setattr(type(finalization), "repair_owned", complete_first)
            stale = _drain_resume(app, sid, expected_run_epoch=0, profile_adoption=make_intent(key))
            if key == "adopt":
                (replay,) = await stale
                (decision,) = decisions
                assert replay.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                assert replay.id == f"cayu_event_{decision.sequence}"
                payload = dict(decision.event.payload)
                payload.pop("adoption_request_fingerprint")
                assert replay.payload == payload
            else:
                with pytest.raises(
                    SessionRunFenced,
                    match="expected run epoch 0, but the session moved to 4 during terminal repair",
                ):
                    await stale
            assert len(decisions) == 1
            assert (await store.load(sid)).run_epoch == 4

    asyncio.run(scenario())


def test_v1_dropping_adapter_receipt_check_and_single_planning_read(monkeypatch) -> None:
    class DroppingV1Adapter(InMemorySessionStore):
        invocation_lifecycle_command_version = 1

        async def transition_status_and_checkpoint(self, session_id, **kwargs):
            kwargs.pop("deadline_admission", None)
            return await super().transition_status_and_checkpoint(session_id, **kwargs)

    async def scenario() -> None:
        # 1. V1 adapter accepting **kwargs but dropping deadline_admission uses legacy path.
        v1_store = DroppingV1Adapter()
        async with _app(v1_store) as v1_app:
            await _run(v1_app, "v1-drop", "plain")
            dl = ExecutionDeadline.after(300, source="v1_req")
            events = await _drain_resume(v1_app, "v1-drop", execution_deadline=dl)
            assert events[-1].type is EventType.SESSION_COMPLETED
            saved = await v1_store.load("v1-drop")
            assert saved.execution_deadline.expires_at == dl.expires_at
            assert saved.execution_deadline.source == "v1_req"

        # 2. Receipt recording and replay validation both reject a forged deadline result.
        import cayu.runtime._invocation_lifecycle as lifecycle_mod

        mem = InMemorySessionStore()
        captured: list[AdmitInvocationCommand] = []
        orig_apply = lifecycle_mod.apply_invocation_lifecycle_command

        async def capture_admit(target_store, command):
            if type(command) is AdmitInvocationCommand and command.session_id == "forged":
                captured.append(command)
            return await orig_apply(target_store, command)

        async with _app(mem) as app:
            await _run(app, "forged", "plain")
            before_sess = await mem.load("forged")
            before_cp = await mem.load_checkpoint("forged")
            assert before_sess is not None
            with monkeypatch.context() as patched:
                patched.setattr(lifecycle_mod, "apply_invocation_lifecycle_command", capture_admit)
                await _drain_resume(
                    app, "forged", execution_deadline=ExecutionDeadline.after(120, source="req")
                )
            cmd = captured[0]
            forged_result = before_sess.model_copy(
                update={"status": SessionStatus.RUNNING, "run_epoch": before_sess.run_epoch + 1}
            )
            with pytest.raises(RuntimeError, match="forged its result snapshot"):
                lifecycle_mod.checkpoint_with_invocation_lifecycle_receipt(
                    before_cp,
                    cmd,
                    active_profile=cmd.target_active_profile,
                    result_session=forged_result,
                )
            forged_receipt = _invocation_lifecycle_command_receipt(
                cmd, active_profile=cmd.target_active_profile, result_session=forged_result
            )
            with pytest.raises(RuntimeError, match="forged its result snapshot"):
                _require_receipt_result_matches_command(forged_receipt, cmd, forged_result)

        # 3. Planning reads the checkpoint at most once (0 when RUNNING).
        from cayu.runtime._continuation_deadline import plan_continuation_deadline

        c_store = InMemorySessionStore()
        async with _app(c_store) as c_app:
            await _run(c_app, "count-cp", "plain")
            sess = await c_store.load("count-cp")
            req = ResumeRequest(
                session_id="count-cp",
                messages=[Message.text("user", "go")],
                execution_deadline=ExecutionDeadline.after(300),
            )
            cp_reads = 0
            orig_load_cp = c_store.load_checkpoint

            async def count_cp(session_id: str):
                nonlocal cp_reads
                cp_reads += 1
                return await orig_load_cp(session_id)

            with monkeypatch.context() as patched:
                patched.setattr(c_store, "load_checkpoint", count_cp)
                await plan_continuation_deadline(c_app, sess, req, participant_context=None)
                assert cp_reads == 1
                await c_store.update_status("count-cp", SessionStatus.RUNNING)
                running = await c_store.load("count-cp")
                cp_reads = 0
                await plan_continuation_deadline(c_app, running, req, participant_context=None)
                assert cp_reads == 0

    asyncio.run(scenario())


def test_wait_refusal_order_expired_explicit_disappearing_wake_and_stale_epoch(monkeypatch) -> None:
    async def scenario() -> None:
        expired = ExecutionDeadline(expires_at=datetime.now(UTC) - timedelta(seconds=5))

        # 1. All 6 expired-explicit non-wake cases raise ExecutionDeadlineExceeded; shorter event keeps ValueError.
        store = InMemorySessionStore()
        async with _app(store) as app:
            for agent, sid in (
                ("approval", "wait-appr"),
                ("user_input", "wait-inp"),
                ("plain", "clean-done"),
            ):
                events = await _run(app, sid, agent)
                expected_status = (
                    EventType.SESSION_COMPLETED
                    if agent == "plain"
                    else EventType.SESSION_INTERRUPTED
                )
                assert events[-1].type is expected_status
                before = await store.load(sid)
                for expected_epoch in (None, before.run_epoch + 9):
                    with pytest.raises(ExecutionDeadlineExceeded):
                        await _drain_resume(
                            app,
                            sid,
                            execution_deadline=expired,
                            expected_run_epoch=expected_epoch,
                        )
                    assert (await store.load(sid)).metadata == before.metadata
                    if agent != "plain":
                        async with task_event_deadline_scope(
                            ExecutionDeadline.after(120, source="task_event"), event_id="ev-short"
                        ):
                            with pytest.raises(ValueError, match="Cannot tighten"):
                                await _drain_resume(app, sid, expected_run_epoch=expected_epoch)
                        assert (await store.load(sid)).metadata == before.metadata
                if agent != "plain":
                    done = await _settle(app, sid, agent)
                    assert done[-1].type is EventType.SESSION_COMPLETED

        # 2. Live open wake: expired explicit rejects with explicit origin; tighter event refuses
        # before recovery; compatible scope keeps wake, stale-epoch, and disappearing-wake fences.
        clock = _Clock(datetime.now(UTC))
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        async with sleep_app(sessions, tasks, clock, arguments={"duration_seconds": 600}) as w_app:
            await _sleeping(w_app, sessions, "wake-stale")
            before = await sessions.load("wake-stale")
            for expected_epoch in (None, before.run_epoch + 9):
                with pytest.raises(ExecutionDeadlineExceeded) as exc_exp:
                    await _drain_resume(
                        w_app,
                        "wake-stale",
                        execution_deadline=expired,
                        expected_run_epoch=expected_epoch,
                    )
                assert "set explicitly with execution_deadline" in str(exc_exp.value)
            async with task_event_deadline_scope(
                ExecutionDeadline.after(120, source="task_event"), event_id="ev-short"
            ):
                for expected_epoch in (None, before.run_epoch + 9):
                    with pytest.raises(ValueError, match="Cannot tighten"):
                        await _drain_resume(w_app, "wake-stale", expected_run_epoch=expected_epoch)
            assert (await sessions.load("wake-stale")).metadata == before.metadata

            compat_limit = ExecutionDeadline.after(300, source="stored_compat")
            events = [
                ev
                async for ev in w_app.run(
                    RunRequest(
                        agent_name="sleeper",
                        session_id="wake-compat",
                        messages=[Message.text("user", "sleep")],
                        execution_deadline=compat_limit,
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            compat_cp = await sessions.load_checkpoint("wake-compat")
            compat_wake_id = compat_cp["pending_wake"]["continuation"]["input_id"]
            compat_before = await sessions.load("wake-compat")
            async with task_event_deadline_scope(
                ExecutionDeadline.after(600, source="task_event"), event_id="ev-compat"
            ):
                with pytest.raises(SessionWakeCheckpointPending):
                    await _drain_resume(w_app, "wake-compat")
                with pytest.raises(SessionRunFenced):
                    await _drain_resume(
                        w_app, "wake-compat", expected_run_epoch=compat_before.run_epoch + 9
                    )
            assert (await sessions.load("wake-compat")).metadata == compat_before.metadata

            orig_prepare = w_app._session_engine.prepare_resume

            async def settle_before_prepare(**kwargs):
                import contextvars

                clock.advance(601)
                await asyncio.create_task(
                    deliver_session_wake(w_app, session_id="wake-compat", wake_id=compat_wake_id),
                    context=contextvars.Context(),
                )
                return await orig_prepare(**kwargs)

            monkeypatch.setattr(w_app._session_engine, "prepare_resume", settle_before_prepare)
            with pytest.raises(SessionRunFenced):
                async with task_event_deadline_scope(
                    ExecutionDeadline.after(600, source="task_event"), event_id="ev-compat"
                ):
                    await _drain_resume(w_app, "wake-compat")
            assert (
                await sessions.load("wake-compat")
            ).execution_deadline.expires_at == compat_before.execution_deadline.expires_at

    asyncio.run(scenario())


def test_invalid_lifecycle_store_rejects_resume_without_replacing_deadline(
    sqlite_resources,
) -> None:
    class UnversionedSQLite(SQLiteSessionStore):
        pass

    async def scenario() -> None:
        prior = ExecutionDeadline.after(3600, source="prior")
        candidate = ExecutionDeadline.after(120, source="candidate")
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            db_path = resources.path("invalid-lifecycle.db")
            mem = InMemorySessionStore()
            sq = resources.own(SQLiteSessionStore(db_path))
            for store, sid in ((mem, "inv-mem"), (sq, "inv-sq")):
                app = await stack.enter_async_context(_app(store))
                await _run(app, sid, "plain", execution_deadline=prior)
                before = await store.load(sid)
                before_cp = await store.load_checkpoint(sid)
                store.load_checkpoint = store.load_checkpoint  # type: ignore[method-assign]
                with pytest.raises(NotImplementedError, match="lifecycle command version 1"):
                    await _drain_resume(app, sid, execution_deadline=candidate)
                after = await store.load(sid)
                assert (after.status, after.run_epoch, after.metadata) == (
                    before.status,
                    before.run_epoch,
                    before.metadata,
                )
                assert await store.load_checkpoint(sid) == before_cp
            sub = resources.own(UnversionedSQLite(db_path))
            sub_app = await stack.enter_async_context(_app(sub))
            before = await sub.load("inv-sq")
            with pytest.raises(NotImplementedError, match="lifecycle command version 1"):
                await _drain_resume(sub_app, "inv-sq", execution_deadline=candidate)
            after = await sub.load("inv-sq")
            assert (after.status, after.run_epoch, after.metadata) == (
                before.status,
                before.run_epoch,
                before.metadata,
            )

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_direct_transition_cannot_apply_deadline_admission_outside_typed_boundary(
    backend, sqlite_resources, request
) -> None:
    from cayu.events import Event
    from cayu.sessions._deadline_replacement import (
        ExecutionDeadlineAdmission,
        execution_deadline_metadata_snapshot,
        metadata_with_execution_deadline,
    )

    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = _owned_session_store(backend, resources, stack, request)
            app = await stack.enter_async_context(_app(store))
            sid = f"direct-guard-{backend}"
            prior = ExecutionDeadline.after(3600, source="prior")
            await _run(app, sid, "plain", execution_deadline=prior)
            before = await store.load(sid)
            expired = ExecutionDeadline(expires_at=datetime.now(UTC) - timedelta(seconds=5))
            plan = ExecutionDeadlineAdmission(
                session_instance_id=before.instance_id,
                expected_run_epoch=before.run_epoch,
                expected_status=before.status,
                expected_metadata=execution_deadline_metadata_snapshot(before.metadata),
                target_metadata=execution_deadline_metadata_snapshot(
                    metadata_with_execution_deadline(
                        before.metadata, expired, None, status=before.status
                    )
                ),
            )
            with pytest.raises(SessionRunFenced, match="typed lifecycle command boundary"):
                await store.transition_status_and_checkpoint(
                    sid,
                    from_statuses={SessionStatus.COMPLETED},
                    to_status=SessionStatus.COMPLETED,
                    checkpoint_transform=lambda _s, cp: cp,
                    deadline_admission=plan,
                )
            with pytest.raises(SessionRunFenced, match="typed lifecycle command boundary"):
                await store.transition_status_and_checkpoint(
                    sid,
                    from_statuses={SessionStatus.COMPLETED},
                    to_status=SessionStatus.RUNNING,
                    store_time_checkpoint_transform=lambda _s, cp, _now: cp,
                    result_checkpoint_transform=lambda _s, cp: cp,
                    interaction_started_event=Event(
                        type=EventType.INTERACTION_STARTED,
                        session_id=sid,
                        interaction_id="i-direct",
                    ),
                    interaction_source_messages=[Message.text("user", "next")],
                    deadline_admission=plan,
                )
            after = await store.load(sid)
            assert (after.status, after.run_epoch, after.metadata) == (
                before.status,
                before.run_epoch,
                before.metadata,
            )

    asyncio.run(scenario())


def test_incomplete_v1_adapters_refuse_before_replace_while_override_proceeds(
    sqlite_resources,
) -> None:
    from functools import wraps

    from cayu.sessions.store import SessionStore

    class NoActiveProfileV1(SQLiteSessionStore):
        invocation_lifecycle_command_version = 1
        supports_active_invocation_execution_profiles = False

    class NoProfileAdmitV1(SQLiteSessionStore):
        invocation_lifecycle_command_version = 1
        supports_execution_profile_admission = False

    class ForwardRejectV1(SQLiteSessionStore):
        invocation_lifecycle_command_version = 1

        async def reject_execution_profile_resume(self, *args, **kwargs):
            return await super().reject_execution_profile_resume(*args, **kwargs)

    class PlainForwardOverrideV1(SQLiteSessionStore):
        invocation_lifecycle_command_version = 1
        supports_execution_profile_admission = True

        def __init__(self, path, delegate: SQLiteSessionStore) -> None:
            super().__init__(path)
            self._delegate = delegate
            self.admit_calls = 0

        async def admit_session_invocation(self, session_id, *, admission):
            self.admit_calls += 1
            return await self._delegate.admit_session_invocation(session_id, admission=admission)

        async def reject_execution_profile_resume(self, *args, **kwargs):
            return await self._delegate.reject_execution_profile_resume(*args, **kwargs)

        async def reject_active_invocation_execution_profile(self, *args, **kwargs):
            return await self._delegate.reject_active_invocation_execution_profile(*args, **kwargs)

    class WrappedForwardOverrideV1(PlainForwardOverrideV1):
        invocation_lifecycle_command_version = 1
        supports_execution_profile_admission = True

        @wraps(SessionStore.admit_session_invocation)
        async def admit_session_invocation(self, session_id, *, admission):
            self.admit_calls += 1
            return await self._delegate.admit_session_invocation(session_id, admission=admission)

    async def scenario() -> None:
        prior = ExecutionDeadline.after(600, source="prior")
        candidate = ExecutionDeadline.after(120, source="candidate")
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            db_path = resources.path("incomplete-v1.db")
            seed = resources.own(SQLiteSessionStore(db_path))
            seed_app = await stack.enter_async_context(_app(seed))
            await _run(seed_app, "s-v1", "plain", execution_deadline=prior)
            before = await seed.load("s-v1")
            for cls in (NoActiveProfileV1, NoProfileAdmitV1, ForwardRejectV1):
                sub = resources.own(cls(db_path))
                sub_app = await stack.enter_async_context(_app(sub))
                for req_deadline in (candidate, ExecutionDeadline()):
                    with pytest.raises(NotImplementedError):
                        await _drain_resume(sub_app, "s-v1", execution_deadline=req_deadline)
                    after = await sub.load("s-v1")
                    assert (after.status, after.run_epoch, after.metadata) == (
                        before.status,
                        before.run_epoch,
                        before.metadata,
                    )
            for label, cls in (
                ("plain", PlainForwardOverrideV1),
                ("wrapped", WrappedForwardOverrideV1),
            ):
                fwd_path = resources.path(f"fwd-{label}.db")
                delegate = resources.own(SQLiteSessionStore(fwd_path))
                override = resources.own(cls(fwd_path, delegate))
                fwd_app = await stack.enter_async_context(_app(override))
                await _run(fwd_app, f"s-{label}", "plain", execution_deadline=prior)
                events = await _drain_resume(
                    fwd_app, f"s-{label}", execution_deadline=ExecutionDeadline()
                )
                assert override.admit_calls == 1
                assert events[-1].type is EventType.SESSION_COMPLETED
                assert (await override.load(f"s-{label}")).execution_deadline.expires_at is None
                assert len(await override.load_transcript(f"s-{label}")) == 4

    asyncio.run(scenario())


def test_expired_stored_deadline_with_open_wake_matrix(sqlite_resources, monkeypatch) -> None:
    import cayu.deadlines as deadline_module

    async def scenario() -> None:
        clock = _Clock(datetime.now(UTC))
        real_datetime = datetime
        offset_seconds = 0.0

        class ShiftedDatetime(real_datetime):
            @classmethod
            def now(cls, tz=None):
                return real_datetime.now(tz) + timedelta(seconds=offset_seconds)

        monkeypatch.setattr(deadline_module, "datetime", ShiftedDatetime)
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            sessions = resources.own(SQLiteSessionStore(resources.path("exp-wake-s.db")))
            tasks = resources.own(SQLiteTaskStore(resources.path("exp-wake-t.db"), clock=clock))
            calls: list = []
            app = await stack.enter_async_context(
                sleep_app(sessions, tasks, clock, calls=calls, arguments={"duration_seconds": 600})
            )
            events = [
                ev
                async for ev in app.run(
                    RunRequest(
                        agent_name="sleeper",
                        session_id="exp-wake",
                        messages=[Message.text("user", "sleep")],
                        execution_deadline=ExecutionDeadline.after(120, source="stored"),
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            before = await sessions.load("exp-wake")
            before_cp = await sessions.load_checkpoint("exp-wake")

            # While stored limit is live, expired explicit reports proposal; valid explicit reports wake.
            live_expired_req = ExecutionDeadline(
                expires_at=ShiftedDatetime.now(UTC) - timedelta(seconds=5), source="expired_req"
            )
            with pytest.raises(ExecutionDeadlineExceeded) as exc_live:
                await _drain_resume(app, "exp-wake", execution_deadline=live_expired_req)
            assert exc_live.value.diagnostics["source"] == "expired_req"
            assert "set explicitly with execution_deadline" in str(exc_live.value)
            with pytest.raises(SessionWakeCheckpointPending):
                await _drain_resume(
                    app, "exp-wake", execution_deadline=ExecutionDeadline.after(300, source="fresh")
                )

            # Once stored limit elapses, stored expiry wins for every open-wake request (incl. both-expired).
            offset_seconds = 180.0
            fresh = ExecutionDeadline.after(300, source="fresh")
            expired_req = ExecutionDeadline(
                expires_at=ShiftedDatetime.now(UTC) - timedelta(seconds=5), source="expired_req"
            )
            with pytest.raises(ExecutionDeadlineExceeded) as exc_both:
                await _drain_resume(app, "exp-wake", execution_deadline=expired_req)
            assert exc_both.value.diagnostics["source"] == "stored"
            for kwargs in (
                {"execution_deadline": fresh},
                {"execution_deadline": ExecutionDeadline()},
                {"execution_deadline": None},
                {"execution_deadline": fresh, "expected_run_epoch": before.run_epoch + 9},
                {"execution_deadline": fresh, "expected_session_instance_id": "wrong-inst"},
            ):
                with pytest.raises(ExecutionDeadlineExceeded) as exc_info:
                    await _drain_resume(app, "exp-wake", **kwargs)
                assert exc_info.value.diagnostics["source"] == "stored"
            with pytest.raises(ExecutionDeadlineExceeded):
                async with execution_deadline_scope(expired_req):
                    await _drain_resume(app, "exp-wake", execution_deadline=fresh)
            after = await sessions.load("exp-wake")
            assert (after.status, after.run_epoch, after.metadata) == (
                before.status,
                before.run_epoch,
                before.metadata,
            )
            assert await sessions.load_checkpoint("exp-wake") == before_cp
            assert len(calls) == 1

            # Handed-over wake follows the same stored-expiry rule.
            def hand_over(_session, cp):
                updated = dict(cp or {})
                wake = updated.pop("pending_wake")
                updated["pending_user_input"] = wake["continuation"]
                return updated

            await sessions.transform_checkpoint("exp-wake", hand_over)
            with pytest.raises(ExecutionDeadlineExceeded) as exc_hand:
                await _drain_resume(app, "exp-wake", execution_deadline=fresh)
            assert exc_hand.value.diagnostics["source"] == "stored"
            assert (await sessions.load("exp-wake")).metadata == before.metadata

    asyncio.run(scenario())


@pytest.mark.parametrize("wake_state", ["open", "handed_over"])
def test_live_wake_enclosing_limits_and_expired_recovery_claim_refuse_before_recovery(
    wake_state, skip_ahead, monkeypatch
) -> None:
    import contextvars

    async def scenario() -> None:
        clock = _Clock(skip_ahead.now())
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        calls: list = []
        async with sleep_app(
            sessions, tasks, clock, calls=calls, arguments={"duration_seconds": 600}
        ) as app:
            binding = _FlakyWakeBinding()
            app.register_environment(
                Environment(EnvironmentSpec(name="flaky"), binding=binding), default=True
            )
            sid = f"wake-outer-{wake_state}"
            events = [
                ev
                async for ev in app.run(
                    RunRequest(
                        agent_name="sleeper",
                        session_id=sid,
                        messages=[Message.text("user", "sleep")],
                        execution_deadline=ExecutionDeadline.after(1200, source="stored"),
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            cp = await sessions.load_checkpoint(sid)
            wake_id = cp["pending_wake"]["continuation"]["input_id"]
            if wake_state == "handed_over":
                clock.advance(601)
                binding.fail_next = True
                with pytest.raises(SessionWakeNotContinued):
                    await deliver_session_wake(app, session_id=sid, wake_id=wake_id)
            before = await sessions.load(sid)
            before_cp = await sessions.load_checkpoint(sid)

            # Clean wake: tighter outer rejects omitted/long/short-valid proposals; wider outer
            # still rejects overlong or unbounded proposals while compatible bounds reach wake.
            async with execution_deadline_scope(ExecutionDeadline.after(60, source="outer")):
                for req in (
                    None,
                    ExecutionDeadline.after(150, source="long"),
                    ExecutionDeadline.after(30, source="short"),
                ):
                    with pytest.raises(ValueError, match="Cannot tighten"):
                        await _drain_resume(app, sid, execution_deadline=req)
            async with execution_deadline_scope(ExecutionDeadline.after(1300, source="outer")):
                for req in (ExecutionDeadline.after(1500, source="over"), ExecutionDeadline()):
                    with pytest.raises(ValueError, match="Cannot tighten"):
                        await _drain_resume(app, sid, execution_deadline=req)
                with pytest.raises(SessionWakeCheckpointPending):
                    await _drain_resume(
                        app, sid, execution_deadline=ExecutionDeadline.after(1250, source="fit")
                    )
            after_clean = await sessions.load(sid)
            assert (after_clean.run_epoch, after_clean.metadata) == (
                before.run_epoch,
                before.metadata,
            )
            assert await sessions.load_checkpoint(sid) == before_cp
            assert len(calls) == 1

            # Expired recovery claim: tighter outer or shorter worker event refuses before
            # recovery (preserving claim, epoch, deadline), while unscoped resume still fences.
            claim = await app._recovery_ownership.claim(session=before, inactive_for_seconds=None)
            assert claim is not None
            try:
                skip_ahead(302)
                monkeypatch.setattr(sessions, "_ownership_clock", skip_ahead.now)
                claimed = await sessions.load(sid)
                claimed_cp = await sessions.load_checkpoint(sid)
                assert "incomplete_session_recovery_claim" in claimed_cp

                async def run_tighter_cases() -> None:
                    async with execution_deadline_scope(ExecutionDeadline.after(60, source="o")):
                        for req in (
                            None,
                            ExecutionDeadline.after(150, source="long"),
                            ExecutionDeadline.after(30, source="short"),
                        ):
                            with pytest.raises(ValueError, match="Cannot tighten"):
                                await _drain_resume(app, sid, execution_deadline=req)
                        async with task_event_deadline_scope(
                            ExecutionDeadline.after(90, source="evt"), event_id="evt-outer"
                        ):
                            with pytest.raises(ValueError, match="Cannot tighten"):
                                await _drain_resume(
                                    app, sid, execution_deadline=ExecutionDeadline.after(150)
                                )
                    async with task_event_deadline_scope(
                        ExecutionDeadline.after(30, source="evt"), event_id="evt-short"
                    ):
                        with pytest.raises(ValueError, match="Cannot tighten"):
                            await send_turn(
                                app,
                                TurnRequest(
                                    agent_name="sleeper",
                                    session_id=sid,
                                    messages=[Message.text("user", "event")],
                                ),
                            )

                await asyncio.create_task(run_tighter_cases(), context=contextvars.Context())
                intact = await sessions.load(sid)
                assert (intact.run_epoch, intact.metadata) == (claimed.run_epoch, claimed.metadata)
                assert await sessions.load_checkpoint(sid) == claimed_cp
                assert len(calls) == 1

                async def run_unscoped() -> None:
                    with pytest.raises(ValueError, match="fenced an expired"):
                        await _drain_resume(app, sid)

                await asyncio.create_task(run_unscoped(), context=contextvars.Context())
                fenced = await sessions.load(sid)
                assert fenced.run_epoch == claimed.run_epoch + 2
                assert fenced.metadata == claimed.metadata
                assert "incomplete_session_recovery_claim" not in (
                    await sessions.load_checkpoint(sid)
                )
                assert len(calls) == 1
            finally:
                await app._recovery_ownership.cleanup_claim(
                    authority=claim.require_authority(),
                    authoritative_failure=None,
                    claim_has_not_dispatched_work=True,
                )

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_explicit_resume_keeps_local_monotonic_bound_across_wall_clock_rollback(
    backend, sqlite_resources, request, monkeypatch
) -> None:
    import time
    from types import SimpleNamespace

    import cayu.deadlines as deadline_module
    import cayu.sessions._deadline_replacement as replacement_module

    wall_offset = 0.0
    mono_offset = 0.0
    real_datetime = datetime
    real_monotonic = time.monotonic

    class RollbackDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime.now(tz) + timedelta(seconds=wall_offset)

    monkeypatch.setattr(deadline_module, "datetime", RollbackDatetime)
    monkeypatch.setattr(
        deadline_module,
        "time",
        SimpleNamespace(monotonic=lambda: real_monotonic() + mono_offset),
    )

    async def scenario() -> None:
        nonlocal wall_offset, mono_offset
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = _owned_session_store(backend, resources, stack, request)
            if backend in ("memory", "sqlite"):
                monkeypatch.setattr(store, "_ownership_clock", lambda: RollbackDatetime.now(UTC))
            observed: list[tuple[ExecutionDeadline, float | None]] = []

            def respond(_req):
                cur = current_execution_deadline()
                observed.append((cur, cur.remaining_seconds()))
                return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]

            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"))
            await stack.enter_async_context(app)

            sid = f"rollback-explicit-{backend}-{uuid4().hex[:8]}"
            await _run(app, sid, "plain")
            before = await store.load(sid)
            before_cp = await store.load_checkpoint(sid)
            before_tx = await store.load_transcript(sid)
            assert len(observed) == 1

            # 1. Step wall clock backward during resume setup, then advance past original
            # monotonic expiry while store UTC remains before expires_at.
            dl = ExecutionDeadline.after(60, source="explicit_rollback")
            store_now_checks: list[datetime] = []
            orig_require = replacement_module.require_execution_deadline_admission

            def spy_require(session, admission, *, now=None):
                if now is not None:
                    store_now_checks.append(now)
                return orig_require(session, admission, now=now)

            orig_fork_scope = app._fork_workspace_scope
            orig_prepare = app._session_engine.prepare_resume

            async def step_back_wall(session):
                nonlocal wall_offset
                wall_offset = -90.0
                return await orig_fork_scope(session)

            async def elapse_past_local_bound(**kwargs):
                nonlocal wall_offset, mono_offset
                wall_offset += 61.0
                mono_offset += 61.0
                return await orig_prepare(**kwargs)

            with monkeypatch.context() as scoped:
                scoped.setattr(
                    replacement_module, "require_execution_deadline_admission", spy_require
                )
                scoped.setattr(app, "_fork_workspace_scope", step_back_wall)
                scoped.setattr(app._session_engine, "prepare_resume", elapse_past_local_bound)
                with pytest.raises(ExecutionDeadlineExceeded) as exc_info:
                    await _drain_resume(app, sid, execution_deadline=dl)

            assert exc_info.value.diagnostics["source"] == "explicit_rollback"
            assert exc_info.value.diagnostics["denied_stage"] == "resume"
            assert store_now_checks and all(now < dl.expires_at for now in store_now_checks)
            after = await store.load(sid)
            assert (after.status, after.run_epoch, after.metadata) == (
                before.status,
                before.run_epoch,
                before.metadata,
            )
            assert await store.load_checkpoint(sid) == before_cp
            assert await store.load_transcript(sid) == before_tx
            assert len(observed) == 1

            # 2. Live non-expired explicit proposal remains capped at its local monotonic bound
            # after a backward wall-clock step.
            wall_offset = 0.0
            mono_offset = 0.0
            live_dl = ExecutionDeadline.after(120, source="live_rollback")
            wall_offset = -300.0
            events = await _drain_resume(app, sid, execution_deadline=live_dl)
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert len(observed) == 2
            provider_dl, provider_remaining = observed[-1]
            assert provider_dl.expires_at == live_dl.expires_at
            assert provider_remaining is not None and provider_remaining <= 120.0
            assert (await store.load(sid)).execution_deadline.expires_at == live_dl.expires_at

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_concurrent_profile_adoption_pre_prepare_replays_exact_decision_and_fences_miss(
    backend, sqlite_resources, request, monkeypatch
) -> None:
    import contextvars

    from cayu.events import event_durable_sequence
    from cayu.sessions.event_queries import EventQuery

    async def scenario() -> None:
        async with sqlite_resources as resources, AsyncExitStack() as stack:
            store = _owned_session_store(backend, resources, stack, request)
            provider_calls = 0
            replacement_calls = 0
            in_replacement_fixture = False

            def respond(_req):
                nonlocal provider_calls, replacement_calls
                if in_replacement_fixture:
                    replacement_calls += 1
                else:
                    provider_calls += 1
                return [ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]

            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
            app.register_agent(AgentSpec(name="plain", model="plain"))
            await stack.enter_async_context(app)

            async def stored_decision_oracle(sid: str, key: str):
                decisions = [
                    ev
                    for ev in await store.load_events(sid)
                    if ev.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    and ev.payload.get("idempotency_identity") == key
                ]
                assert len(decisions) == 1
                decision = decisions[0]
                records = await store.query_events(
                    EventQuery(session_id=sid, event_id=decision.id, limit=2)
                )
                assert len(records) == 1
                public_payload = dict(decision.payload)
                fingerprint = public_payload.pop("adoption_request_fingerprint")
                assert isinstance(fingerprint, str) and len(fingerprint) == 64
                return records[0], f"cayu_event_{records[0].sequence}", public_payload

            async def run_raced(sid: str, *, loser_kw: dict, action, on_release=None):
                entered = asyncio.Event()
                release = asyncio.Event()
                orig_prepare = app._session_engine.prepare_resume

                async def gate(**kwargs):
                    if not entered.is_set():
                        entered.set()
                        await asyncio.wait_for(release.wait(), timeout=15)
                    return await orig_prepare(**kwargs)

                with monkeypatch.context() as scoped:
                    scoped.setattr(app._session_engine, "prepare_resume", gate)
                    loser = asyncio.create_task(_drain_resume(app, sid, **loser_kw))
                    action_result = None
                    try:
                        await asyncio.wait_for(entered.wait(), timeout=15)
                        action_result = await action()
                        if on_release is not None:
                            await on_release(scoped, loser)
                    finally:
                        release.set()
                        loser_outcome = (await asyncio.gather(loser, return_exceptions=True))[0]
                return action_result, loser_outcome

            # 1. Exact overlap (omitted & explicit deadline) vs stored record + projection race.
            async def run_overlap_case(label: str, proposal: ExecutionDeadline | None) -> None:
                sid = f"profile-replay-{backend}-{label}-{uuid4().hex[:8]}"
                await _run(app, sid, "plain")
                calls_after_seed = provider_calls
                intent = make_intent(f"adopt-{label}")
                kw = {"profile_adoption": intent, "execution_deadline": proposal}
                captured: dict[str, object] = {}

                async def observe_before_release(scoped, loser_task):
                    nonlocal in_replacement_fixture
                    record, expected_id, public_payload = await stored_decision_oracle(
                        sid, intent.idempotency_key
                    )
                    winner_session = await store.load(sid)
                    captured.update(
                        record=record,
                        expected_id=expected_id,
                        public_payload=public_payload,
                        winner_state=(
                            winner_session.run_epoch,
                            winner_session.metadata,
                            await store.load_checkpoint(sid),
                            await store.load_transcript(sid),
                        ),
                        queries=0,
                        proj_calls=0,
                        incoming_seq=None,
                    )
                    orig_query = store.query_events

                    async def count_query(query, *args, **kwargs):
                        if (
                            asyncio.current_task() is loser_task
                            and getattr(query, "event_id", None) == record.event.id
                        ):
                            captured["queries"] = int(captured["queries"]) + 1
                        return await orig_query(query, *args, **kwargs)

                    scoped.setattr(store, "query_events", count_query)
                    if label == "unchanged":
                        orig_proj = app._project_emitted_event_for_public_api

                        async def replace_at_projection(event):
                            nonlocal in_replacement_fixture
                            if (
                                asyncio.current_task() is loser_task
                                and event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                            ):
                                captured["proj_calls"] = int(captured["proj_calls"]) + 1
                                captured["incoming_seq"] = event_durable_sequence(event)

                                async def replace_session() -> None:
                                    nonlocal in_replacement_fixture
                                    in_replacement_fixture = True
                                    try:
                                        await store.delete_session(sid)
                                        await _run(app, sid, "plain")
                                        await _drain_resume(
                                            app,
                                            sid,
                                            profile_adoption=make_intent(
                                                intent.idempotency_key, "Replacement reason"
                                            ),
                                        )
                                    finally:
                                        in_replacement_fixture = False

                                await asyncio.create_task(
                                    replace_session(), context=contextvars.Context()
                                )
                                replaced = await store.load(sid)
                                assert replaced.instance_id != winner_session.instance_id
                            return await orig_proj(event)

                        scoped.setattr(
                            app, "_project_emitted_event_for_public_api", replace_at_projection
                        )

                winner_events, loser_outcome = await run_raced(
                    sid,
                    loser_kw=kw,
                    action=lambda: _drain_resume(app, sid, **kw),
                    on_release=observe_before_release,
                )
                assert winner_events is not None
                assert winner_events[-1].type is EventType.SESSION_COMPLETED
                assert not isinstance(loser_outcome, BaseException), loser_outcome
                assert len(loser_outcome) == 1
                replayed = loser_outcome[0]
                assert replayed.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                assert replayed.id == captured["expected_id"]
                assert "adoption_request_fingerprint" not in replayed.payload
                assert replayed.payload == captured["public_payload"]
                assert captured["queries"] == 1
                assert provider_calls == calls_after_seed + 1
                if label == "unchanged":
                    assert captured["proj_calls"] == 1
                    assert captured["incoming_seq"] == captured["record"].sequence
                    assert replayed.payload["reason"] == "Adopt once"
                    assert replacement_calls == 2
                else:
                    after = await store.load(sid)
                    assert (
                        after.run_epoch,
                        after.metadata,
                        await store.load_checkpoint(sid),
                        await store.load_transcript(sid),
                    ) == captured["winner_state"]
                    assert after.execution_deadline.expires_at == proposal.expires_at

            await run_overlap_case("unchanged", None)
            await run_overlap_case("explicit", ExecutionDeadline.after(300))

            # 2. Same-epoch deadline edit preserves exact replay and the operator's edit.
            sid_edit = f"profile-edit-{backend}-{uuid4().hex[:8]}"
            await _run(app, sid_edit, "plain")
            edit_intent = make_intent("adopt-edit")
            await _drain_resume(app, sid_edit, profile_adoption=edit_intent)
            edit_record, edit_id, edit_payload = await stored_decision_oracle(
                sid_edit, edit_intent.idempotency_key
            )
            calls_before_edit = provider_calls
            edit_dl = ExecutionDeadline.after(900, source="operator_edit")

            async def apply_same_epoch_edit():
                settled = await store.load(sid_edit)
                await store.replace_execution_deadline(
                    sid_edit,
                    edit_dl,
                    expected_session_instance_id=settled.instance_id,
                    expected_run_epoch=settled.run_epoch,
                )
                after_edit = await store.load(sid_edit)
                return (
                    after_edit.run_epoch,
                    after_edit.metadata,
                    await store.load_checkpoint(sid_edit),
                    await store.load_transcript(sid_edit),
                )

            edited_state, edit_outcome = await run_raced(
                sid_edit,
                loser_kw={"profile_adoption": edit_intent},
                action=apply_same_epoch_edit,
            )
            assert not isinstance(edit_outcome, BaseException), edit_outcome
            assert len(edit_outcome) == 1
            assert edit_outcome[0].id == edit_id
            assert edit_outcome[0].payload == edit_payload
            assert provider_calls == calls_before_edit
            after_edit_session = await store.load(sid_edit)
            assert (
                after_edit_session.run_epoch,
                after_edit_session.metadata,
                await store.load_checkpoint(sid_edit),
                await store.load_transcript(sid_edit),
            ) == edited_state
            assert after_edit_session.execution_deadline.expires_at == edit_dl.expires_at
            assert edit_record.sequence >= 1

            # 3. Missing-key winner and non-keyed stale overlap both fence without extra work.
            for miss_label, loser_kw in (
                ("missing-key", {"profile_adoption": make_intent("adopt-miss", "Missing")}),
                ("non-keyed", {}),
            ):
                sid_miss = f"profile-{miss_label}-{backend}-{uuid4().hex[:8]}"
                await _run(app, sid_miss, "plain")
                calls_before_miss = provider_calls
                winner_events, loser_outcome = await run_raced(
                    sid_miss,
                    loser_kw=loser_kw,
                    action=lambda sid=sid_miss: _drain_resume(app, sid),
                )
                assert winner_events is not None
                assert winner_events[-1].type is EventType.SESSION_COMPLETED
                assert isinstance(loser_outcome, SessionRunFenced)
                assert provider_calls == calls_before_miss + 1
                assert len(await store.load_transcript(sid_miss)) == 4

    asyncio.run(scenario())
