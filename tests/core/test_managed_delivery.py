"""Tests for private durable TaskSteps managed delivery sender."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import ClassVar
from unittest.mock import patch
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.approvals.wakes import pending_session_wake_from_checkpoint
from cayu.knowledge.access import session_knowledge_labels
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.resource_access import (
    ResourceAccessGrant,
    ResourceAccessPolicy,
    admit_access,
    execution_access,
)
from cayu.runtime._checkpoint_store import _RuntimeCheckpointSessionStore
from cayu.runtime._delivery_outcome import _CompletedDeliveryProof
from cayu.runtime._first_delivery import _FirstDeliveryConflict, _FirstDeliveryPin
from cayu.runtime._settled_delivery import (
    _SettledDeliveryConflict,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
    _SettledDeliveryPreparation,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, SessionRunFenced, SessionStatus
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope, SessionAccessSelector
from cayu.sessions._invocation_lifecycle import CreateInvocationCommand, InvocationMutationResult
from cayu.sessions.records import PendingActionKind
from cayu.storage import SQLiteSessionStore
from cayu.storage.task_steps_sqlite import SQLiteTaskStepStore
from cayu.storage.tasks_sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskClaimLost,
    TaskCreate,
    TaskQuery,
    TaskStatus,
    TaskSteps,
    complete_managed_task,
    run_task_worker,
    task_steps,
)
from cayu.tasks._managed_delivery import (
    _delivery_step_name,
    _managed_delivery_task_input,
    _ManagedDeliveryInputError,
    _ManagedDeliveryKind,
    _ManagedDeliveryOutcome,
    _ManagedDeliveryOwnershipError,
    _ManagedDeliveryScope,
    _ManagedDeliveryStateError,
    _ManagedDeliveryStatus,
    _run_managed_text_delivery,
    _serialize_preparation,
    _TaskStepDeliveryOwner,
)
from cayu.tools import SleepUntilTool


class _PortableProvider(ModelProvider):
    name = "portable-owner-test"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version="1", implementation_version="1"
        )

    def __init__(
        self,
        calls: list[int],
        *,
        gate_call: int | None = None,
        entered: asyncio.Event | None = None,
        release: asyncio.Event | None = None,
        sleep_call: int | None = None,
    ) -> None:
        self._calls = calls
        self._gate_call = gate_call
        self._entered = entered
        self._release = release
        self._sleep_call = sleep_call

    async def stream(self, request):
        num = len(self._calls) + 1
        self._calls.append(num)
        if self._sleep_call == num:
            yield ModelStreamEvent.tool_call(
                id=f"sleep-{num}",
                name="sleep_until",
                arguments={"duration_seconds": 3600},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        if self._gate_call == num and self._entered is not None and self._release is not None:
            self._entered.set()
            await self._release.wait()
        yield ModelStreamEvent.text_delta(f"reply-secret-{num}")
        yield ModelStreamEvent.completed()


class _ManualClock:
    def __init__(self, current: datetime) -> None:
        self.current = current

    def __call__(self) -> datetime:
        return self.current


class _NoLeaseClockTaskStore(InMemoryTaskStore):
    supports_lease_clock: ClassVar[bool] = False


def _make_stores(backend: str, resources, prefix: str = "s", *, ownership_clock=None):
    if backend == "memory":
        return (
            InMemorySessionStore(),
            InMemoryTaskStore(ownership_clock=ownership_clock),
            InMemoryTaskStepStore(),
        )
    return (
        resources.own(SQLiteSessionStore(resources.path(f"{prefix}-sessions.db"))),
        resources.own(
            SQLiteTaskStore(resources.path(f"{prefix}-tasks.db"), ownership_clock=ownership_clock)
        ),
        resources.own(SQLiteTaskStepStore(resources.path(f"{prefix}-tasks.db"))),
    )


def _make_app(
    sessions,
    tasks,
    steps,
    calls: list[int],
    *,
    policy: ResourceAccessPolicy | None = None,
    gate_call: int | None = None,
    entered: asyncio.Event | None = None,
    release: asyncio.Event | None = None,
    sleep_call: int | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        task_step_store=steps,
        enable_logging=False,
        resource_access_policy=policy,
    )
    app.register_provider(
        _PortableProvider(
            calls, gate_call=gate_call, entered=entered, release=release, sleep_call=sleep_call
        ),
        default=True,
    )
    tools = [SleepUntilTool()] if sleep_call is not None else []
    app.register_agent(AgentSpec(name="plain", model="plain"), tools=tools)
    return app


async def _run_sender_in_worker(
    app, tasks, scope: _ManagedDeliveryScope, worker_id: str
) -> _ManagedDeliveryOutcome:
    stop = asyncio.Event()
    observed: list[_ManagedDeliveryOutcome] = []

    async def handler(a, task, wid):
        try:
            outcome = await _run_managed_text_delivery(a, tasks, task, wid, scope=scope)
            observed.append(outcome)
            if outcome.status is _ManagedDeliveryStatus.COMPLETED:
                await complete_managed_task(tasks, task, wid, outcome.to_result_dict())
        finally:
            stop.set()

    await run_task_worker(
        app,
        tasks,
        handler,
        worker_id=worker_id,
        query=TaskQuery(type="delivery"),
        lease_seconds=10,
        poll_interval_s=0.02,
        concurrency=1,
        stop=stop,
    )
    assert len(observed) == 1
    return observed[0]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_first_and_settled_managed_delivery_and_restart_repeat(
    backend: str, sqlite_resources
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources, "happy")
            calls: list[int] = []
            scope = _ManagedDeliveryScope(
                task_store_namespace=f"tasks-{backend}",
                session_store_namespace=f"sessions-{backend}",
                caller_scope="host-1",
                access_scope="default",
            )
            sid = f"managed-{backend}"
            pin1 = _FirstDeliveryPin(sid, "plain", "secret-prompt-1")
            # 1. Fresh root delivery completes only on exact proof; content-free result.
            t1 = await tasks.create_task(
                TaskCreate(
                    task_id="t-first",
                    type="delivery",
                    labels=_TASK_LABELS,
                    input=_managed_delivery_task_input(event_key="ev-1", pin=pin1, scope=scope),
                    restartable=True,
                    max_restarts=2,
                )
            )
            async with _make_app(sessions, tasks, steps, calls) as app:
                out1 = await _run_sender_in_worker(app, tasks, scope, "w1")
                assert out1.status is _ManagedDeliveryStatus.COMPLETED and out1.elected
                done1 = await tasks.load_task("t-first")
                assert done1 is not None and done1.status is TaskStatus.COMPLETED
                assert done1.result is not None and done1.result["completed_turn_proved"] is True
                assert "secret-prompt-1" not in str(done1.result)
                assert "reply-secret-1" not in str(done1.result)
                assert len(calls) == 1

            # 2. Reopen SQLite (or fresh app) and deliver settled turn via delivery_input step.
            if backend == "sqlite":
                await steps.close()
                await tasks.close()
                await sessions.close()
                sessions, tasks, steps = _make_stores(backend, resources, "happy")
            s1 = await sessions.load(sid)
            assert s1 is not None and s1.status is SessionStatus.COMPLETED and s1.run_epoch == 2
            assert s1.labels == _TASK_LABELS and s1.invocation.resource_access is None
            assert s1.parent_session_id is None and s1.causal_budget_id == sid
            assert done1.session_id is None and done1.session_instance_id is None
            pin2 = _SettledDeliveryPin(
                session_id=sid,
                session_instance_id=s1.instance_id,
                expected_run_epoch=2,
                agent_name="plain",
                text="secret-prompt-2",
            )
            # Standing-task pattern: task.input carries standing metadata, while delivery_input
            # is loaded from a first-write task step and passed via keyword delivery_input.
            t2 = await tasks.create_task(
                TaskCreate(
                    task_id="t-standing",
                    type="standing",
                    input={"standing_event": "ev-2", "seq": 1},
                    restartable=True,
                    max_restarts=2,
                )
            )
            step_pin = _managed_delivery_task_input(event_key="ev-2", pin=pin2, scope=scope)
            saved_pin = (await task_steps(steps, t2).save("standing-pin", step_pin)).result
            claimed2 = await tasks.claim_task("w2", query=TaskQuery(type="standing"))
            assert claimed2 is not None and claimed2.id == "t-standing"
            async with _make_app(sessions, tasks, steps, calls) as app2:
                out2 = await _run_managed_text_delivery(
                    app2, tasks, claimed2, "w2", scope=scope, delivery_input=saved_pin
                )
                assert out2.status is _ManagedDeliveryStatus.COMPLETED and out2.elected
                assert out2.admitted_run_epoch == 3 and out2.completion is not None
                assert out2.completion.released_run_epoch == 4 and len(calls) == 2
                resumed = await sessions.load(sid)
                assert resumed is not None and resumed.labels == _TASK_LABELS

                # Mutating live task.input (including type-only 1 -> True) is still rejected
                # even when delivery_input is supplied separately.
                mutated2 = claimed2.model_copy(
                    update={"input": {"standing_event": "ev-2", "seq": True}}
                )
                with (
                    patch.object(tasks, "load_task", return_value=mutated2),
                    pytest.raises(_ManagedDeliveryOwnershipError),
                ):
                    await _run_managed_text_delivery(
                        app2, tasks, claimed2, "w2", scope=scope, delivery_input=saved_pin
                    )

                # 3. Simulated restart of Turn 1 observes COMPLETED read-only, zero writes/calls.
                tx_before = await sessions.load_transcript(sid)
                ev_before = await sessions.load_events(sid)
                restarted = t1.model_copy(
                    update={
                        "status": TaskStatus.CLAIMED,
                        "worker_id": "w3",
                        "claim_generation": 2,
                        "lease_expires_at": datetime.now(UTC) + timedelta(seconds=30),
                    }
                )
                with patch.object(tasks, "load_task", return_value=restarted):
                    obs = await _run_managed_text_delivery(
                        app2, tasks, restarted, "w3", scope=scope
                    )
                assert obs.status is _ManagedDeliveryStatus.COMPLETED and not obs.elected
                assert type(obs.completion) is _CompletedDeliveryProof
                assert obs.completion.admitted_run_epoch == 1
                assert obs.completion.released_run_epoch == 2 and len(calls) == 2
                assert await sessions.load_transcript(sid) == tx_before
                assert await sessions.load_events(sid) == ev_before

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_lost_reservation_replay_interrupted_and_sleep_distinct_from_completed(
    backend: str, sqlite_resources
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources, "noncomp")
            calls: list[int] = []
            entered = asyncio.Event()
            release = asyncio.Event()
            scope = _ManagedDeliveryScope("tasks", "sessions", "host", "default")
            # 1. Lost reservation before preparation -> UNKNOWN, zero sends, claim preserved.
            pin_lost = _FirstDeliveryPin(f"lost-{backend}", "plain", "lost-text")
            t_lost = await tasks.create_task(
                TaskCreate(
                    task_id="t-lost",
                    type="delivery",
                    input=_managed_delivery_task_input(
                        event_key="ev-lost", pin=pin_lost, scope=scope
                    ),
                    restartable=True,
                )
            )
            step_name = _delivery_step_name(
                scope=scope, binding=None, task=t_lost, event_key="ev-lost"
            )
            await task_steps(steps, t_lost).begin(
                step_name,
                {
                    "schema": 1,
                    "kind": "first",
                    "intent": pin_lost.intent_sha256,
                    "nonce": "prior-nonce",
                    "worker": "dead-w",
                    "generation": 1,
                },
            )
            async with _make_app(
                sessions,
                tasks,
                steps,
                calls,
                gate_call=1,
                entered=entered,
                release=release,
                sleep_call=2,
            ) as app:
                c_lost = await tasks.claim_task("w-lost", query=TaskQuery(type="delivery"))
                assert c_lost is not None and c_lost.id == "t-lost"
                out_lost = await _run_managed_text_delivery(
                    app, tasks, c_lost, "w-lost", scope=scope
                )
                assert out_lost.status is _ManagedDeliveryStatus.UNKNOWN
                assert not out_lost.elected and out_lost.completion is None
                assert out_lost.step_claim is not None
                assert await sessions.load(pin_lost.session_id) is None and len(calls) == 0

                # 2. Fresh send hitting lost-reply CREATE replay returns ADMITTED (NOT COMPLETED).
                pin_rep = _FirstDeliveryPin(f"rep-{backend}", "plain", "rep-text")
                await tasks.create_task(
                    TaskCreate(
                        task_id="t-replay",
                        type="delivery",
                        input=_managed_delivery_task_input(
                            event_key="ev-rep", pin=pin_rep, scope=scope
                        ),
                    )
                )
                c_rep = await tasks.claim_task("w-rep", query=TaskQuery(type="delivery"))
                assert c_rep is not None and c_rep.id == "t-replay"
                orig_apply = _RuntimeCheckpointSessionStore.apply_invocation_lifecycle_command

                async def return_replayed(adapter_self, cmd):
                    res = await orig_apply(adapter_self, cmd)
                    if (
                        isinstance(cmd, CreateInvocationCommand)
                        and cmd.session_id == pin_rep.session_id
                    ):
                        return InvocationMutationResult(
                            session=res.session, active_profile=res.active_profile, replayed=True
                        )
                    return res

                with patch.object(
                    _RuntimeCheckpointSessionStore,
                    "apply_invocation_lifecycle_command",
                    return_replayed,
                ):
                    out_rep = await _run_managed_text_delivery(
                        app, tasks, c_rep, "w-rep", scope=scope
                    )
                assert out_rep.status is _ManagedDeliveryStatus.ADMITTED
                assert out_rep.completion is None and len(calls) == 0

                # 3. Interrupted mid-provider: restarted worker sees ADMITTED, zero second send.
                pin_int = _FirstDeliveryPin(f"int-{backend}", "plain", "slow-text")
                await tasks.create_task(
                    TaskCreate(
                        task_id="t-int",
                        type="delivery",
                        input=_managed_delivery_task_input(
                            event_key="ev-int", pin=pin_int, scope=scope
                        ),
                        restartable=True,
                        max_restarts=1,
                    )
                )
                c_int = await tasks.claim_task("w-int-1", query=TaskQuery(type="delivery"))
                assert c_int is not None and c_int.id == "t-int"
                run_task = resources.task(
                    _run_managed_text_delivery(app, tasks, c_int, "w-int-1", scope=scope)
                )
                try:
                    await asyncio.wait_for(entered.wait(), timeout=5)
                    run_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await run_task
                finally:
                    release.set()
                    await asyncio.gather(run_task, return_exceptions=True)
                assert len(calls) == 1
                restarted_int = c_int.model_copy(
                    update={
                        "worker_id": "w-int-2",
                        "claim_generation": 2,
                        "lease_expires_at": datetime.now(UTC) + timedelta(seconds=30),
                    }
                )
                with patch.object(tasks, "load_task", return_value=restarted_int):
                    obs_int = await _run_managed_text_delivery(
                        app, tasks, restarted_int, "w-int-2", scope=scope
                    )
                assert obs_int.status is _ManagedDeliveryStatus.ADMITTED
                assert obs_int.completion is None and not obs_int.elected and len(calls) == 1

                # 4. Waiting on sleep (SleepUntilTool) returns ADMITTED (distinct from COMPLETED).
                pin_sleep = _FirstDeliveryPin(f"sleep-{backend}", "plain", "sleep-now")
                await tasks.create_task(
                    TaskCreate(
                        task_id="t-sleep",
                        type="delivery",
                        input=_managed_delivery_task_input(
                            event_key="ev-sleep", pin=pin_sleep, scope=scope
                        ),
                    )
                )
                c_sleep = await tasks.claim_task("w-sleep", query=TaskQuery(type="delivery"))
                assert c_sleep is not None and c_sleep.id == "t-sleep"
                out_sleep = await _run_managed_text_delivery(
                    app, tasks, c_sleep, "w-sleep", scope=scope
                )
                assert out_sleep.status is _ManagedDeliveryStatus.ADMITTED
                assert out_sleep.completion is None and out_sleep.elected and len(calls) == 2
                sleeping = await sessions.load(pin_sleep.session_id)
                assert sleeping is not None and sleeping.status is SessionStatus.INTERRUPTED
                wake = pending_session_wake_from_checkpoint(
                    await sessions.load_checkpoint(sleeping.id)
                )
                assert (
                    wake is not None
                    and wake.continuation.source_interaction_id == out_sleep.interaction_id
                )
                pending = await sessions.query_pending_actions_for_sessions([sleeping.id])
                assert not pending.issues
                [action] = pending.actions
                assert action.kind is PendingActionKind.WAKE and action.tool_call_id == "sleep-2"
                assert action.wake_id == wake.wake_id and action.wake_at == wake.timer.deadline
                timer = await tasks.load_task(wake.timer.task_id)
                assert timer is not None and timer.status is TaskStatus.PENDING
                assert timer.available_at == wake.timer.deadline > datetime.now(UTC)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_lease_clock_skew_after_save_expiry_and_missing_clock(
    backend: str, sqlite_resources
) -> None:
    async def scenario() -> None:
        async with sqlite_resources as resources:
            scope = _ManagedDeliveryScope("tasks-clk", "sessions-clk", "host-clk", "default")

            # 1. Store clock expires lease while host wall time is still ahead of expiry (no reclaim).
            clk_expired = _ManualClock(datetime.now(UTC))
            s1, t1_store, st1 = _make_stores(
                backend, resources, "skew-expired", ownership_clock=clk_expired
            )
            calls1: list[int] = []
            pin_exp = _FirstDeliveryPin(f"exp-{backend}", "plain", "must-not-send")
            await t1_store.create_task(
                TaskCreate(
                    task_id="t-exp",
                    type="delivery",
                    input=_managed_delivery_task_input(
                        event_key="ev-exp", pin=pin_exp, scope=scope
                    ),
                    restartable=True,
                )
            )
            claimed_exp = await t1_store.claim_task(
                "w-exp", query=TaskQuery(type="delivery"), lease_seconds=30
            )
            assert claimed_exp is not None
            started_exp = await t1_store.mark_claimed_task_execution_started(
                claimed_exp.id, "w-exp", claim_generation=claimed_exp.claim_generation
            )
            # Advance ONLY the store ownership clock past expiry; wall time is still before expiry.
            assert started_exp.lease_expires_at is not None
            clk_expired.current = started_exp.lease_expires_at + timedelta(seconds=1)
            assert datetime.now(UTC) < started_exp.lease_expires_at
            with pytest.raises(TaskClaimLost):
                await t1_store.heartbeat(
                    started_exp.id, "w-exp", claim_generation=started_exp.claim_generation
                )
            async with _make_app(s1, t1_store, st1, calls1) as app1:
                with pytest.raises(_ManagedDeliveryOwnershipError):
                    await _run_managed_text_delivery(
                        app1, t1_store, started_exp, "w-exp", scope=scope
                    )
            assert len(calls1) == 0 and await s1.load(pin_exp.session_id) is None

            # 2. Opposite skew: host wall time is far past lease_expires_at, but store clock is live.
            clk_live = _ManualClock(datetime.now(UTC) - timedelta(hours=1))
            s2, t2_store, st2 = _make_stores(
                backend, resources, "skew-live", ownership_clock=clk_live
            )
            calls2: list[int] = []
            pin_live = _FirstDeliveryPin(f"live-{backend}", "plain", "must-send")
            await t2_store.create_task(
                TaskCreate(
                    task_id="t-live",
                    type="delivery",
                    input=_managed_delivery_task_input(
                        event_key="ev-live", pin=pin_live, scope=scope
                    ),
                    restartable=True,
                )
            )
            claimed_live = await t2_store.claim_task(
                "w-live", query=TaskQuery(type="delivery"), lease_seconds=30
            )
            assert claimed_live is not None and claimed_live.lease_expires_at is not None
            assert claimed_live.lease_expires_at < datetime.now(UTC)
            async with _make_app(s2, t2_store, st2, calls2) as app2:
                out_live = await _run_managed_text_delivery(
                    app2, t2_store, claimed_live, "w-live", scope=scope
                )
            assert out_live.status is _ManagedDeliveryStatus.COMPLETED and out_live.elected
            assert len(calls2) == 1
            live_sess = await s2.load(pin_live.session_id)
            assert live_sess is not None and live_sess.status is SessionStatus.COMPLETED

            # 3. Expiry DURING preparation (after save_step persists, before session write),
            #    while host wall time is still before expiry and task is not reclaimed.
            clk_mid = _ManualClock(datetime.now(UTC))
            s3, t3_store, st3 = _make_stores(
                backend, resources, "skew-after-save", ownership_clock=clk_mid
            )
            calls3: list[int] = []
            pin_mid = _FirstDeliveryPin(f"mid-{backend}", "plain", "mid-prep-expired")
            t_mid = await t3_store.create_task(
                TaskCreate(
                    task_id="t-mid",
                    type="delivery",
                    input=_managed_delivery_task_input(
                        event_key="ev-mid", pin=pin_mid, scope=scope
                    ),
                    restartable=True,
                )
            )
            claimed_mid = await t3_store.claim_task(
                "w-mid", query=TaskQuery(type="delivery"), lease_seconds=30
            )
            assert claimed_mid is not None and claimed_mid.lease_expires_at is not None
            started_mid = await t3_store.mark_claimed_task_execution_started(
                claimed_mid.id, "w-mid", claim_generation=claimed_mid.claim_generation
            )
            step_mid = _delivery_step_name(
                scope=scope, binding=None, task=t_mid, event_key="ev-mid"
            )
            orig_save = st3.save_step

            async def expire_after_save(task_id: str, step: str, result):
                saved = await orig_save(task_id, step, result)
                if step == step_mid:
                    assert started_mid.lease_expires_at is not None
                    clk_mid.current = started_mid.lease_expires_at
                return saved

            async with _make_app(s3, t3_store, st3, calls3) as app3:
                with (
                    patch.object(st3, "save_step", expire_after_save),
                    pytest.raises(_ManagedDeliveryOwnershipError),
                ):
                    await _run_managed_text_delivery(
                        app3, t3_store, started_mid, "w-mid", scope=scope
                    )
            assert len(calls3) == 0
            assert await s3.load(pin_mid.session_id) is None
            assert await task_steps(st3, started_mid).load(step_mid) is not None

            # Also verify settled-turn after-save expiry leaves session epoch/transcript untouched.
            assert live_sess.run_epoch == 2
            tx_before = await s2.load_transcript(pin_live.session_id)
            ev_before = await s2.load_events(pin_live.session_id)
            pin_settled_mid = _SettledDeliveryPin(
                session_id=pin_live.session_id,
                session_instance_id=live_sess.instance_id,
                expected_run_epoch=2,
                agent_name="plain",
                text="settled-mid-expired",
            )
            t_smid = await t2_store.create_task(
                TaskCreate(
                    task_id="t-smid",
                    type="delivery",
                    input=_managed_delivery_task_input(
                        event_key="ev-smid", pin=pin_settled_mid, scope=scope
                    ),
                    restartable=True,
                )
            )
            claimed_smid = await t2_store.claim_task(
                "w-smid", query=TaskQuery(type="delivery"), lease_seconds=30
            )
            assert claimed_smid is not None and claimed_smid.lease_expires_at is not None
            step_smid = _delivery_step_name(
                scope=scope, binding=None, task=t_smid, event_key="ev-smid"
            )
            orig_save2 = st2.save_step

            async def expire_settled_after_save(task_id: str, step: str, result):
                saved = await orig_save2(task_id, step, result)
                if step == step_smid:
                    assert claimed_smid.lease_expires_at is not None
                    clk_live.current = claimed_smid.lease_expires_at + timedelta(seconds=1)
                return saved

            async with _make_app(s2, t2_store, st2, calls2) as app2b:
                with (
                    patch.object(st2, "save_step", expire_settled_after_save),
                    pytest.raises(_ManagedDeliveryOwnershipError),
                ):
                    await _run_managed_text_delivery(
                        app2b, t2_store, claimed_smid, "w-smid", scope=scope
                    )
            assert len(calls2) == 1
            after_sess = await s2.load(pin_live.session_id)
            assert after_sess is not None and after_sess.run_epoch == 2
            assert await s2.load_transcript(pin_live.session_id) == tx_before
            assert await s2.load_events(pin_live.session_id) == ev_before
            assert await task_steps(st2, claimed_smid).load(step_smid) is not None

            # 4. Store without supports_lease_clock is refused explicitly before any send/write.
            if backend == "memory":
                no_clk_sessions = InMemorySessionStore()
                no_clk_tasks = _NoLeaseClockTaskStore()
                no_clk_steps = InMemoryTaskStepStore()
                calls_nc: list[int] = []
                pin_nc = _FirstDeliveryPin("no-clk-root", "plain", "no-clk")
                await no_clk_tasks.create_task(
                    TaskCreate(
                        task_id="t-noclk",
                        type="delivery",
                        input=_managed_delivery_task_input(
                            event_key="ev-nc", pin=pin_nc, scope=scope
                        ),
                    )
                )
                c_nc = await no_clk_tasks.claim_task("w-nc", query=TaskQuery(type="delivery"))
                assert c_nc is not None
                async with _make_app(
                    no_clk_sessions, no_clk_tasks, no_clk_steps, calls_nc
                ) as app_nc:
                    with pytest.raises(
                        _ManagedDeliveryOwnershipError, match="supports_lease_clock"
                    ):
                        await _run_managed_text_delivery(
                            app_nc, no_clk_tasks, c_nc, "w-nc", scope=scope
                        )
                assert len(calls_nc) == 0 and await no_clk_sessions.load("no-clk-root") is None

    asyncio.run(scenario())


def test_isolation_validation_type_aware_evidence_and_access_scope() -> None:
    rules = (SessionAccessRule(allow_all=True),)
    full_scope = SessionAccessScope(
        read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules
    )

    class _Policy(ResourceAccessPolicy):
        authority = "auth-owner"

        async def resolve(self, subject: str) -> SessionAccessScope:
            return full_scope if subject in {"t-a", "t-b"} else SessionAccessScope()

    async def scenario() -> None:
        sessions, tasks, steps = (
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
        )
        calls: list[int] = []
        scope_a = _ManagedDeliveryScope("t-ns", "s-ns", "caller-a", "scope-a")
        scope_b = _ManagedDeliveryScope("t-ns", "s-ns-2", "caller-a", "scope-a")
        pin = _FirstDeliveryPin("iso-1", "plain", "hello")
        valid_input = _managed_delivery_task_input(event_key="ev", pin=pin, scope=scope_a)

        t1 = await tasks.create_task(
            TaskCreate(task_id="iso-task", type="delivery", input=valid_input)
        )
        t_recreated = t1.model_copy(
            update={"invocation": t1.invocation.model_copy(update={"root_invocation_id": "root-2"})}
        )
        k1 = _delivery_step_name(scope=scope_a, binding=None, task=t1, event_key="ev")
        k_ns = _delivery_step_name(scope=scope_b, binding=None, task=t1, event_key="ev")
        k_root = _delivery_step_name(scope=scope_a, binding=None, task=t_recreated, event_key="ev")
        assert len({k1, k_ns, k_root}) == 3

        claimed = await tasks.claim_task("w1", query=TaskQuery(type="delivery"))
        assert claimed is not None

        async with _make_app(sessions, tasks, None, calls) as no_steps_app:
            with pytest.raises(_ManagedDeliveryOwnershipError, match="task_step_store"):
                await _run_managed_text_delivery(no_steps_app, tasks, claimed, "w1", scope=scope_a)

        policy = _Policy()
        async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
            # Empty intent_sha256 rejected explicitly (never silently recomputed).
            empty_intent = {**valid_input, "intent_sha256": ""}
            with pytest.raises(_ManagedDeliveryInputError, match="intent_sha256"):
                await _run_managed_text_delivery(
                    app, tasks, claimed, "w1", scope=scope_a, delivery_input=empty_intent
                )
            with pytest.raises(_ManagedDeliveryInputError, match="routing"):
                await _run_managed_text_delivery(app, tasks, claimed, "w1", scope=scope_b)
            attached = claimed.model_copy(update={"session_id": "attached-s"})
            with pytest.raises(_ManagedDeliveryInputError, match="unattached root"):
                await _run_managed_text_delivery(app, tasks, attached, "w1", scope=scope_a)
            stale_gen = claimed.model_copy(update={"claim_generation": 99})
            with pytest.raises(_ManagedDeliveryOwnershipError):
                await _run_managed_text_delivery(app, tasks, stale_gen, "w1", scope=scope_a)
            expired = claimed.model_copy(
                update={"lease_expires_at": datetime.now(UTC) - timedelta(seconds=5)}
            )
            with (
                patch.object(tasks, "load_task", return_value=expired),
                pytest.raises(_ManagedDeliveryOwnershipError),
            ):
                await _run_managed_text_delivery(app, tasks, claimed, "w1", scope=scope_a)

            # Type-aware stored preparation comparison rejects int/bool or int/float drift.
            orig_save = steps.save_step

            async def bool_corrupt_save(task_id: str, step: str, result):
                rec = await orig_save(task_id, step, result)
                if step == k1 and isinstance(rec.result, dict):
                    corrupted = dict(rec.result)
                    corrupted["expectation"] = {**corrupted["expectation"], "schema_version": True}
                    return rec.model_copy(update={"result": corrupted})
                return rec

            with (
                patch.object(steps, "save_step", bool_corrupt_save),
                pytest.raises(_ManagedDeliveryStateError, match="different evidence"),
            ):
                await _run_managed_text_delivery(app, tasks, claimed, "w1", scope=scope_a)
            assert await sessions.load("iso-1") is None and len(calls) == 0

            # Changed intent under same stored claim raises conflict with zero calls.
            t_conf = await tasks.create_task(
                TaskCreate(task_id="conf-task", type="delivery", input=valid_input)
            )
            c_conf = await tasks.claim_task("wc", query=TaskQuery(type="delivery"))
            assert c_conf is not None and c_conf.id == "conf-task"
            k_conf = _delivery_step_name(scope=scope_a, binding=None, task=t_conf, event_key="ev")
            await task_steps(steps, c_conf).begin(
                k_conf,
                {
                    "schema": 1,
                    "kind": "first",
                    "intent": "0" * 64,
                    "nonce": "n-old",
                    "worker": "w0",
                    "generation": 1,
                },
            )
            with pytest.raises(_FirstDeliveryConflict, match="intent"):
                await _run_managed_text_delivery(app, tasks, c_conf, "wc", scope=scope_a)
            assert len(calls) == 0

            # Preserved ResourceExecutionBinding scope enforcement.
            scoped_a = await admit_access(app, "t-a")
            scoped_b = await admit_access(app, "t-b")
            for sc, seed_id in ((scoped_a, "seed-a"), (scoped_b, "seed-b")):
                async for _ in sc.run(
                    RunRequest(
                        agent_name="plain",
                        session_id=seed_id,
                        messages=[Message.text("user", "s")],
                    )
                ):
                    pass
            ba = (await sessions.load("seed-a")).invocation.resource_access  # type: ignore[union-attr]
            bb = (await sessions.load("seed-b")).invocation.resource_access  # type: ignore[union-attr]
            assert ba is not None and bb is not None

            scoped_pin = _FirstDeliveryPin("scoped-delivery", "plain", "ok")
            await tasks.create_task(
                TaskCreate(
                    task_id="t-scoped",
                    type="delivery",
                    input=_managed_delivery_task_input(
                        event_key="ev-s", pin=scoped_pin, scope=scope_a
                    ),
                )
            )
            c_scoped = await tasks.claim_task("ws", query=TaskQuery(type="delivery"))
            assert c_scoped is not None
            bound_task = c_scoped.model_copy(
                update={
                    "invocation": c_scoped.invocation.model_copy(update={"resource_access": ba})
                }
            )
            with patch.object(tasks, "load_task", return_value=bound_task):
                with pytest.raises(ResourceAccessDenied):
                    await _run_managed_text_delivery(app, tasks, bound_task, "ws", scope=scope_a)
                async with execution_access(
                    bb, policy, {}, store=sessions, session_id="scoped-delivery"
                ):
                    with pytest.raises(ResourceAccessDenied):
                        await _run_managed_text_delivery(
                            app, tasks, bound_task, "ws", scope=scope_a
                        )
                async with execution_access(
                    ba, policy, {}, store=sessions, session_id="scoped-delivery"
                ):
                    out = await _run_managed_text_delivery(
                        app, tasks, bound_task, "ws", scope=scope_a
                    )
            assert out.status is _ManagedDeliveryStatus.COMPLETED and out.completion is not None
            assert len(calls) == 3

    asyncio.run(scenario())


_ALLOW = (SessionAccessRule(allow_all=True),)
_ACCESS = SessionAccessScope(
    read=_ALLOW,
    create=_ALLOW,
    execute=_ALLOW,
    inspect_state=_ALLOW,
    modify=_ALLOW,
    update_labels=_ALLOW,
)
_TASK_LABELS = {"organization": "example"}
_SESSION_LABELS = {**_TASK_LABELS, "topic": "planning"}
_TOPIC = (SessionAccessRule(selectors=(SessionAccessSelector(key="topic", values=("planning",)),)),)
_SCOPE = _ManagedDeliveryScope("tasks", "sessions", "worker", "member")


class _DeliveryPolicy(ResourceAccessPolicy):
    authority = "local"
    sessions = _ACCESS
    tasks = _ACCESS

    async def resolve(self, subject):
        return ResourceAccessGrant(sessions=self.sessions, tasks=self.tasks)


async def _create_scoped_delivery(access, pin):
    return await access.tasks.create(
        TaskCreate(
            type="delivery",
            input=_managed_delivery_task_input(event_key="message", pin=pin, scope=_SCOPE),
        ),
        labels=_TASK_LABELS,
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_managed_resume_uses_session_labels_inside_worker(backend, sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources)
            calls = []
            policy = _DeliveryPolicy()
            policy.sessions = replace(_ACCESS, inspect_state=_TOPIC, execute=_TOPIC)
            async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
                access = await admit_access(app, "member")
                async for _ in access.run(
                    RunRequest(
                        session_id="target",
                        agent_name="plain",
                        labels=_SESSION_LABELS,
                        messages=[Message.text("user", "begin")],
                    )
                ):
                    pass
                seed = await sessions.load("target")
                pin = _SettledDeliveryPin(
                    seed.id, seed.instance_id, seed.run_epoch, "plain", "next"
                )
                task = await _create_scoped_delivery(access, pin)
                assert task.invocation.access_labels == _TASK_LABELS
                assert task.invocation.resource_access == seed.invocation.resource_access
                policy.sessions = replace(policy.sessions, create=())
                result = await _run_sender_in_worker(app, tasks, _SCOPE, "worker")
                assert result.elected and result.status is _ManagedDeliveryStatus.COMPLETED
                assert result.admitted_run_epoch == seed.run_epoch + 1
                assert calls == [1, 2]
                assert (await sessions.load("target")).labels == _SESSION_LABELS
                assert await tasks.load_session_retention_epoch("target") == (
                    seed.instance_id,
                    seed.run_epoch + 1,
                )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_managed_preflight_and_read_only_replay(backend, sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources)
            policy, calls = _DeliveryPolicy(), []
            async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
                access = await admit_access(app, "member")
                pin = _FirstDeliveryPin("target", "plain", "begin")
                await _create_scoped_delivery(access, pin)
                task = await tasks.claim_task("worker")
                binding = task.invocation.resource_access

                async def deliver():
                    return await _run_managed_text_delivery(
                        app, tasks, task, "worker", scope=_SCOPE
                    )

                async with execution_access(binding, policy, _TASK_LABELS, kind="tasks"):
                    for action in ("read", "create", "execute", "inspect_state"):
                        policy.sessions = replace(_ACCESS, **{action: ()})
                        with pytest.raises(ResourceAccessDenied):
                            await deliver()
                        assert await steps.list_steps(task.id) == []
                        assert await sessions.load("target") is None and not calls

                    policy.sessions = _ACCESS
                    first = await deliver()
                    assert first.elected and first.status is _ManagedDeliveryStatus.COMPLETED
                    assert (await sessions.load("target")).labels == _TASK_LABELS
                    await access.sessions.update_labels("target", _SESSION_LABELS)
                    policy.sessions = SessionAccessScope(read=_TOPIC, inspect_state=_TOPIC)
                    with patch.object(steps, "save_step", side_effect=AssertionError("write")):
                        replay = await deliver()
                        assert not replay.elected and replay.completion == first.completion
                        policy.sessions = replace(policy.sessions, inspect_state=())
                        with pytest.raises(ResourceAccessDenied):
                            await deliver()
                    assert calls == [1]

                policy.sessions = _ACCESS
                session = await sessions.load("target")
                settled = _SettledDeliveryPin(
                    "target", session.instance_id, session.run_epoch, "plain", "next"
                )
                await _create_scoped_delivery(access, settled)
                task = await tasks.claim_task("worker")
                async with execution_access(binding, policy, _TASK_LABELS, kind="tasks"):
                    policy.sessions = replace(_ACCESS, execute=())
                    with pytest.raises(ResourceAccessDenied):
                        await deliver()
                    assert await steps.list_steps(task.id) == []
                    assert calls == [1]
                    policy.sessions = replace(_ACCESS, create=())
                    resumed = await deliver()
                    assert resumed.elected and resumed.status is _ManagedDeliveryStatus.COMPLETED
                    policy.sessions = SessionAccessScope(read=_TOPIC, inspect_state=_TOPIC)
                    with patch.object(steps, "save_step", side_effect=AssertionError("write")):
                        # The native settled probe also requires participant execution
                        # authority on the stored session, even for an observer.
                        with pytest.raises(ResourceAccessDenied):
                            await deliver()
                        policy.sessions = replace(policy.sessions, execute=_TOPIC)
                        replay = await deliver()
                        assert not replay.elected and replay.completion == resumed.completion
                    assert calls == [1, 2]

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["task_labels", "task_grant", "inspection"])
def test_managed_delivery_rechecks_after_preparation_save(change):
    async def scenario():
        sessions, tasks, steps = (
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
        )
        policy, calls = _DeliveryPolicy(), []
        async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
            access = await admit_access(app, "member")
            pin = _FirstDeliveryPin("target", "plain", "begin")
            await _create_scoped_delivery(access, pin)
            task = await tasks.claim_task("worker")
            binding = task.invocation.resource_access
            slot = _delivery_step_name(
                scope=_SCOPE, binding=binding, task=task, event_key="message"
            )
            save = steps.save_step
            live = task

            async def change_after_save(task_id, step, result):
                nonlocal live
                saved = await save(task_id, step, result)
                if step == slot:
                    if change == "task_labels":
                        invocation = task.invocation.model_copy(
                            update={"access_labels": _SESSION_LABELS}
                        )
                        live = task.model_copy(update={"invocation": invocation})
                    elif change == "task_grant":
                        policy.tasks = replace(_ACCESS, execute=())
                    else:
                        policy.sessions = replace(_ACCESS, inspect_state=())
                return saved

            async def read_task(task_id):
                assert task_id == task.id
                return live

            error = (
                _ManagedDeliveryOwnershipError if change == "task_labels" else ResourceAccessDenied
            )
            async with execution_access(binding, policy, _TASK_LABELS, kind="tasks"):
                with (
                    patch.object(tasks, "load_task", read_task),
                    patch.object(steps, "save_step", change_after_save),
                    pytest.raises(error),
                ):
                    await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)
                assert await task_steps(steps, task).load(slot) is not None
                policy.tasks = policy.sessions = _ACCESS
                replay = await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)
                assert not replay.elected and replay.status is _ManagedDeliveryStatus.UNKNOWN
                assert await sessions.load("target") is None and not calls

    asyncio.run(scenario())


def test_managed_delivery_retains_original_grant_and_worker_labels():
    async def scenario():
        sessions, tasks, steps = (
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
        )
        policy, calls = _DeliveryPolicy(), []
        async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
            policy.sessions = replace(_ACCESS, inspect_state=())
            access = await admit_access(app, "member")
            await _create_scoped_delivery(access, _FirstDeliveryPin("target", "plain", "begin"))
            task = await tasks.claim_task("worker")
            binding = task.invocation.resource_access
            # A wider current grant cannot add inspection to the original admission.
            policy.sessions = _ACCESS
            async with execution_access(binding, policy, _TASK_LABELS, kind="tasks"):
                with pytest.raises(ResourceAccessDenied):
                    await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)
            assert not await steps.list_steps(task.id)
            access = await admit_access(app, "member")
            await _create_scoped_delivery(access, _FirstDeliveryPin("other", "plain", "begin"))
            task = await tasks.claim_task("worker")
            binding = task.invocation.resource_access
            async with execution_access(binding, policy, _SESSION_LABELS, kind="tasks"):
                with pytest.raises(ResourceAccessDenied):
                    await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)
            assert not await steps.list_steps(task.id)
            assert calls == []

    asyncio.run(scenario())


def test_managed_delivery_election_race_and_orphaned_preparation():
    async def scenario():
        sessions, tasks, steps = (
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
        )
        calls = []
        pin = _FirstDeliveryPin("target", "plain", "begin")
        await tasks.create_task(
            TaskCreate(
                type="delivery",
                labels=_TASK_LABELS,
                input=_managed_delivery_task_input(event_key="message", pin=pin, scope=_SCOPE),
            )
        )
        task = await tasks.claim_task("worker")
        slot = _delivery_step_name(scope=_SCOPE, binding=None, task=task, event_key="message")
        save = steps.save_step

        async def concurrent_claim(task_id, step, result):
            assert step != slot
            await save(
                task_id, step, {"token": "other", "data": {**result["data"], "nonce": "other"}}
            )
            return await save(task_id, step, result)

        async with _make_app(sessions, tasks, steps, calls) as app:
            with patch.object(steps, "save_step", concurrent_claim):
                outcome = await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)
            assert not outcome.elected and outcome.status is _ManagedDeliveryStatus.UNKNOWN
            assert outcome.step_claim.token == "other"
            # Simulate partial loss of step history. Never manufacture a replacement claim.
            await task_steps(steps, task).save(slot, {"unverifiable": True})
            await task_steps(steps, task).release(slot)
            with pytest.raises(_ManagedDeliveryStateError, match="lost its delivery claim"):
                await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)
            assert await task_steps(steps, task).claim(slot) is None
            assert await sessions.load("target") is None and not calls

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_managed_lookup_observes_only_matching_settled_claims(backend, sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources)
            calls, policy = [], _DeliveryPolicy()
            async with _make_app(sessions, tasks, steps, calls, policy=policy) as app:
                access = await admit_access(app, "member")
                pin = _SettledDeliveryPin("target", str(uuid4()), 2, "plain", "next")
                await _create_scoped_delivery(access, pin)
                task = await tasks.claim_task("worker")
                binding = task.invocation.resource_access
                slot = task_steps(steps, task)
                name = _delivery_step_name(
                    scope=_SCOPE, binding=binding, task=task, event_key="message"
                )

                def owner(scope=_SCOPE):
                    return _TaskStepDeliveryOwner(
                        app=app,
                        task_store=tasks,
                        step_store=steps,
                        task=task,
                        worker_id="worker",
                        kind=_ManagedDeliveryKind.SETTLED,
                        scope=scope,
                        event_key="message",
                        pin=pin,
                        context=None,
                    )

                async def observe(target, requested=pin):
                    with (
                        patch.object(target, "_begin", side_effect=AssertionError("election")),
                        patch.object(steps, "save_step", side_effect=AssertionError("write")),
                        patch.object(steps, "delete_steps", side_effect=AssertionError("delete")),
                    ):
                        return await target.lookup_delivery(requested)

                with pytest.raises(ResourceAccessDenied):
                    await observe(owner())
                async with execution_access(binding, policy, _TASK_LABELS, kind="tasks"):
                    assert await observe(owner()) is None
                    assert await steps.list_steps(task.id) == []
                    data = dict(
                        schema=1,
                        kind="settled",
                        intent=pin.intent_sha256,
                        nonce="original",
                        worker="prior",
                        generation=1,
                    )
                    claim = await slot.begin(name, data)
                    observer = owner()
                    incomplete = await observe(observer)
                    assert incomplete == _SettledDeliveryElection(False, claim.token)
                    assert not observer.elected and observer.saved_preparation is None
                    assert observer.step_claim is not None and not observer.step_claim.acquired
                    prep = _SettledDeliveryPreparation(
                        session_id=pin.session_id,
                        session_instance_id=pin.session_instance_id,
                        expected_run_epoch=pin.expected_run_epoch,
                        intent_sha256=pin.intent_sha256,
                        reservation_id=claim.token,
                        attempt_nonce=data["nonce"],
                        interaction_id="turn",
                        command_sha256="1" * 64,
                        profile_sha256="2" * 64,
                    )
                    ordinary = _serialize_preparation(prep)
                    assert "adoption_request_fingerprint" not in ordinary
                    await slot.save(name, ordinary)
                    before = await steps.list_steps(task.id)
                    found = await observe(observer)
                    assert found == _SettledDeliveryElection(False, claim.token, preparation=prep)
                    assert not observer.elected and observer.saved_preparation is None
                    assert await observe(owner(replace(_SCOPE, caller_scope="other"))) is None
                    with pytest.raises(_ManagedDeliveryInputError):
                        await observe(observer, replace(pin, text="changed", intent_sha256=""))
                    assert await steps.list_steps(task.id) == before

                    other = replace(_SCOPE, access_scope="other")
                    other_name = _delivery_step_name(
                        scope=other, binding=binding, task=task, event_key="message"
                    )
                    await slot.begin(other_name, {**data, "intent": "0" * 64})
                    with pytest.raises(_SettledDeliveryConflict):
                        await observe(owner(other))

                    read = steps.load_step

                    async def revoke_on_read(*args, **kwargs):
                        result = await read(*args, **kwargs)
                        policy.tasks = replace(_ACCESS, execute=())
                        return result

                    with (
                        patch.object(steps, "load_step", revoke_on_read),
                        pytest.raises(ResourceAccessDenied),
                    ):
                        await observe(observer)
                    policy.tasks = _ACCESS
                    stale = task.model_copy(update={"claim_generation": task.claim_generation + 1})
                    with (
                        patch.object(tasks, "load_task", return_value=stale),
                        pytest.raises(_ManagedDeliveryOwnershipError),
                    ):
                        await observe(observer)
                    assert not calls and await sessions.load("target") is None

    asyncio.run(scenario())


async def _claim_settled_delivery(app, sessions, tasks):
    async for _ in app.run(
        RunRequest(
            session_id="target",
            agent_name="plain",
            messages=[Message.text("user", "start")],
        )
    ):
        pass
    seed = await sessions.load("target")
    pin = _SettledDeliveryPin("target", seed.instance_id, seed.run_epoch, "plain", "next")
    payload = _managed_delivery_task_input(event_key="message", pin=pin, scope=_SCOPE)
    await tasks.create_task(TaskCreate(type="delivery", input=payload, restartable=True))
    task = await tasks.claim_task("worker")
    return seed, pin, task


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_managed_settled_adoption_evidence(backend, sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources)
            calls = []
            async with _make_app(sessions, tasks, steps, calls) as app:
                _, pin, task = await _claim_settled_delivery(app, sessions, tasks)
                name = _delivery_step_name(
                    scope=_SCOPE, binding=None, task=task, event_key="message"
                )

                def owner(claimed):
                    return _TaskStepDeliveryOwner(
                        app=app,
                        task_store=tasks,
                        step_store=steps,
                        task=claimed,
                        worker_id=claimed.worker_id,
                        kind=_ManagedDeliveryKind.SETTLED,
                        scope=_SCOPE,
                        event_key="message",
                        pin=pin,
                        context=None,
                    )

                winner = owner(task)
                election = await winner.elect_delivery(pin)
                assert election.elected
                prep = _SettledDeliveryPreparation(
                    session_id=pin.session_id,
                    session_instance_id=pin.session_instance_id,
                    expected_run_epoch=pin.expected_run_epoch,
                    intent_sha256=pin.intent_sha256,
                    reservation_id=election.reservation_id,
                    attempt_nonce=election.attempt_nonce,
                    interaction_id="turn",
                    command_sha256="1" * 64,
                    profile_sha256="2" * 64,
                    adoption_request_fingerprint="a" * 64,
                )
                assert await winner.acknowledge_preparation(election, prep) == prep
                saved = await steps.load_step(task.id, name)
                key = "adoption_request_fingerprint"
                assert saved.result[key] == prep.adoption_request_fingerprint
                for changed in (None, "b" * 64):
                    with pytest.raises(_ManagedDeliveryStateError, match="different evidence"):
                        await winner.acknowledge_preparation(
                            election, replace(prep, adoption_request_fingerprint=changed)
                        )
                await tasks.release_task(task.id, "worker", claim_generation=task.claim_generation)
                later = await tasks.claim_task("observer")
                assert later.claim_generation > task.claim_generation
                observer = owner(later)
                expected = _SettledDeliveryElection(
                    False, election.reservation_id, preparation=prep
                )
                with (
                    patch.object(TaskSteps, "begin", side_effect=AssertionError("election")),
                    patch.object(steps, "save_step", side_effect=AssertionError("write")),
                    patch.object(steps, "delete_steps", side_effect=AssertionError("delete")),
                ):
                    assert await observer.lookup_delivery(pin) == expected
                    assert await observer.elect_delivery(pin) == expected
                    load = steps.load_step
                    bad_values = (None, True, "a", "A" * 64, "g" * 64)
                    invalid_records = [{**saved.result, key: value} for value in bad_values]
                    invalid_records.append({**saved.result, "extra": True})
                    missing = dict(saved.result)
                    del missing["command_sha256"]
                    for invalid in [*invalid_records, missing]:

                        async def corrupt(task_id, step, invalid=invalid):
                            if step == name:
                                return saved.model_copy(update={"result": invalid})
                            return await load(task_id, step)

                        with (
                            patch.object(steps, "load_step", corrupt),
                            pytest.raises(_ManagedDeliveryStateError),
                        ):
                            await observer.elect_delivery(pin)

                    # The preparation alone proves no admission. Never retry the submission.
                    result = await _run_managed_text_delivery(
                        app, tasks, later, "observer", scope=_SCOPE
                    )
                    assert not result.elected and result.status is _ManagedDeliveryStatus.UNKNOWN
                assert await steps.load_step(task.id, name) == saved
                assert calls == [1]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_settled_winner_advances_after_empty_claim_read(backend, sqlite_resources):
    async def scenario():
        async with sqlite_resources as resources:
            sessions, tasks, steps = _make_stores(backend, resources)
            calls = []
            async with _make_app(sessions, tasks, steps, calls) as app:
                seed, pin, task = await _claim_settled_delivery(app, sessions, tasks)
                read = TaskSteps.claim
                delayed = False
                winner = None

                async def deliver():
                    return await _run_managed_text_delivery(
                        app, tasks, task, "worker", scope=_SCOPE
                    )

                async def delay_empty(slot, step):
                    nonlocal delayed, winner
                    claim = await read(slot, step)
                    if not delayed and claim is None:
                        delayed = True
                        winner = await asyncio.create_task(deliver())
                    return claim

                with (
                    patch.object(TaskSteps, "claim", delay_empty),
                    patch.object(steps, "save_step", wraps=steps.save_step) as writes,
                ):
                    observer = await deliver()
                assert writes.await_count == 2  # Only the winning claim and its preparation.
                assert winner.elected and winner.status is _ManagedDeliveryStatus.COMPLETED
                assert not observer.elected and observer.completion == winner.completion
                assert observer.step_claim.token == winner.step_claim.token
                assert calls == [1, 2]

                await tasks.release_task(task.id, "worker", claim_generation=task.claim_generation)
                later = await tasks.claim_task("next-worker")
                assert later.claim_generation > task.claim_generation
                with patch.object(steps, "save_step", side_effect=AssertionError("write")):
                    replay = await _run_managed_text_delivery(
                        app, tasks, later, "next-worker", scope=_SCOPE
                    )
                    assert not replay.elected and replay.completion == winner.completion
                    assert replay.step_claim.data["generation"] == task.claim_generation
                    # Only a strict advance of this same incarnation permits another lookup.
                    for target, expected_reads in (
                        (pin, 2),
                        (replace(pin, session_instance_id=str(uuid4()), intent_sha256=""), 1),
                        (replace(pin, expected_run_epoch=seed.run_epoch + 4, intent_sha256=""), 1),
                    ):
                        other = _managed_delivery_task_input(
                            event_key="other", pin=target, scope=_SCOPE
                        )
                        with (
                            patch.object(steps, "load_step", wraps=steps.load_step) as reads,
                            pytest.raises(SessionRunFenced),
                        ):
                            await _run_managed_text_delivery(
                                app, tasks, later, "next-worker", scope=_SCOPE, delivery_input=other
                            )
                        assert reads.await_count == 2 * expected_reads
                assert calls == [1, 2]

    asyncio.run(scenario())


def test_unbound_first_labels_and_canonical_replay():
    async def scenario():
        sessions, tasks, steps = _make_stores("memory", None)
        calls = []
        pin = _FirstDeliveryPin("target", "plain", "start")
        payload = _managed_delivery_task_input(event_key="message", pin=pin, scope=_SCOPE)
        with session_knowledge_labels(_TASK_LABELS):
            await tasks.create_task(TaskCreate(type="delivery", input=payload))
        task = await tasks.claim_task("worker")
        name = _delivery_step_name(scope=_SCOPE, binding=None, task=task, event_key="message")
        async with _make_app(sessions, tasks, steps, calls) as app:

            async def deliver():
                return await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)

            with session_knowledge_labels({"organization": "unrelated"}):
                winner = await deliver()
            assert winner.elected and winner.completion is not None
            stored = await sessions.load("target")
            assert stored.labels == _TASK_LABELS and stored.invocation.resource_access is None
            load = steps.load_step

            async def add_adoption_evidence(task_id, step):
                record = await load(task_id, step)
                if step == name:
                    record.result["adoption_request_fingerprint"] = "a" * 64
                return record

            with (
                patch.object(steps, "load_step", add_adoption_evidence),
                pytest.raises(_ManagedDeliveryStateError, match="invalid shape"),
            ):
                await deliver()
            for field in ("record_type", "schema_version"):

                async def omit_default(task_id, step, field=field):
                    record = await load(task_id, step)
                    if step == name:
                        del record.result["expectation"][field]
                    return record

                with (
                    patch.object(steps, "load_step", omit_default),
                    pytest.raises(_ManagedDeliveryStateError, match="canonical"),
                ):
                    await deliver()
            assert (await deliver()).completion == winner.completion
            assert calls == [1]

    asyncio.run(scenario())


def test_malformed_claims_and_misaddressed_records_fail_closed():
    async def scenario():
        sessions, tasks, steps = _make_stores("memory", None)
        pin = _FirstDeliveryPin("target", "plain", "start")
        payload = _managed_delivery_task_input(event_key="message", pin=pin, scope=_SCOPE)
        await tasks.create_task(TaskCreate(type="delivery", input=payload))
        task = await tasks.claim_task("worker")
        name = _delivery_step_name(scope=_SCOPE, binding=None, task=task, event_key="message")
        slot = task_steps(steps, task)
        calls = []
        async with _make_app(sessions, tasks, steps, calls) as app:

            async def deliver():
                return await _run_managed_text_delivery(app, tasks, task, "worker", scope=_SCOPE)

            data = dict(
                schema=1,
                kind="first",
                intent=pin.intent_sha256,
                nonce="prior",
                worker="worker",
                generation=task.claim_generation,
            )
            for bad in (
                {k: v for k, v in data.items() if k != "worker"},
                dict(data, extra=True),
                dict(data, generation=True),
                dict(data, generation=0),
                dict(data, generation=task.claim_generation + 1),
                dict(data, worker=" "),
                dict(data, nonce=" "),
                dict(data, schema=True),
            ):
                await slot.begin(name, bad)
                with pytest.raises(_ManagedDeliveryStateError, match="malformed"):
                    await deliver()
                assert await slot.release(name)

            save, read = steps.save_step, steps.load_step
            for wrong in ({"step": "other"}, {"task_id": "other"}):

                async def misdirect(task_id, step, result, wrong=wrong):
                    return (await save(task_id, step, result)).model_copy(update=wrong)

                with (
                    patch.object(steps, "save_step", misdirect),
                    pytest.raises(ValueError, match="different task or step"),
                ):
                    await slot.begin(name, data)

                async def wrong_claim(task_id, step, wrong=wrong):
                    return (await read(task_id, step)).model_copy(update=wrong)

                with (
                    patch.object(steps, "load_step", wrong_claim),
                    pytest.raises(ValueError, match="different task or step"),
                ):
                    await slot.claim(name)
                assert await slot.release(name)

                async def wrong_preparation(task_id, step, result, wrong=wrong):
                    if step == name:
                        return await save(
                            wrong.get("task_id", task_id), wrong.get("step", step), result
                        )
                    return await save(task_id, step, result)

                with (
                    patch.object(steps, "save_step", wrong_preparation),
                    pytest.raises(_ManagedDeliveryStateError, match="different evidence"),
                ):
                    await deliver()
                assert await slot.load(name) is None
                assert (await deliver()).status is _ManagedDeliveryStatus.UNKNOWN
                assert await slot.release(name)
            for changes in ({"worker": "different"}, {"generation": True}):

                async def alter_winner(task_id, step, result, changes=changes):
                    changed = {**result, "data": {**result["data"], **changes}}
                    return await save(task_id, step, changed)

                with (
                    patch.object(steps, "save_step", alter_winner),
                    pytest.raises(_ManagedDeliveryStateError, match="malformed"),
                ):
                    await deliver()
                assert await slot.release(name)

            async def extra_field(task_id, step, result):
                return await save(task_id, step, {**result, "extra": True})

            with (
                patch.object(steps, "save_step", extra_field),
                pytest.raises(ValueError, match="not a claim record"),
            ):
                await slot.begin(name, data)
            assert calls == [] and await sessions.load("target") is None

    asyncio.run(scenario())
