from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta

import pytest

from cayu.runtime._durable_worker_loop import (
    DurableWorkerCadence,
    DurableWorkerDemandPolicy,
    DurableWorkerMetrics,
    DurableWorkerPollerGroup,
    DurableWorkerStep,
    DurableWorkerWaitResult,
    lease_heartbeat_interval,
    record_task_admission_to_claim_latency,
    run_durable_lease_heartbeat,
    run_durable_worker_loop,
)


def test_shared_worker_loop_runs_claim_to_terminal_cycle() -> None:
    pending = ["task-a", "task-b"]
    terminalized: list[str] = []

    async def scenario() -> int:
        async def claim_handle_terminalize(
            _now: float,
            _handled: int,
        ) -> DurableWorkerStep:
            task_id = pending.pop(0)
            terminalized.append(task_id)
            return DurableWorkerStep(handled=1, continue_immediately=True)

        return await run_durable_worker_loop(
            claim_handle_terminalize,
            poll_interval_s=1.0,
            stop=None,
            max_handled=2,
        )

    assert asyncio.run(scenario()) == 2
    assert terminalized == ["task-a", "task-b"]


def test_shared_worker_loop_propagates_handler_failure() -> None:
    handler_failure = RuntimeError("handler failed")

    async def scenario() -> None:
        async def claim_and_handle(_now: float, _handled: int) -> DurableWorkerStep:
            raise handler_failure

        await run_durable_worker_loop(
            claim_and_handle,
            poll_interval_s=1.0,
            stop=None,
        )

    with pytest.raises(RuntimeError, match="handler failed") as raised:
        asyncio.run(scenario())
    assert raised.value is handler_failure


def test_shared_worker_loop_honors_adapter_deadline_and_stop() -> None:
    observed_waits: list[float] = []

    async def scenario() -> int:
        stop = asyncio.Event()

        async def step(now: float, handled: int) -> DurableWorkerStep:
            assert handled == 0
            return DurableWorkerStep(idle=True, next_wake_at=now + 0.25)

        async def wait(seconds: float, wait_stop: asyncio.Event | None) -> bool:
            assert wait_stop is stop
            observed_waits.append(seconds)
            stop.set()
            return True

        return await run_durable_worker_loop(
            step,
            poll_interval_s=10.0,
            stop=stop,
            wait=wait,
            demand_policy=DurableWorkerDemandPolicy(
                dispatch_latency_s=10.0,
                minimum_idle_delay_s=1.0,
                jitter_ratio=0.0,
            ),
        )

    assert asyncio.run(scenario()) == 0
    assert observed_waits == [pytest.approx(0.25, abs=0.01)]


def test_shared_worker_loop_propagates_cancellation_while_idle() -> None:
    wait_started = asyncio.Event()

    async def scenario() -> None:
        async def step(_now: float, _handled: int) -> DurableWorkerStep:
            return DurableWorkerStep(idle=True)

        async def wait(_seconds: float, _stop: asyncio.Event | None) -> bool:
            wait_started.set()
            await asyncio.Event().wait()
            return False

        worker = asyncio.create_task(
            run_durable_worker_loop(
                step,
                poll_interval_s=1.0,
                stop=None,
                wait=wait,
            )
        )
        await wait_started.wait()
        worker.cancel()
        await worker

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scenario())


def test_shared_worker_loop_owns_max_handled_boundary() -> None:
    observed_counts: list[int] = []

    async def scenario() -> int:
        async def step(_now: float, handled: int) -> DurableWorkerStep:
            observed_counts.append(handled)
            return DurableWorkerStep(handled=1, continue_immediately=True)

        return await run_durable_worker_loop(
            step,
            poll_interval_s=1.0,
            stop=None,
            max_handled=2,
        )

    assert asyncio.run(scenario()) == 2
    assert observed_counts == [0, 1]


def test_shared_worker_step_rejects_conflicting_wait_disposition() -> None:
    with pytest.raises(ValueError, match="idle worker step"):
        DurableWorkerStep(idle=True, continue_immediately=True)


def test_shared_worker_cadence_owns_timed_and_every_cycle_reclaim_policy() -> None:
    timed_runs: list[float] = []
    every_cycle_runs: list[float] = []
    current_time = 0.0

    async def scenario() -> None:
        nonlocal current_time
        timed = DurableWorkerCadence(every_s=5.0)
        every_cycle = DurableWorkerCadence(every_s=None)

        async def timed_reclaim() -> None:
            timed_runs.append(current_time)

        async def every_cycle_reclaim() -> None:
            every_cycle_runs.append(current_time)

        ran, _ = await timed.run_if_due(
            timed_reclaim,
            now=current_time,
            clock=lambda: current_time,
        )
        assert ran is True
        assert timed.next_run_at == 5.0

        current_time = 4.0
        ran, _ = await timed.run_if_due(
            timed_reclaim,
            now=current_time,
            clock=lambda: current_time,
        )
        assert ran is False

        current_time = 5.0
        ran, _ = await timed.run_if_due(
            timed_reclaim,
            now=current_time,
            clock=lambda: current_time,
        )
        assert ran is True

        await every_cycle.run_if_due(
            every_cycle_reclaim,
            now=current_time,
            clock=lambda: current_time,
        )
        await every_cycle.run_if_due(
            every_cycle_reclaim,
            now=current_time,
            clock=lambda: current_time,
        )

    asyncio.run(scenario())
    assert timed_runs == [0.0, 5.0]
    assert every_cycle_runs == [5.0, 5.0]


def test_worker_polling_backoff_jitters_within_bounds_and_resets_on_claim() -> None:
    now = 0.0
    samples = iter((1.0, 0.0, 0.5))
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=4.0,
        minimum_idle_delay_s=1.0,
        maximum_idle_delay_s=4.0,
        backoff_multiplier=2.0,
        jitter_ratio=0.25,
    )
    poller = DurableWorkerPollerGroup().subscribe(
        policy,
        clock=lambda: now,
        random_source=lambda: next(samples),
    )

    async def scenario() -> None:
        nonlocal now

        async def empty() -> None:
            return None

        async def task() -> str:
            return "task-a"

        poller.begin_step()
        assert (await poller.claim(empty)).attempted is True
        assert poller.next_wake_at() == pytest.approx(1.25)

        now = 1.25
        poller.begin_step()
        assert (await poller.claim(empty)).attempted is True
        assert poller.next_wake_at() == pytest.approx(2.75)

        now = 2.75
        poller.begin_step()
        assert (await poller.claim(task)).value == "task-a"
        assert poller.next_wake_at() == pytest.approx(2.75)

        poller.begin_step()
        assert (await poller.claim(empty)).attempted is True
        assert poller.next_wake_at() == pytest.approx(3.75)

    asyncio.run(scenario())


def test_worker_metrics_snapshot_is_content_free_and_bounded() -> None:
    now = 0.0
    group = DurableWorkerPollerGroup()
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=1.0,
        minimum_idle_delay_s=0.1,
        maximum_idle_delay_s=1.0,
        jitter_ratio=0.0,
    )
    poller = group.subscribe(policy, clock=lambda: now)

    async def scenario() -> None:
        nonlocal now

        async def empty() -> None:
            return None

        async def task() -> str:
            return "opaque-task-id-is-not-recorded"

        poller.begin_step()
        await poller.claim(empty)
        now = 0.1
        poller.note_hint()
        now = 0.35
        poller.begin_step()
        await poller.claim(task)

    try:
        asyncio.run(scenario())
        snapshot = poller.metrics_snapshot()
    finally:
        poller.close()
    assert snapshot.configured_handler_capacity == 1
    assert snapshot.active_handlers == 0
    assert snapshot.maximum_active_handlers == 0
    assert snapshot.active_pollers == 0
    assert snapshot.maximum_active_pollers == 1
    assert snapshot.claim_attempts == 2
    assert snapshot.empty_claims == 1
    assert snapshot.successful_claims == 1
    assert snapshot.failed_claims == 0
    assert snapshot.cancelled_claims == 0
    assert snapshot.wake_hints_received == 1
    assert snapshot.wake_hints_accepted == 1
    assert snapshot.wake_hints_ignored == 0
    assert snapshot.wake_hints_followed_by_successful_claims == 1
    assert snapshot.hint_to_claim_latency_samples == 1
    assert snapshot.hint_to_claim_latency_total_s == pytest.approx(0.25)
    assert snapshot.hint_to_claim_latency_max_s == pytest.approx(0.25)
    assert snapshot.admission_to_claim_latency_samples == 0


def test_worker_metrics_distinguish_pending_stale_and_productive_hints() -> None:
    now = 0.0
    metrics = DurableWorkerMetrics()
    poller = DurableWorkerPollerGroup().subscribe(
        DurableWorkerDemandPolicy(
            dispatch_latency_s=1.0,
            minimum_idle_delay_s=0.1,
            jitter_ratio=0.0,
        ),
        clock=lambda: now,
    )
    poller.set_metrics(metrics)

    async def scenario() -> None:
        nonlocal now

        async def empty() -> None:
            return None

        async def task() -> str:
            return "task-a"

        poller.note_hint()
        pending = metrics.snapshot()
        assert pending.wake_hints_received == 1
        assert pending.wake_hints_accepted == 0

        now = 0.1
        poller.begin_step()
        await poller.claim(empty)

        now = 0.2
        poller.note_hint()
        now = 0.35
        poller.begin_step()
        await poller.claim(task)

    try:
        asyncio.run(scenario())
        snapshot = metrics.snapshot()
    finally:
        poller.close()
    assert snapshot.wake_hints_received == 2
    assert snapshot.wake_hints_accepted == 2
    assert snapshot.wake_hints_ignored == 1
    assert snapshot.wake_hints_followed_by_successful_claims == 1
    assert snapshot.hint_to_claim_latency_samples == 1
    assert snapshot.hint_to_claim_latency_max_s == pytest.approx(0.15)


def test_worker_metrics_record_persisted_admission_to_claim_latency() -> None:
    metrics = DurableWorkerMetrics()
    admitted_at = datetime(2026, 9, 2, 12, 0, tzinfo=UTC)

    record_task_admission_to_claim_latency(
        metrics,
        admitted_at=admitted_at,
        claimed_at=admitted_at + timedelta(seconds=0.75),
    )
    record_task_admission_to_claim_latency(
        metrics,
        admitted_at=admitted_at,
        claimed_at=admitted_at - timedelta(seconds=1),
    )

    snapshot = metrics.snapshot()
    assert snapshot.admission_to_claim_latency_samples == 2
    assert snapshot.admission_to_claim_latency_total_s == pytest.approx(0.75)
    assert snapshot.admission_to_claim_latency_max_s == pytest.approx(0.75)


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("count_store_failure", [False, True])
def test_preclaim_failure_preserves_hint_without_recording_claim(
    cancel: bool, count_store_failure: bool
) -> None:
    now = 0.0
    poller = DurableWorkerPollerGroup().subscribe(
        DurableWorkerDemandPolicy(dispatch_latency_s=1.0, jitter_ratio=0.0),
        clock=lambda: now,
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    failure = RuntimeError("preparation failed")
    claim_calls = 0

    async def prepare() -> None:
        entered.set()
        await release.wait()
        raise failure

    async def claim() -> str:
        nonlocal claim_calls
        claim_calls += 1
        return "task"

    async def scenario() -> None:
        nonlocal now
        poller.note_hint()
        poller.begin_step()
        attempt = asyncio.create_task(
            poller.claim(
                claim, before_claim=prepare, store_failure_on_exception=count_store_failure
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert poller.metrics_snapshot().active_pollers == 1
            if cancel:
                attempt.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await attempt
                assert attempt.cancelling() == 1
                assert attempt.cancelled()
            else:
                release.set()
                with pytest.raises(RuntimeError) as caught:
                    await attempt
                assert caught.value is failure
            snapshot = poller.metrics_snapshot()
            assert snapshot.active_pollers == 0
            assert snapshot.claim_attempts == claim_calls == 0
            assert snapshot.failed_claims == snapshot.cancelled_claims == 0
            assert snapshot.store_failures == int(count_store_failure and not cancel)
            assert snapshot.wake_hints_received == 1
            assert snapshot.wake_hints_accepted == snapshot.wake_hints_ignored == 0
            assert poller.has_pending_hint
            assert not poller.last_attempted

            now = 1.0
            poller.begin_step()
            result = await poller.claim(claim)
            assert result.attempted and result.value == "task"
            snapshot = poller.metrics_snapshot()
            assert snapshot.claim_attempts == snapshot.successful_claims == claim_calls == 1
            assert snapshot.wake_hints_accepted == 1
            assert snapshot.wake_hints_followed_by_successful_claims == 1
            assert snapshot.wake_hints_ignored == 0
            assert not poller.has_pending_hint
        finally:
            release.set()
            await asyncio.gather(attempt, return_exceptions=True)

    try:
        asyncio.run(scenario())
    finally:
        poller.close()


def test_worker_metrics_keep_failed_and_cancelled_claims_out_of_empty_claims() -> None:
    now = 0.0
    metrics = DurableWorkerMetrics()
    poller = DurableWorkerPollerGroup().subscribe(
        DurableWorkerDemandPolicy(
            dispatch_latency_s=1.0,
            minimum_idle_delay_s=0.1,
            jitter_ratio=0.0,
        ),
        clock=lambda: now,
    )
    poller.set_metrics(metrics)

    async def scenario() -> None:
        nonlocal now

        async def failed_claim() -> None:
            raise RuntimeError("store unavailable")

        async def cancelled_claim() -> None:
            raise asyncio.CancelledError

        poller.note_hint()
        poller.begin_step()
        with pytest.raises(RuntimeError, match="store unavailable"):
            await poller.claim(failed_claim)
        now = 0.1
        poller.note_hint()
        poller.begin_step()
        with pytest.raises(asyncio.CancelledError):
            await poller.claim(cancelled_claim)

    try:
        asyncio.run(scenario())
        snapshot = metrics.snapshot()
    finally:
        poller.close()
    assert snapshot.claim_attempts == 2
    assert snapshot.empty_claims == 0
    assert snapshot.successful_claims == 0
    assert snapshot.failed_claims == 1
    assert snapshot.cancelled_claims == 1
    assert snapshot.store_failures == 1
    assert snapshot.wake_hints_received == 2
    assert snapshot.wake_hints_accepted == 2
    assert snapshot.wake_hints_ignored == 2
    assert snapshot.wake_hints_followed_by_successful_claims == 0


@pytest.mark.parametrize(
    ("with_maintenance_deadline", "expected_fallback_polls"),
    ((False, 1), (True, 0)),
)
def test_worker_metrics_count_only_claim_audit_timeouts_as_fallback_polls(
    *,
    with_maintenance_deadline: bool,
    expected_fallback_polls: int,
) -> None:
    now = 0.0
    metrics = DurableWorkerMetrics()
    stop = asyncio.Event()

    async def scenario() -> None:
        nonlocal now

        async def step(step_now: float, _handled: int) -> DurableWorkerStep:
            return DurableWorkerStep(
                idle=True,
                next_wake_at=step_now + 0.25 if with_maintenance_deadline else None,
            )

        async def wait(
            seconds: float,
            _wait_stop: asyncio.Event | None,
        ) -> DurableWorkerWaitResult:
            nonlocal now
            now += seconds
            stop.set()
            return DurableWorkerWaitResult.TIMEOUT

        await run_durable_worker_loop(
            step,
            poll_interval_s=10.0,
            stop=stop,
            wait=wait,
            demand_policy=DurableWorkerDemandPolicy(
                dispatch_latency_s=10.0,
                minimum_idle_delay_s=1.0,
                jitter_ratio=0.0,
            ),
            clock=lambda: now,
            metrics=metrics,
        )

    asyncio.run(scenario())
    assert metrics.snapshot().fallback_poll_activations == expected_fallback_polls


def test_hundred_worker_empty_cohort_has_one_fair_authoritative_poller() -> None:
    now = 0.0
    attempts: list[int] = []
    group = DurableWorkerPollerGroup()
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=8.0,
        minimum_idle_delay_s=1.0,
        maximum_idle_delay_s=8.0,
        jitter_ratio=0.0,
    )
    pollers = [group.subscribe(policy, clock=lambda: now) for _ in range(100)]

    async def scenario() -> None:
        nonlocal now

        async def empty(index: int) -> None:
            attempts.append(index)
            assert group.active_poller_count == 1
            await asyncio.sleep(0)
            return None

        for _ in range(5):
            for poller in pollers:
                poller.begin_step()
            outcomes = await asyncio.gather(
                *(
                    poller.claim(lambda index=index: empty(index))
                    for index, poller in enumerate(pollers)
                )
            )
            assert sum(outcome.attempted for outcome in outcomes) == 1
            now = min(poller.next_wake_at() for poller in pollers)

    try:
        asyncio.run(scenario())
    finally:
        for poller in pollers:
            poller.close()
    assert attempts == [0, 1, 2, 3, 4]
    assert group.subscriber_count == 0


def test_stalled_claim_gate_expires_for_a_successor_audit() -> None:
    now = 0.0
    group = DurableWorkerPollerGroup()
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=1.0,
        minimum_idle_delay_s=0.1,
        maximum_idle_delay_s=1.0,
        jitter_ratio=0.0,
    )
    first = group.subscribe(policy, clock=lambda: now)
    second = group.subscribe(policy, clock=lambda: now)

    async def scenario() -> None:
        nonlocal now
        claim_started = asyncio.Event()
        release_acknowledgement = asyncio.Event()

        async def stalled_claim() -> str:
            claim_started.set()
            await release_acknowledgement.wait()
            return "stale-task"

        async def successor_claim() -> str:
            return "replacement-task"

        stale = asyncio.create_task(first.claim(stalled_claim, maximum_active_s=1.0))
        await claim_started.wait()
        now = 2.0
        replacement = await second.claim(successor_claim, maximum_active_s=1.0)
        assert replacement.value == "replacement-task"
        release_acknowledgement.set()
        assert (await stale).value == "stale-task"

    try:
        asyncio.run(scenario())
    finally:
        first.close()
        second.close()
    assert group.active_poller_count == 0


def test_cohorts_that_share_metrics_count_every_active_poller() -> None:
    now = 0.0
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=1.0,
        minimum_idle_delay_s=0.05,
        maximum_idle_delay_s=1.0,
        backoff_multiplier=2.0,
        jitter_ratio=0.0,
    )
    metrics = DurableWorkerMetrics()
    groups = [DurableWorkerPollerGroup() for _ in range(2)]
    pollers = [group.subscribe(policy, clock=lambda: now) for group in groups]
    for poller in pollers:
        poller.set_metrics(metrics)
    stalled = groups[1].subscribe(policy, clock=lambda: now)

    def active() -> int:
        return metrics.snapshot().active_pollers

    async def scenario() -> None:
        nonlocal now
        release = asyncio.Event()

        async def hold():
            await release.wait()

        claims = [
            asyncio.create_task(poller.claim(hold, maximum_active_s=5.0)) for poller in pollers
        ]
        await asyncio.sleep(0)
        assert active() == 2
        # The gate of the second one expires, and its successor takes the turn.
        now = 6.0
        successor = asyncio.create_task(stalled.claim(hold, maximum_active_s=5.0))
        await asyncio.sleep(0)
        assert active() == 2
        pollers[0].close()
        assert active() == 1
        release.set()
        await asyncio.gather(*claims, successor, return_exceptions=True)
        assert active() == 0

    asyncio.run(scenario())
    assert metrics.snapshot().maximum_active_pollers == 2


def test_matching_hint_interrupts_max_backoff_and_forces_a_prompt_audit() -> None:
    now = 0.0
    attempt_times: list[float] = []
    observed_waits: list[float] = []
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=4.0,
        minimum_idle_delay_s=1.0,
        maximum_idle_delay_s=4.0,
        jitter_ratio=0.0,
    )
    poller = DurableWorkerPollerGroup().subscribe(policy, clock=lambda: now)

    async def scenario() -> int:
        nonlocal now

        async def empty() -> None:
            attempt_times.append(now)
            return None

        async def step(_step_now: float, _handled: int) -> DurableWorkerStep:
            await poller.claim(empty)
            if len(attempt_times) == 4:
                return DurableWorkerStep(stop=True)
            return DurableWorkerStep(idle=True)

        async def wait(
            seconds: float,
            _stop: asyncio.Event | None,
        ) -> DurableWorkerWaitResult:
            nonlocal now
            observed_waits.append(seconds)
            if len(observed_waits) == 3:
                return DurableWorkerWaitResult.HINT
            now += seconds
            return DurableWorkerWaitResult.TIMEOUT

        return await run_durable_worker_loop(
            step,
            poll_interval_s=4.0,
            stop=None,
            wait=wait,
            demand_policy=policy,
            poller=poller,
            clock=lambda: now,
        )

    assert asyncio.run(scenario()) == 0
    assert observed_waits == [1.0, 2.0, 4.0]
    assert attempt_times == [0.0, 1.0, 3.0, 3.0]
    poller.close()


def test_shared_heartbeat_uses_one_third_lease_with_optional_ceiling() -> None:
    assert lease_heartbeat_interval(9) == 3
    assert lease_heartbeat_interval(9, maximum_s=1) == 1


def test_shared_heartbeat_returns_adapter_outcome() -> None:
    observed_waits: list[float] = []
    observed_updates: list[str] = []

    async def scenario() -> str:
        stop = asyncio.Event()

        async def wait(seconds: float, wait_stop: asyncio.Event | None) -> bool:
            assert wait_stop is stop
            observed_waits.append(seconds)
            return False

        async def heartbeat() -> str:
            return "renewed"

        async def inspect(update: str) -> str | None:
            observed_updates.append(update)
            return "terminal"

        return await run_durable_lease_heartbeat(
            heartbeat,
            lease_seconds=9,
            stop=stop,
            stopped_outcome="stopped",
            maximum_interval_s=1,
            after_heartbeat=inspect,
            wait=wait,
        )

    assert asyncio.run(scenario()) == "terminal"
    assert observed_waits == [1]
    assert observed_updates == ["renewed"]


def test_shared_heartbeat_reconciles_post_heartbeat_inspection_failure() -> None:
    inspection_failure = RuntimeError("inspection failed")
    reconciled: list[Exception] = []

    async def scenario() -> str:
        stop = asyncio.Event()

        async def wait(_seconds: float, _stop: asyncio.Event | None) -> bool:
            return False

        async def heartbeat() -> str:
            return "renewed"

        async def inspect(update: str) -> str | None:
            assert update == "renewed"
            raise inspection_failure

        async def reconcile(error: Exception) -> str | None:
            reconciled.append(error)
            return "terminal"

        return await run_durable_lease_heartbeat(
            heartbeat,
            lease_seconds=3,
            stop=stop,
            stopped_outcome="stopped",
            after_heartbeat=inspect,
            on_failure=reconcile,
            wait=wait,
        )

    assert asyncio.run(scenario()) == "terminal"
    assert reconciled == [inspection_failure]


def test_shared_heartbeat_returns_adapter_lost_lease_outcome() -> None:
    heartbeat_failure = KeyError("lease lost")

    async def scenario() -> str:
        stop = asyncio.Event()

        async def wait(_seconds: float, _stop: asyncio.Event | None) -> bool:
            return False

        async def heartbeat() -> object:
            raise heartbeat_failure

        async def reconcile(error: Exception) -> str | None:
            assert error is heartbeat_failure
            return "lost"

        return await run_durable_lease_heartbeat(
            heartbeat,
            lease_seconds=3,
            stop=stop,
            stopped_outcome="stopped",
            on_failure=reconcile,
            wait=wait,
        )

    assert asyncio.run(scenario()) == "lost"


def test_shared_heartbeat_propagates_unreconciled_failure() -> None:
    heartbeat_failure = KeyError("heartbeat unavailable")

    async def scenario() -> None:
        stop = asyncio.Event()

        async def wait(_seconds: float, _stop: asyncio.Event | None) -> bool:
            return False

        async def heartbeat() -> object:
            raise heartbeat_failure

        await run_durable_lease_heartbeat(
            heartbeat,
            lease_seconds=3,
            stop=stop,
            stopped_outcome=None,
            wait=wait,
        )

    with pytest.raises(KeyError, match="heartbeat unavailable") as raised:
        asyncio.run(scenario())
    assert raised.value is heartbeat_failure


def test_polling_turn_skips_busy_handler_without_admission_hints() -> None:
    now = 0.0
    group = DurableWorkerPollerGroup()
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=1.0, minimum_idle_delay_s=0.1, jitter_ratio=0.0
    )
    pollers = [group.subscribe(policy, clock=lambda: now) for _ in range(3)]

    async def scenario() -> None:
        nonlocal now

        async def claim() -> str:
            return "claimed"

        async def empty() -> None:
            return None

        # Worker 1 handles a child. Workers 2 and 0 audit empty namespaces;
        # their rotation must skip worker 1 until its handler completes.
        assert (await pollers[0].claim(empty)).attempted
        now += 0.1
        assert (await pollers[1].claim(claim)).value == "claimed"
        assert (await pollers[2].claim(empty)).attempted
        now += 0.1
        assert (await pollers[0].claim(empty)).attempted
        now += 0.2
        assert (await pollers[2].claim(claim)).value == "claimed"
        assert (await pollers[0].claim(claim)).value == "claimed"
        # All handlers were occupied; finishing one restores polling capacity.
        pollers[1].begin_step()
        assert (await pollers[1].claim(empty)).attempted

    try:
        asyncio.run(scenario())
    finally:
        for poller in pollers:
            poller.close()
    assert group.subscriber_count == 0


def test_closing_preferred_poller_skips_busy_handler() -> None:
    now = 0.0
    group = DurableWorkerPollerGroup()
    policy = DurableWorkerDemandPolicy(
        dispatch_latency_s=1.0, minimum_idle_delay_s=0.1, jitter_ratio=0.0
    )
    closing, busy, ready = [group.subscribe(policy, clock=lambda: now) for _ in range(3)]

    async def scenario() -> None:
        nonlocal now

        async def claim() -> str:
            return "task"

        async def empty() -> None:
            return None

        assert (await closing.claim(empty)).attempted
        now = 0.1
        assert (await busy.claim(claim)).value == "task"
        assert (await ready.claim(empty)).attempted
        closing.close()
        now = 0.2
        assert (await ready.claim(claim)).value == "task"

    try:
        asyncio.run(scenario())
    finally:
        closing.close()
        busy.close()
        ready.close()
    assert group.subscriber_count == 0


def test_event_loop_lag_monitor_measures_a_blocked_loop_and_warns_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.observability import event_loop_lag
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    monkeypatch.setattr(event_loop_lag, "_last_warning_at", None)
    metrics = DurableWorkerMetrics()
    monitor = EventLoopLagMonitor(
        interval_s=0.01,
        warning_threshold_s=0.05,
        sustained_samples=1,
        on_sample=metrics.event_loop_lag,
    )

    async def scenario() -> None:
        monitor.start()
        with pytest.raises(RuntimeError, match="already running"):
            monitor.start()
        await asyncio.sleep(0.03)
        # Two blocks, each longer than the threshold.
        for _ in range(2):
            time.sleep(0.1)
            await asyncio.sleep(0.03)
        monitor.stop()
        stopped_at = monitor.snapshot().samples
        await asyncio.sleep(0.05)
        assert monitor.snapshot().samples == stopped_at

    with caplog.at_level("WARNING", logger="cayu.observability.event_loop_lag"):
        asyncio.run(scenario())
    snapshot = monitor.snapshot()
    assert not monitor.running
    assert snapshot.samples >= 3
    assert snapshot.lagging_samples >= 2
    assert snapshot.maximum_lag_s >= 0.05
    assert snapshot.total_lag_s >= 2 * 0.05
    warnings = _lag_warnings(caplog)
    assert len(warnings) == 1
    assert "for 1 sample in a row" in warnings[0]
    assert "--processes" in warnings[0]
    worker = metrics.snapshot()
    assert worker.event_loop_lag_samples == snapshot.samples
    assert worker.event_loop_lag_max_s == pytest.approx(snapshot.maximum_lag_s)
    assert worker.event_loop_lag_total_s == pytest.approx(snapshot.total_lag_s)
    assert worker.current_event_loop_lag_s == pytest.approx(snapshot.current_lag_s)


def test_event_loop_lag_monitor_drops_a_failing_callback_and_validates_settings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    calls = 0

    def fail(_lag: float) -> None:
        nonlocal calls
        calls += 1
        raise ValueError("metrics backend is down")

    monitor = EventLoopLagMonitor(interval_s=0.01, warning_threshold_s=None, on_sample=fail)

    async def scenario() -> None:
        monitor.start()
        await asyncio.sleep(0.06)
        monitor.stop()

    with caplog.at_level("WARNING", logger="cayu.observability.event_loop_lag"):
        asyncio.run(scenario())
    assert calls == 1
    assert monitor.snapshot().samples > 1
    assert monitor.snapshot().lagging_samples == 0
    assert [record.getMessage() for record in caplog.records] == [
        "An event-loop lag callback failed and was removed."
    ]
    for settings in (
        {"interval_s": 0},
        {"interval_s": float("nan")},
        {"warning_threshold_s": -1.0},
        {"warning_interval_s": True},
    ):
        with pytest.raises(ValueError, match="positive number of seconds"):
            EventLoopLagMonitor(**settings)
    for samples in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="sustained_samples"):
            EventLoopLagMonitor(sustained_samples=samples)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="on_sample"):
        EventLoopLagMonitor(on_sample=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="active_sessions"):
        EventLoopLagMonitor(active_sessions=1)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        EventLoopLagMonitor().start()


class _FakeWarningClock:
    """Stands in for ``monotonic`` in the process-wide warning rate limit."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def lag_warning_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeWarningClock:
    from cayu.observability import event_loop_lag

    clock = _FakeWarningClock()
    monkeypatch.setattr(event_loop_lag, "_last_warning_at", None)
    monkeypatch.setattr(event_loop_lag, "monotonic", clock)
    return clock


def _lag_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cayu.observability.event_loop_lag"
        and record.getMessage().startswith("The event loop")
    ]


def test_event_loop_lag_warns_only_when_lag_stays_high_while_sessions_run(
    lag_warning_clock: _FakeWarningClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    sessions = 0
    counted = 0

    def active_sessions() -> int:
        nonlocal counted
        counted += 1
        return sessions

    monitor = EventLoopLagMonitor(
        warning_threshold_s=0.25,
        sustained_samples=3,
        warning_interval_s=60.0,
        active_sessions=active_sessions,
    )
    # The lag source is injected: each value is one sample of how late the timer ran.
    with caplog.at_level("WARNING", logger="cayu.observability.event_loop_lag"):
        # A healthy loop never asks for the session count.
        for lag in (0.001, 0.01, 0.2):
            monitor._record(lag)
        assert counted == 0
        # Lag with no session running is not saturation by sessions.
        for _ in range(5):
            monitor._record(0.5)
        assert _lag_warnings(caplog) == []
        # One slow callback, or a run broken by a healthy sample, does not warn.
        sessions = 2
        for lag in (0.5, 0.5, 0.1, 0.5, 0.5, 0.01):
            monitor._record(lag)
        assert _lag_warnings(caplog) == []
        # Three lagging samples in a row while sessions run warn once.
        for lag in (0.3, 0.4, 0.6):
            monitor._record(lag)
        warnings = _lag_warnings(caplog)
        assert len(warnings) == 1
        assert "0.25 s or more late for 3 samples in a row (0.60 s now)" in warnings[0]
        assert "while 2 sessions were running" in warnings[0]
        assert "--processes" in warnings[0]
        assert "max_concurrency" in warnings[0]
        # Still lagging inside the interval: rate-limited for the whole process.
        lag_warning_clock.now += 59.0
        for _ in range(4):
            monitor._record(1.0)
        assert len(_lag_warnings(caplog)) == 1
        # Once the interval has passed, lag that is still high warns again.
        sessions = 1
        lag_warning_clock.now += 1.0
        monitor._record(1.0)
    warnings = _lag_warnings(caplog)
    assert len(warnings) == 2
    assert "for 8 samples in a row (1.00 s now) while 1 session was running" in warnings[1]
    snapshot = monitor.snapshot()
    assert snapshot.samples == 22
    assert snapshot.lagging_samples == 17
    assert snapshot.maximum_lag_s == pytest.approx(1.0)


def test_event_loop_lag_rate_limit_is_shared_by_every_monitor_in_the_process(
    lag_warning_clock: _FakeWarningClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    first = EventLoopLagMonitor(sustained_samples=2, active_sessions=lambda: 3)
    second = EventLoopLagMonitor(sustained_samples=2)
    with caplog.at_level("WARNING", logger="cayu.observability.event_loop_lag"):
        for monitor in (first, second, first, second):
            monitor._record(2.0)
        assert len(_lag_warnings(caplog)) == 1
        lag_warning_clock.now += 60.0
        second._record(2.0)
    warnings = _lag_warnings(caplog)
    assert len(warnings) == 2
    # Without a session count the warning says nothing about sessions.
    assert "session" not in warnings[1].split("Runtime work")[0]


def test_event_loop_lag_restart_does_not_carry_an_earlier_run_of_late_samples(
    lag_warning_clock: _FakeWarningClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    monitor = EventLoopLagMonitor(sustained_samples=4, active_sessions=lambda: 1)

    async def monitoring_period(late_samples: int) -> None:
        monitor.start()
        try:
            for _ in range(late_samples):
                monitor._record(1.0)
        finally:
            monitor.stop()

    with caplog.at_level("WARNING", logger="cayu.observability.event_loop_lag"):
        asyncio.run(monitoring_period(3))
        asyncio.run(monitoring_period(1))
        assert _lag_warnings(caplog) == []
        asyncio.run(monitoring_period(4))
    assert len(_lag_warnings(caplog)) == 1
    # The measurements still add up across periods.
    assert monitor.snapshot().lagging_samples == 8


def test_event_loop_lag_drops_a_failing_session_count_and_still_warns(
    lag_warning_clock: _FakeWarningClock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.observability.event_loop_lag import EventLoopLagMonitor

    calls = 0

    def broken_count() -> int:
        nonlocal calls
        calls += 1
        raise RuntimeError("session registry is closed")

    monitor = EventLoopLagMonitor(sustained_samples=2, active_sessions=broken_count)
    invalid = EventLoopLagMonitor(sustained_samples=1, active_sessions=lambda: -1)
    with caplog.at_level("WARNING", logger="cayu.observability.event_loop_lag"):
        for _ in range(3):
            monitor._record(1.0)
        lag_warning_clock.now += 60.0
        invalid._record(1.0)
    assert calls == 1
    messages = [record.getMessage() for record in caplog.records]
    assert messages.count("An event-loop lag session count failed and was removed.") == 2
    warnings = _lag_warnings(caplog)
    assert len(warnings) == 2
    assert "for 2 samples in a row (1.00 s now). Runtime work" in warnings[0]


def test_worker_metrics_ignore_invalid_event_loop_lag() -> None:
    metrics = DurableWorkerMetrics()
    metrics.event_loop_lag(float("nan"))
    metrics.event_loop_lag(-1.0)
    metrics.event_loop_lag(0.25)
    metrics.event_loop_lag(0.5)
    metrics.event_loop_lag(0.125)
    snapshot = metrics.snapshot()
    assert snapshot.event_loop_lag_samples == 3
    assert snapshot.event_loop_lag_total_s == pytest.approx(0.875)
    assert snapshot.event_loop_lag_max_s == pytest.approx(0.5)
    assert snapshot.current_event_loop_lag_s == pytest.approx(0.125)


def test_worker_metrics_count_active_handlers_without_a_snapshot() -> None:
    metrics = DurableWorkerMetrics(configured_handler_capacity=2)
    assert metrics.active_handler_count() == 0
    metrics.handler_started()
    metrics.handler_started()
    assert metrics.active_handler_count() == 2
    metrics.handler_finished()
    assert metrics.active_handler_count() == metrics.snapshot().active_handlers == 1
