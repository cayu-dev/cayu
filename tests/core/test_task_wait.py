from __future__ import annotations

import asyncio
import contextlib
import threading
import time

import pytest

import cayu._task_wait as task_wait
from cayu._task_wait import (
    absorb_consumed_cancellation_delivery,
    await_shielded_task_outcome,
    capture_owned_task_outcome,
    consume_pending_task_cancellation,
    redeliver_task_cancellation,
    restore_task_cancellation_requests,
    run_thread_to_completion,
)


@pytest.mark.parametrize("child_fails", [False, True])
def test_shielded_task_outcome_ignores_handled_historical_cancellation(
    child_fails: bool,
) -> None:
    child_error = RuntimeError("child failed")

    async def child() -> str:
        if child_fails:
            raise child_error
        return "done"

    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("preexisting cancellation")
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.sleep(0)
        assert exc_info.value.args == ("preexisting cancellation",)
        try:
            outcome = await await_shielded_task_outcome(asyncio.create_task(child()))
            assert current.cancelling() == 1
            return outcome
        finally:
            current.uncancel()

    outcome = asyncio.run(run())

    assert outcome.cancellation is None
    if child_fails:
        assert outcome.result is None
        assert outcome.error is child_error
    else:
        assert outcome.result == "done"
        assert outcome.error is None


def test_shielded_task_outcome_retains_explicitly_owned_cancellation() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("owned cancellation")
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.sleep(0)
        outcome = await await_shielded_task_outcome(
            asyncio.create_task(asyncio.sleep(0, result="done")),
            cancellation=exc_info.value,
        )
        assert current.cancelling() == 0
        return outcome

    outcome = asyncio.run(run())

    assert outcome.result == "done"
    assert outcome.error is None
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("owned cancellation",)
    assert outcome.cancellation_requests_consumed == 1


def test_shielded_task_outcome_preserves_history_before_explicit_cancellation() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("historical cancellation")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(0)
        current.cancel("owned cancellation")
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.sleep(0)
        try:
            outcome = await await_shielded_task_outcome(
                asyncio.create_task(asyncio.sleep(0, result="done")),
                cancellation=exc_info.value,
            )
            assert current.cancelling() == 1
            return outcome
        finally:
            current.uncancel()

    outcome = asyncio.run(run())

    assert outcome.result == "done"
    assert outcome.error is None
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("owned cancellation",)


def test_shielded_task_outcome_retains_explicit_unwinding_cancellation() -> None:
    child_error = RuntimeError("cleanup failed")
    outcomes: list[task_wait.ShieldedTaskOutcome[None]] = []

    async def child() -> None:
        raise child_error

    async def run() -> None:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("unwinding cancellation")
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError as cancellation:
            outcome = await await_shielded_task_outcome(
                asyncio.create_task(child()),
                cancellation=cancellation,
            )
            assert current.cancelling() == 0
            outcomes.append(outcome)
            raise

    with pytest.raises(asyncio.CancelledError, match="unwinding cancellation"):
        asyncio.run(run())

    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.result is None
    assert outcome.error is child_error
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("unwinding cancellation",)


def test_shielded_task_outcome_does_not_claim_child_cancellation_from_historical_count() -> None:
    child_cancellation = asyncio.CancelledError("child cancellation")

    async def child() -> None:
        raise child_cancellation

    async def run() -> task_wait.ShieldedTaskOutcome[None]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("historical cancellation")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(0)
        try:
            outcome = await await_shielded_task_outcome(asyncio.create_task(child()))
            assert current.cancelling() == 1
            return outcome
        finally:
            current.uncancel()

    outcome = asyncio.run(run())

    assert outcome.cancellation is None
    assert outcome.error is child_cancellation


def test_shielded_task_outcome_preserves_historical_count_during_new_cancellation() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("historical cancellation")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(0)

        child_started = asyncio.Event()
        allow_child = asyncio.Event()

        async def child() -> str:
            child_started.set()
            await allow_child.wait()
            return "done"

        async def cancel_during_wait() -> None:
            await child_started.wait()
            current.cancel("new cancellation")
            allow_child.set()

        canceller = asyncio.create_task(cancel_during_wait())
        try:
            outcome = await await_shielded_task_outcome(asyncio.create_task(child()))
            await canceller
            assert current.cancelling() == 1
            return outcome
        finally:
            current.uncancel()

    outcome = asyncio.run(run())

    assert outcome.result == "done"
    assert outcome.error is None
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("new cancellation",)


def test_shielded_task_outcome_observes_real_cancellation_during_wait() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        child_started = asyncio.Event()
        allow_child = asyncio.Event()

        async def child() -> str:
            child_started.set()
            await allow_child.wait()
            return "done"

        waiter = asyncio.create_task(await_shielded_task_outcome(asyncio.create_task(child())))
        await child_started.wait()
        waiter.cancel("cancel during shielded wait")
        await asyncio.sleep(0)
        assert not waiter.done()
        allow_child.set()
        outcome = await waiter
        assert not waiter.cancelled()
        assert waiter.cancelling() == 0
        return outcome

    outcome = asyncio.run(run())

    assert outcome.result == "done"
    assert outcome.error is None
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("cancel during shielded wait",)


def test_shielded_task_outcome_preserves_not_yet_delivered_cancellation_message() -> None:
    async def child() -> str:
        await asyncio.sleep(0)
        return "done"

    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("pending cancellation")
        return await await_shielded_task_outcome(asyncio.create_task(child()))

    outcome = asyncio.run(run())

    assert outcome.result == "done"
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("pending cancellation",)


def test_shielded_task_outcome_preserves_history_before_pending_cancellation() -> None:
    async def child() -> str:
        await asyncio.sleep(0)
        return "done"

    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        current = asyncio.current_task()
        assert current is not None
        current.cancel("historical cancellation")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(0)
        current.cancel("pending cancellation")
        try:
            outcome = await await_shielded_task_outcome(asyncio.create_task(child()))
            assert current.cancelling() == 1
            return outcome
        finally:
            current.uncancel()

    outcome = asyncio.run(run())

    assert outcome.result == "done"
    assert outcome.error is None
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("pending cancellation",)


def test_shielded_task_outcome_observes_success_completed_during_timeout_checkpoint() -> None:
    async def child() -> str:
        return "done"

    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        return await await_shielded_task_outcome(asyncio.create_task(child()), timeout_s=0)

    outcome = asyncio.run(run())

    assert outcome.timed_out is False
    assert outcome.result == "done"


def test_shielded_task_outcome_observes_failure_completed_during_timeout_checkpoint() -> None:
    child_error = RuntimeError("cleanup failed")

    async def child() -> None:
        raise child_error

    async def run() -> task_wait.ShieldedTaskOutcome[None]:
        return await await_shielded_task_outcome(asyncio.create_task(child()), timeout_s=0)

    outcome = asyncio.run(run())

    assert outcome.timed_out is False
    assert outcome.error is child_error


def test_shielded_task_outcome_zero_timeout_includes_initial_checkpoint() -> None:
    async def run() -> tuple[task_wait.ShieldedTaskOutcome[str], bool]:
        child = asyncio.create_task(asyncio.sleep(0, result="done"))
        outcome = await await_shielded_task_outcome(child, timeout_s=0)
        await child
        return outcome, child.done()

    outcome, child_done = asyncio.run(run())

    assert child_done is True
    assert outcome.timed_out is True
    assert outcome.result is None


def test_shielded_task_outcome_allows_already_completed_task_at_zero_timeout() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[str]:
        child = asyncio.create_task(asyncio.sleep(0, result="done"))
        await child
        return await await_shielded_task_outcome(child, timeout_s=0)

    outcome = asyncio.run(run())

    assert outcome.timed_out is False
    assert outcome.result == "done"


def test_shielded_task_outcome_starts_bounded_settlement_after_cancellation() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[None]:
        child = asyncio.create_task(asyncio.Event().wait())
        waiter = asyncio.create_task(
            await_shielded_task_outcome(
                child,
                timeout_after_cancellation_s=0,
            )
        )
        await asyncio.sleep(0)
        waiter.cancel("bound settlement")
        try:
            return await waiter
        finally:
            child.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await child

    outcome = asyncio.run(run())

    assert outcome.timed_out is True
    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("bound settlement",)
    assert outcome.cancellation_requests_consumed == 1


def test_shielded_task_outcome_counts_repeated_cancellation_requests() -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[None]:
        child = asyncio.create_task(asyncio.Event().wait())
        waiter = asyncio.create_task(
            await_shielded_task_outcome(
                child,
                timeout_after_cancellation_s=0,
            )
        )
        await asyncio.sleep(0)
        waiter.cancel("first cancellation")
        waiter.cancel("second cancellation")
        try:
            return await waiter
        finally:
            child.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await child

    outcome = asyncio.run(run())

    assert isinstance(outcome.cancellation, asyncio.CancelledError)
    assert outcome.cancellation.args == ("second cancellation",)
    assert outcome.cancellation_requests_consumed == 2


def test_shielded_task_outcome_counts_checkpoint_time_toward_positive_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> task_wait.ShieldedTaskOutcome[None]:
        loop = asyncio.get_running_loop()
        now = 10.0
        original_sleep = task_wait.asyncio.sleep

        async def advance_clock(delay: float) -> None:
            nonlocal now
            assert delay == 0
            now += 2
            await original_sleep(0)

        monkeypatch.setattr(loop, "time", lambda: now)
        monkeypatch.setattr(task_wait.asyncio, "sleep", advance_clock)
        child = asyncio.create_task(asyncio.Event().wait())
        try:
            return await await_shielded_task_outcome(child, timeout_s=1)
        finally:
            child.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await child

    outcome = asyncio.run(run())

    assert outcome.timed_out is True
    assert outcome.result is None


@pytest.mark.parametrize("timeout_s", [None, 1.0])
def test_shielded_task_outcome_does_not_mask_fatal_signal_with_pending_child(
    monkeypatch: pytest.MonkeyPatch,
    timeout_s: float | None,
) -> None:
    fatal_signal = GeneratorExit("consumer abandoned stream")

    async def raise_fatal(_task: object, **_options: object) -> None:
        raise fatal_signal

    async def run() -> None:
        child = asyncio.create_task(asyncio.Event().wait())
        wait_primitive = "shield" if timeout_s is None else "wait"
        monkeypatch.setattr(task_wait.asyncio, wait_primitive, raise_fatal)
        try:
            with pytest.raises(GeneratorExit) as exc_info:
                await await_shielded_task_outcome(child, timeout_s=timeout_s)
            assert exc_info.value is fatal_signal
        finally:
            child.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await child

    asyncio.run(run())


def test_bounded_wait_keeps_a_cancellation_that_meets_the_childs_completion() -> None:
    async def run() -> None:
        current = asyncio.current_task()
        assert current is not None
        task = asyncio.create_task(asyncio.sleep(0, result="done"))
        task.add_done_callback(lambda _done: current.cancel("caller left"))
        outcome = await await_shielded_task_outcome(task, timeout_s=30)

        assert outcome.result == "done"
        assert outcome.cancellation is not None
        assert outcome.cancellation.args == ("caller left",)
        assert outcome.cancellation_requests_consumed == 1
        assert current.cancelling() == 0

    asyncio.run(run())


def test_bounded_wait_keeps_the_first_of_two_cancellations() -> None:
    async def run() -> None:
        release = asyncio.Event()
        child = asyncio.create_task(release.wait())
        waiter = asyncio.create_task(await_shielded_task_outcome(child, timeout_s=30))
        # The waiter's first step is its checkpoint; after the second it is in the wait.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        waiter.cancel("first")
        await asyncio.sleep(0)
        waiter.cancel("second")
        release.set()
        outcome = await waiter

        assert outcome.result is True
        assert outcome.cancellation is not None
        assert outcome.cancellation.args == ("first",)
        assert outcome.cancellation_requests_consumed == 2

    asyncio.run(run())


def test_bounded_wait_keeps_a_cancellation_that_meets_its_deadline() -> None:
    async def run() -> None:
        child = asyncio.create_task(asyncio.Event().wait())
        waiter = asyncio.create_task(await_shielded_task_outcome(child, timeout_s=0.05))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        asyncio.get_running_loop().call_later(0.06, waiter.cancel, "caller left")
        # Hold the loop until both timers are due, so they run in one turn, deadline first.
        time.sleep(0.1)
        outcome = await waiter

        assert outcome.timed_out is True
        assert outcome.cancellation is not None
        assert outcome.cancellation.args == ("caller left",)
        assert outcome.cancellation_requests_consumed == 1
        child.cancel()

    asyncio.run(run())


def test_consumed_restored_cancellation_does_not_cancel_a_returning_task() -> None:
    # Before Python 3.13, uncancel() leaves a request made while the task ran pending at zero,
    # and the task would end cancelled instead of returning its outcome.
    async def body() -> str:
        restore_task_cancellation_requests(1, cancellation=asyncio.CancelledError("restored"))
        consume_pending_task_cancellation()
        await absorb_consumed_cancellation_delivery()
        return "outcome"

    async def scenario() -> tuple[str, int]:
        task = asyncio.create_task(body())
        return await task, task.cancelling()

    assert asyncio.run(scenario()) == ("outcome", 0)


def test_a_timeout_around_a_shielded_wait_does_not_cancel_the_callers_next_await() -> None:
    async def run() -> None:
        current = asyncio.current_task()
        assert current is not None
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await run_thread_to_completion(time.sleep, 0.05)
        assert current.cancelling() == 0
        await asyncio.sleep(0)

    asyncio.run(run())


def test_a_loop_that_shuts_down_waits_for_the_running_thread() -> None:
    started, order = threading.Event(), []

    def work() -> None:
        started.set()
        # Long enough for the owner to clean up, if it doesn't wait.
        time.sleep(0.3)
        order.append("thread finished")

    async def owner() -> None:
        try:
            await run_thread_to_completion(work)
        finally:
            order.append("owner cleans up")

    async def fail() -> None:
        while not started.is_set():
            await asyncio.sleep(0)
        raise ValueError("other work failed")

    async def main() -> None:
        # ``asyncio.run`` then cancels every task there is, not only the owner.
        await asyncio.gather(owner(), fail())

    with pytest.raises(ValueError, match="other work failed"):
        asyncio.run(main())
    assert order == ["thread finished", "owner cleans up"]


def test_a_thread_may_raise_what_a_future_cannot_carry() -> None:
    def stop() -> None:
        raise StopIteration("nothing left")

    async def run() -> None:
        async with asyncio.timeout(5):
            await run_thread_to_completion(stop)

    # A coroutine turns StopIteration into a RuntimeError, wherever it comes from.
    with pytest.raises(RuntimeError, match="StopIteration") as caught:
        asyncio.run(run())
    assert isinstance(caught.value.__cause__, StopIteration)


def test_redelivered_cancellation_keeps_its_request_count_and_message() -> None:
    async def owner() -> None:
        current = asyncio.current_task()
        assert current is not None
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as cancellation:
            consume_pending_task_cancellation(cancellation)
            assert current.cancelling() == 0
            await redeliver_task_cancellation(2, cancellation=cancellation)
            assert current.cancelling() == 2
            raise

    async def run() -> None:
        task = asyncio.create_task(owner())
        await asyncio.sleep(0)
        task.cancel("caller left")
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.args == ("caller left",)
        assert task.cancelled() and task.cancelling() == 2

    asyncio.run(run())


def test_absorbing_leaves_an_outstanding_request_to_its_task() -> None:
    async def body() -> None:
        asyncio.current_task().cancel("outstanding")
        await absorb_consumed_cancellation_delivery()
        await asyncio.sleep(0)

    async def scenario() -> asyncio.CancelledError:
        task = asyncio.create_task(body())
        with pytest.raises(asyncio.CancelledError) as raised:
            await task
        return raised.value

    assert asyncio.run(scenario()).args == ("outstanding",)


def test_captured_owned_cancellation_keeps_its_cause_through_task_completion() -> None:
    cleanup = ValueError("cleanup failed")

    async def cancelled_with_cause() -> None:
        cancellation = asyncio.CancelledError("stop")
        # The owner restores the request it consumed just before the cancellation escapes.
        restore_task_cancellation_requests(1, cancellation=cancellation)
        raise cancellation from cleanup

    async def scenario():
        task = asyncio.create_task(capture_owned_task_outcome(cancelled_with_cause))
        return await task

    outcome = asyncio.run(scenario())
    assert type(outcome.error) is asyncio.CancelledError
    assert outcome.error.args == ("stop",)
    assert outcome.error.__cause__ is cleanup


def test_consumed_cancellation_stays_in_progress_until_redelivered() -> None:
    async def run() -> list[bool]:
        task = asyncio.current_task()
        assert task is not None
        observed = [task_wait.cancellation_in_progress()]
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(1)
        observed.append(task_wait.cancellation_in_progress())
        consume_pending_task_cancellation()
        # Consumed to finish cleanup: still handling it.
        observed.append(task.cancelling() == 0 and task_wait.cancellation_in_progress())
        restore_task_cancellation_requests(1)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(1)
        while task.cancelling():
            task.uncancel()
        # Redelivered and handled by the caller: no longer in progress.
        observed.append(task_wait.cancellation_in_progress())
        return observed

    assert asyncio.run(run()) == [False, True, True, False]


def test_consumed_cancellation_scope_keeps_state_inside_its_unit_of_work() -> None:
    async def run() -> list[bool]:
        task = asyncio.current_task()
        assert task is not None
        scope = task_wait.ConsumedCancellationScope()
        observed = []
        with scope.step():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(1)
            consume_pending_task_cancellation()
            observed.append(task_wait.cancellation_in_progress())
        # The finished unit's interruption does not reach the caller ...
        observed.append(task_wait.cancellation_in_progress())
        # ... while the unit's own later steps still see it.
        with scope.step():
            observed.append(task_wait.cancellation_in_progress())
        with task_wait.ConsumedCancellationScope().step():
            observed.append(task_wait.cancellation_in_progress())
        return observed

    assert asyncio.run(run()) == [True, False, True, False]
