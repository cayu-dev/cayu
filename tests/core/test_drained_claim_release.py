"""A claim with no handler left to drain leaves through one exit table."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from cayu.tasks._task_run_settlement import release_drained_claim
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskClaimLost, TaskStatus
from cayu.tasks.terminalization import TaskTerminalizationConflict


class _Store:
    def __init__(self, *outcomes: BaseException | None, loaded=None) -> None:
        self.outcomes = list(outcomes)
        self.loaded = loaded
        self.releases: list[tuple[str, str, int]] = []

    async def release_task(self, task_id, worker_id, *, claim_generation):
        self.releases.append((task_id, worker_id, claim_generation))
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if outcome is not None:
            raise outcome

    async def load_task(self, _task_id):
        return self.loaded


async def _release(store: _Store, failure: Exception | None, settled: list[str]) -> bool:
    async def settle_cancellation() -> None:
        settled.append("cancelled")

    return await release_drained_claim(
        store,
        task_id="task",
        worker_id="worker",
        claim_generation=3,
        failure=failure,
        settle_cancellation=settle_cancellation,
        release_failure_message="failure and release both failed",
    )


@pytest.mark.parametrize("failure", [None, OSError("pre-admission")], ids=["stopped", "failed"])
@pytest.mark.parametrize(
    ("outcomes", "released", "cancelled"),
    [
        ((), True, False),
        ((ConnectionError("transient"),), True, False),
        ((TaskTerminalizationConflict("operator cancelled"),), False, True),
        ((TaskClaimLost("another owner"),), False, False),
    ],
    ids=["released", "retried", "operator-cancelled", "claim-lost"],
)
def test_every_release_exit_settles_the_claim(failure, outcomes, released, cancelled):
    store, settled = _Store(*outcomes), []
    assert asyncio.run(_release(store, failure, settled)) is released
    assert settled == (["cancelled"] if cancelled else [])
    assert set(store.releases) == {("task", "worker", 3)}


@pytest.mark.parametrize("failure", [None, OSError("pre-admission")], ids=["stopped", "failed"])
def test_a_release_that_keeps_failing_is_reported_with_its_cause(failure):
    store = _Store(ConnectionError("first"), ConnectionError("second"))
    with pytest.raises(BaseException) as raised:
        asyncio.run(_release(store, failure, []))
    assert len(store.releases) == 2
    if failure is None:
        assert type(raised.value) is ConnectionError
    else:
        assert type(raised.value) is ExceptionGroup
        first, second = raised.value.exceptions
        assert first is failure and str(second) == "second"


def test_caller_cancellation_is_chained_to_the_failure():
    failure = OSError("pre-admission")
    with pytest.raises(asyncio.CancelledError) as raised:
        asyncio.run(_release(_Store(asyncio.CancelledError()), failure, []))
    assert raised.value.__cause__ is failure


def test_expired_cancelled_claim_still_settles_cancellation_on_claim_lost():
    """When a claim's lease expires after operator cancellation, release_task raises
    TaskClaimLost before checking cancellation; drained release still settles it."""

    async def scenario() -> None:
        now = [datetime(2026, 1, 1, tzinfo=UTC)]
        store = InMemoryTaskStore(ownership_clock=lambda: now[0])
        await store.create_task(TaskCreate(task_id="task", type="cayu.dispatch"))
        claimed = await store.claim_task("worker", lease_seconds=5)
        assert claimed is not None
        await store.cancel_task(claimed.id, {"code": "operator_cancelled"})
        # Lease lapses before release_task reaches the store.
        now[0] += timedelta(seconds=6)
        settled: list[str] = []

        async def settle_cancellation() -> None:
            settled.append("cancelled")

        released = await release_drained_claim(
            store,
            task_id=claimed.id,
            worker_id="worker",
            claim_generation=claimed.claim_generation,
            failure=None,
            settle_cancellation=settle_cancellation,
            release_failure_message="failure and release both failed",
        )
        assert released is False
        assert settled == ["cancelled"]

        # Reclaiming an uncancelled expired claim leaves it pending, so a later
        # claim loss does not falsely invoke settle_cancellation.
        await store.create_task(TaskCreate(task_id="other", type="cayu.dispatch"))
        other = await store.claim_task("worker", lease_seconds=5)
        assert other is not None
        now[0] += timedelta(seconds=6)
        other_settled: list[str] = []
        other_released = await release_drained_claim(
            store,
            task_id=other.id,
            worker_id="worker",
            claim_generation=other.claim_generation,
            failure=None,
            settle_cancellation=lambda: _append_cancelled(other_settled),
            release_failure_message="failure and release both failed",
        )
        assert other_released is False
        assert other_settled == []
        loaded = await store.load_task(other.id)
        assert loaded is not None and loaded.status is TaskStatus.CLAIMED

    async def _append_cancelled(target: list[str]) -> None:
        target.append("cancelled")

    asyncio.run(scenario())
