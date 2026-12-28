"""A test that waits for a worker thread fails plainly when the worker doesn't come."""

import asyncio
import threading

import pytest
from tests import worker_thread_waits
from tests.worker_thread_waits import releasing, worker_reaches


def test_a_worker_that_never_comes_is_a_failure_and_not_a_hang(monkeypatch) -> None:
    monkeypatch.setattr(worker_thread_waits, "WORKER_WAIT_LIMIT_S", 0.05)

    with pytest.raises(AssertionError, match=r"did not get there within 0\.05 seconds"):
        asyncio.run(worker_reaches(threading.Event()))


def test_an_operation_that_ends_first_is_reported_with_its_own_error() -> None:
    failure = RuntimeError("the store refused the call")

    async def scenario() -> None:
        async def operation() -> None:
            raise failure

        await worker_reaches(threading.Event(), asyncio.create_task(operation()))

    with pytest.raises(AssertionError, match="ended before its worker got there") as raised:
        asyncio.run(scenario())
    assert raised.value.__cause__ is failure


def test_a_scenario_that_fails_releases_its_blocked_worker() -> None:
    started, release = threading.Event(), threading.Event()
    released: list[bool] = []

    def blocked() -> None:
        started.set()
        released.append(release.wait(timeout=worker_thread_waits.WORKER_WAIT_LIMIT_S))

    async def scenario() -> None:
        operation = asyncio.create_task(asyncio.to_thread(blocked))
        await worker_reaches(started, operation)
        raise LookupError("the test failed here")

    with pytest.raises(LookupError, match="the test failed here"):
        asyncio.run(releasing(release, scenario()))
    # asyncio.run has waited for the thread, which was let go and didn't run into its limit.
    assert released == [True]
