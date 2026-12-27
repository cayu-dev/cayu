"""A queue worker whose store is slow to acknowledge that an execution ended."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime, timedelta
from time import monotonic

import pytest
from tests.core import test_dispatch_closed_session as closed_session
from tests.core.test_dispatch import _dispatch_request

from cayu import Message, ResumeRequest
from cayu.tasks import TaskExecutionSettlementPending, TaskStatus
from cayu.tasks import _execution_settlement as ownership
from cayu.tasks.abandoned import has_cancellation_fence, is_fenced_after_worker_loss
from cayu.tasks.terminalization import TaskTerminalizationConflict

unique = closed_session.unique
world = closed_session.world
# What is tested is the worker's. The stores differ in nothing it sees.
LEASE = 400  # Longer than a dispatch's default lease.
some_stores = pytest.mark.parametrize("backend", ["memory", "sqlite"])


@pytest.fixture(autouse=True)
def short_watch(monkeypatch):
    monkeypatch.setattr(ownership, "_OBSERVATION_TIMEOUT_SECONDS", 0.05)


class _Blocked:
    """One call of a method that answers only when it is let through."""

    def __init__(self, monkeypatch, owner, name, *, call) -> None:
        self.entered, self.through = asyncio.Event(), asyncio.Event()
        original, calls = getattr(owner, name), 0

        async def blocked(*args):
            nonlocal calls
            calls += 1
            if calls == call:
                self.entered.set()
                await self.through.wait()
            return await original(*args)

        monkeypatch.setattr(owner, name, blocked)


def _blocks(monkeypatch, world, slow):
    """The write after a dispatch ran, or the read before one that was refused is put back."""

    if slow == "write":
        return _Blocked(monkeypatch, type(world.tasks), "_settle_task_group_execution", call=1)
    return _Blocked(monkeypatch, world.app, "_queued_dispatch_settlement_state", call=2)


@contextlib.asynccontextmanager
async def _worker(world, worker_id="worker"):
    stop = asyncio.Event()
    running = asyncio.create_task(
        world.dispatcher.run_worker(
            world.app, worker_id=worker_id, stop=stop, poll_interval_s=0.05, reclaim_every_s=0.1
        )
    )
    try:
        yield running, stop
    finally:
        stop.set()
        await asyncio.gather(running, return_exceptions=True)


@contextlib.asynccontextmanager
async def _busy(world, session_id):
    async def resume():
        request = ResumeRequest(session_id=session_id, messages=[Message.text("user", "wait")])
        async for _ in world.app.resume(request):
            pass

    running = asyncio.create_task(resume())
    try:
        await world.provider.waiting.wait()
        yield
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def _become(world, handle, status):
    async with asyncio.timeout(60):
        while (await world.task(handle)).status is not status:
            await asyncio.sleep(0.02)


@some_stores
@pytest.mark.parametrize("slow", ["write", "read"])
def test_the_worker_goes_on_after_a_slow_acknowledgement(
    slow, backend, world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        blocked = _blocks(monkeypatch, world, slow)
        async with (
            _busy(world, name) if slow == "read" else contextlib.nullcontext(),
            _worker(world) as (running, _),
        ):
            await blocked.entered.wait()
            await asyncio.sleep(0.5)  # Several watches pass.
            assert not running.done()
            blocked.through.set()
            if slow == "read":
                # The refused dispatch is back in the queue and doesn't wait for its lease.
                await _become(world, first, TaskStatus.PENDING)
        async with _worker(world):
            second = await world.app.dispatch(_dispatch_request(name, unique("second")))
            await _become(world, first, TaskStatus.COMPLETED)
            await _become(world, second, TaskStatus.COMPLETED)
        assert "acknowledgement is slow" in caplog.text
        assert len(world.provider.answered) == 3

    world(scenario, backend)


@some_stores
@pytest.mark.parametrize("slow", ["write", "read"])
def test_no_answer_for_a_whole_lease_ends_the_worker_and_repeats_nothing(
    slow, backend, world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        blocked = _blocks(monkeypatch, world, slow)
        async with (
            _busy(world, name) if slow == "read" else contextlib.nullcontext(),
            _worker(world) as (running, _),
        ):
            while "acknowledgement is slow" not in caplog.text:
                await asyncio.sleep(0.02)
            assert not running.done()
            # The whole lease passes at once.
            monkeypatch.setattr(ownership, "monotonic", lambda: monotonic() + LEASE)
            with pytest.raises(BaseException) as ended:
                await asyncio.wait_for(running, 60)
            [settlement] = ownership.pending_task_execution_settlements(ended.value)
            if slow == "write":
                assert type(ended.value) is TaskExecutionSettlementPending
                assert (await world.task(first)).status is TaskStatus.COMPLETED
            assert [
                record.levelno
                for record in caplog.records
                if "worker worker stops" in record.message
            ] == [logging.ERROR]
        world.tasks._ownership_clock = lambda: datetime.now(UTC) + timedelta(seconds=LEASE)
        async with _worker(world, worker_id="another"):
            second = await world.app.dispatch(_dispatch_request(name, unique("second")))
            await _become(world, second, TaskStatus.COMPLETED)
            if slow == "read":
                # Nobody proved that the refused dispatch ended, so it isn't run: it is
                # listed among the fenced tasks, for a person or a reconciler to settle.
                async with asyncio.timeout(60):
                    while not is_fenced_after_worker_loss(
                        await world.task(first), world.tasks._ownership_clock()
                    ) or not has_cancellation_fence(await world.task(first)):
                        await asyncio.sleep(0.02)
            before = await world.task(first)
            # The late answer changes nothing of it.
            blocked.through.set()
            with contextlib.suppress(TaskExecutionSettlementPending):
                await settlement.retry()
            assert (await world.task(first)).status is before.status
        # The turns that ran: the first one of the session, one per dispatch that was not
        # fenced, each of them once.
        assert len(world.provider.answered) == (3 if slow == "write" else 2)

    world(scenario, backend)


@some_stores
@pytest.mark.parametrize("slow", ["write", "read"])
@pytest.mark.parametrize("ends", ["stop", "cancel"])
def test_shutdown_does_not_wait_for_a_slow_acknowledgement(
    ends, slow, backend, world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        blocked = _blocks(monkeypatch, world, slow)
        async with (
            _busy(world, name) if slow == "read" else contextlib.nullcontext(),
            _worker(world) as (running, stop),
        ):
            while "acknowledgement is slow" not in caplog.text:
                await asyncio.sleep(0.02)
            assert not running.done()
            stop.set() if ends == "stop" else running.cancel()
            # Its lease is 300 seconds.
            done, _ = await asyncio.wait({running}, timeout=20)
            assert done
            assert running.cancelled() or running.exception() is not None
            if slow == "read":
                # Nobody knows whether it was admitted: it stays claimed, and is fenced later.
                left = await world.task(first)
                assert left.status is TaskStatus.CLAIMED and left.started_at is not None
                assert not has_cancellation_fence(left)
            blocked.through.set()

    world(scenario, backend)


@some_stores
@pytest.mark.parametrize("ends", ["goes on", "stop", "cancel"])
def test_a_refusal_that_is_proven_is_put_back_before_its_acknowledgement(
    ends, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        blocked = _blocks(monkeypatch, world, "write")
        async with _busy(world, name), _worker(world) as (running, stop):
            await blocked.entered.wait()
            if ends == "stop":
                stop.set()
            elif ends == "cancel":
                running.cancel()
            await _become(world, first, TaskStatus.PENDING)
            if ends == "goes on":
                await asyncio.sleep(0.5)
                assert not running.done()
            else:
                done, _ = await asyncio.wait({running}, timeout=20)
                assert done
            assert (await world.task(first)).started_at is None
            blocked.through.set()

    world(scenario, backend)


@some_stores
def test_a_proof_that_comes_after_the_cancellation_still_puts_it_back(
    backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        blocked = _blocks(monkeypatch, world, "read")
        monkeypatch.setattr(ownership, "_OBSERVATION_TIMEOUT_SECONDS", 30)
        async with _busy(world, name), _worker(world) as (running, _):
            await blocked.entered.wait()
            running.cancel()
            await asyncio.sleep(0.1)
            assert not running.done()
            blocked.through.set()
            done, _ = await asyncio.wait({running}, timeout=20)
            assert done and running.cancelled()
            assert (await world.task(first)).status is TaskStatus.PENDING

    world(scenario, backend)


@some_stores
@pytest.mark.parametrize("slow", ["write", "read"])
def test_a_dispatch_that_failed_before_its_admission_is_put_back(
    slow, backend, world, unique, monkeypatch
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        dispatch, failed = world.app._dispatch_queued, []

        async def fails_once(envelope):
            if not failed:
                failed.append(True)
                raise OSError("The store did not answer.")
            async for event in dispatch(envelope):
                yield event

        monkeypatch.setattr(world.app, "_dispatch_queued", fails_once)
        blocked = _blocks(monkeypatch, world, slow)
        async with _worker(world) as (running, _):
            await blocked.entered.wait()
            if slow == "write":
                await _become(world, first, TaskStatus.PENDING)
            await asyncio.sleep(0.3)
            assert not running.done()
            blocked.through.set()
            await _become(world, first, TaskStatus.COMPLETED)
        assert len(world.provider.answered) == 2

    world(scenario, backend)


@some_stores
def test_a_stopping_worker_starts_no_further_store_call(
    backend, world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        await world.app.dispatch(_dispatch_request(name, unique("first")))
        calls, through = [], asyncio.Event()

        async def fails_late(_self, _task):
            calls.append(True)
            await through.wait()
            raise OSError("The store did not answer.")

        monkeypatch.setattr(type(world.tasks), "_settle_task_group_execution", fails_late)
        async with _worker(world) as (running, stop):
            while "acknowledgement is slow" not in caplog.text:
                await asyncio.sleep(0.02)
            monkeypatch.setattr(ownership, "_OBSERVATION_TIMEOUT_SECONDS", 30)
            await asyncio.sleep(0.2)  # The next watch has begun.
            stop.set()
            through.set()
            done, _ = await asyncio.wait({running}, timeout=20)
            assert done and type(running.exception()) is TaskExecutionSettlementPending
        assert len(calls) == 1

    world(scenario, backend)


@some_stores
def test_a_claim_that_never_started_goes_back_to_the_queue(
    backend, world, unique, monkeypatch, caplog
) -> None:
    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))

        async def fails(_self, *_args, **_options):
            raise OSError("The store did not answer.")

        with monkeypatch.context() as broken:
            broken.setattr(type(world.tasks), "mark_claimed_task_execution_started", fails)
            async with _worker(world) as (running, _):
                done, _ = await asyncio.wait({running}, timeout=60)
                assert done and running.exception() is not None
        assert "goes back to the queue" in caplog.text
        left = await world.task(first)
        assert left.status is TaskStatus.CLAIMED and left.started_at is None
        world.tasks._ownership_clock = lambda: datetime.now(UTC) + timedelta(seconds=LEASE)
        async with _worker(world, worker_id="another"):
            await _become(world, first, TaskStatus.COMPLETED)
        assert len(world.provider.answered) == 2

    world(scenario, backend)


def _cells():
    """Admission, confirmation, which wait, and what comes from outside meanwhile."""

    for outside in ("nothing", "stop", "cancel", "operator", "lost"):
        yield "unknown", "none", "proof", outside
        for admission in ("refused", "admitted"):
            for confirmation in ("done", "slow", "failed"):
                for wait in ("proof", "confirmation"):
                    yield admission, confirmation, wait, outside


@some_stores
@pytest.mark.parametrize(("admission", "confirmation", "wait", "outside"), _cells())
def test_every_dispatch_ends_or_can_be_ended(
    admission, confirmation, wait, outside, backend, world, unique, monkeypatch, caplog
) -> None:
    """The confirmation never decides what becomes of the task."""

    async def scenario(world):
        name = unique("session")
        await world.run(name, "hello")
        first = await world.app.dispatch(_dispatch_request(name, unique("first")))
        dispatch, dispatched = world.app._dispatch_queued, []

        async def fails_once(envelope):
            dispatched.append(True)
            if len(dispatched) == 1 and admission != "admitted":
                raise OSError("The store did not answer.")
            async for event in dispatch(envelope):
                yield event
            if len(dispatched) == 1:
                raise OSError("The store did not answer.")

        monkeypatch.setattr(world.app, "_dispatch_queued", fails_once)
        proof = _Blocked(monkeypatch, world.app, "_queued_dispatch_settlement_state", call=2)
        confirm, stores = asyncio.Event(), type(world.tasks)
        settle = stores._settle_task_group_execution

        async def confirms(store, task):
            if len(dispatched) == 1:
                if wait == "confirmation" or confirmation == "slow":
                    await confirm.wait()
                if confirmation == "failed":
                    raise OSError("The store did not answer.")
            await settle(store, task)

        monkeypatch.setattr(stores, "_settle_task_group_execution", confirms)
        noticed, beat, watching = asyncio.Event(), stores.heartbeat, []

        async def beats(store, *args, **options):
            after = bool(watching)
            try:
                return await beat(store, *args, **options)
            finally:
                if after:
                    noticed.set()

        monkeypatch.setattr(stores, "heartbeat", beats)
        if wait == "confirmation":
            proof.through.set()
        settled = {
            "refused": {TaskStatus.PENDING, TaskStatus.COMPLETED},
            "admitted": {TaskStatus.COMPLETED},
            "unknown": {TaskStatus.CLAIMED},
        }[admission]

        async def becomes(statuses):
            async with asyncio.timeout(60):
                while (task := await world.task(first)).status not in statuses:
                    await asyncio.sleep(0.02)
            return task

        async with _worker(world) as (running, stop):
            await proof.entered.wait()
            while "acknowledgement is slow" not in caplog.text:
                await asyncio.sleep(0.02)
            if wait == "confirmation":
                await becomes(settled)
            elif admission != "unknown":
                # The answer below comes within the watch that is running then.
                watch = 5 if outside in {"operator", "lost"} else 3
                monkeypatch.setattr(ownership, "_OBSERVATION_TIMEOUT_SECONDS", watch)
                await asyncio.sleep(0.2)
            assert not running.done()
            if outside == "stop":
                stop.set()
            elif outside == "cancel":
                running.cancel()
            elif outside == "operator":
                with contextlib.suppress(TaskTerminalizationConflict, ValueError):
                    await world.tasks.cancel_task(first.metadata["queue_task_id"])
            elif outside == "lost":
                world.tasks._ownership_clock = later
                await world.tasks.reclaim_expired()
            elif admission == "unknown":
                monkeypatch.setattr(ownership, "monotonic", lambda: monotonic() + LEASE)
            if outside in {"operator", "lost"} and wait == "proof":
                watching.append(True)
                await noticed.wait()  # The worker knows before the proof comes.
            await asyncio.sleep(0.1)
            if admission != "unknown":
                proof.through.set()
            if wait == "confirmation" and confirmation != "slow":
                confirm.set()
            if outside in {"operator", "lost"} and (
                wait == "proof" or (outside == "operator" and admission == "refused")
            ):
                settled = {TaskStatus.CANCELLED}
            elif outside == "cancel" and wait == "proof" and admission == "admitted":
                settled = {TaskStatus.CLAIMED}
            if TaskStatus.CLAIMED in settled or outside in {"stop", "cancel"}:
                done, _ = await asyncio.wait({running}, timeout=60)
                assert done
            left = await becomes(settled)
            told = f"dispatch task {left.id} stays claimed" in caplog.text
            assert told == (left.status is TaskStatus.CLAIMED)
            proof.through.set()
            confirm.set()
            stop.set()
            await asyncio.wait({running}, timeout=60)
        # Another worker, a lease later: what was put back runs, what nobody could settle is
        # fenced and listed, and nothing runs a second time.
        world.tasks._ownership_clock = later
        async with _worker(world, worker_id="another"):
            if left.status is TaskStatus.CLAIMED:
                async with asyncio.timeout(60):
                    while not has_cancellation_fence(await world.task(first)):
                        await asyncio.sleep(0.02)
                assert is_fenced_after_worker_loss(await world.task(first), later())
            else:
                await becomes({left.status} - {TaskStatus.PENDING} or {TaskStatus.COMPLETED})
        ran = admission == "admitted" or (await world.task(first)).status is TaskStatus.COMPLETED
        assert len(world.provider.answered) == 1 + ran

    def later():
        return datetime.now(UTC) + timedelta(seconds=LEASE)

    world(scenario, backend)
