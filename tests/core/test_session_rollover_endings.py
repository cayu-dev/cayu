# ruff: noqa: F401, F811 (`world` is a fixture)
"""Which endings a successor may follow, and that a further attempt never follows them too.

The endings are those of ``test_run_once_attempt_states``.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
from tests.core.interruption_cascade_support import checkpoint_after_the_cascade
from tests.core.test_run_once_attempt_states import (
    BACKENDS,
    STATES,
    _abandoned_with_an_unknown_call,
    _failed,
    _reached_a_limit,
    world,
)
from tests.core.test_run_once_own_endings import _Metered
from tests.core.test_session_rollover import _SummaryCompactor

from cayu import Message, ResumeRequest, SessionStatus
from cayu.budgets import BudgetLimit, BudgetPolicy, ModelPrice, PriceBook
from cayu.context.base import CheckpointCompactionContextPolicy
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.sessions import (
    ForkSessionRequest,
    SessionClosedConflict,
    run_once_attempt_id,
    run_to_completion,
)
from cayu.sessions._abandonment_checkpoint import (
    ABANDONED_SESSION_CHECKPOINT_KEY as KEY,
)
from cayu.sessions._abandonment_checkpoint import (
    NEXT_SESSION_FIELD,
    next_session_of,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.rollover import SuccessorContextTooLarge
from cayu.tasks import InMemoryTaskStore, TaskCreate

SEED = "Two of five are written. Next: the third."
# What a refusal says of each ending that something may still continue.
REFUSALS = {
    "running": "running",
    "waits for an approval": "waits for an approval",
    "waits for an answer": "waits for a person's answer",
    "waits for a wake": "sleep|asleep|wake",
    "waits for a child session": "child session",
    "cancelled in an external call": "tool round",
    "its external call broke": "tool round",
    "failed, result without effect not stored": "tool round",
    "failed, idempotent result not stored": "tool round",
    "failed, external result not published": "tool round",
    "failed, external call unknown": "tool round",
    "stopped in an external call": "tool round",
}
FOLLOWED = {
    "completed",
    "failed",
    "its caller was cancelled",
    "its app was closed",
    "its task was cancelled",
    # Their results are on record as cancelled, and the effects as repeatable.
    "cancelled in a call without effect",
    "cancelled in an idempotent call",
    "reached a limit",
    "closed while waiting",
    "closed after it was cancelled",
    "abandoned with an unknown call",
    "stopped in a model call",
}
# A live owner still writes one; the other's own ending is still owed.
NOT_SETTLED = {"completed, its owner still publishing", "closed, its event never published"}


def _policy(**options) -> CheckpointCompactionContextPolicy:
    options = options or {"max_user_turns": 1, "compact_after_messages": 3}
    return CheckpointCompactionContextPolicy(compactor=_SummaryCompactor(), **options)


async def _roll_over(world, name="next", seed=SEED, **options):
    return await world.app.roll_over_session(
        world.name, successor_session_id=f"{world.name}-{name}", seed=seed, **options
    )


async def _go_on(world, session_id) -> None:
    messages = [Message.text("user", "Go on.")]
    async for _ in world.app.resume(ResumeRequest(session_id=session_id, messages=messages)):
        pass
    assert (await world.store.load(session_id)).status is SessionStatus.COMPLETED


async def _seen(world, session_id) -> str:
    checkpoint = await world.store.load_checkpoint(session_id)
    return checkpoint["context_compaction"]["summary"]


def test_every_ending_has_a_decision() -> None:
    assert {name for name, *_ in STATES} == set(REFUSALS) | FOLLOWED | NOT_SETTLED


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "arrange"),
    [pytest.param(name, arrange, id=name) for name, arrange, _ in STATES if name in FOLLOWED],
)
def test_a_successor_follows_a_session_with_nothing_open(name, arrange, backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await arrange(world)
        store = world.store
        # A stop's cascade changes the source until it is done.
        settled = await checkpoint_after_the_cascade(store, world.name)
        source = await store.load(world.name), settled
        rollover = await _roll_over(world)
        # The source is as it was, except that its record names the successor, and the same
        # call finds the same one.
        after = await store.load(world.name), await store.load_checkpoint(world.name)
        kept, record = dict(source[1] or {}), dict(after[1]).pop(KEY, None)
        if name == "completed":
            assert after[1] == kept
        else:
            assert next_session_of(record) == rollover.successor_session_id
            named = kept.pop(KEY, None)
            assert {key: value for key, value in after[1].items() if key != KEY} == kept
            if named is not None:
                assert record == {**named, NEXT_SESSION_FIELD: rollover.successor_session_id}
        assert after[0].model_dump(exclude={"last_activity_at"}) == source[0].model_dump(
            exclude={"last_activity_at"}
        )
        assert await _roll_over(world) == rollover
        await _go_on(world, rollover.successor_session_id)
        assert await _roll_over(world) == rollover

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("name", "arrange"),
    [pytest.param(name, arrange, id=name) for name, arrange, _ in STATES if name in REFUSALS],
)
def test_no_successor_follows_a_session_somebody_may_continue(name, arrange, backend, world):
    async def scenario(world):
        world.context_policy = _policy()
        await arrange(world)
        for seed in (SEED, None):  # Also without a summary, the reason is what is open.
            with pytest.raises((ValueError, RuntimeError), match=REFUSALS[name]):
                await _roll_over(world, seed=seed)
        assert await world.store.load(f"{world.name}-next") is None

    world(scenario, backend)


def test_calls_nobody_knows_the_outcome_of_are_named(world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await _abandoned_with_an_unknown_call(world)
        rollover = await _roll_over(world)
        [call] = rollover.unknown_tool_calls
        assert (call.session_id, call.tool_name) == (world.name, "post")
        seen = await _seen(world, rollover.successor_session_id)
        assert f"- post ({call.tool_call_id})" in seen and seen.endswith(SEED)
        assert "Check before repeating one" in seen

    world(scenario, "memory")


def test_a_closed_source_is_never_compacted_for_a_seed_that_does_not_fit(world) -> None:
    async def scenario(world):
        world.context_policy = _policy(
            compact_after_estimated_context_tokens=200, max_recent_context_tokens=1
        )
        await _abandoned_with_an_unknown_call(world)
        with pytest.raises(SuccessorContextTooLarge, match="can't shorten a seed"):
            await _roll_over(world, seed="word " * 900)

    world(scenario, "memory")


def test_a_session_below_the_source_counts_and_a_fork_of_it_does_not(world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await _failed(world)
        # It waits to start, and is still a fork.
        fork = ForkSessionRequest(source_session_id=world.name, session_id=f"{world.name}-fork")
        async for _ in world.app.fork_session(fork):
            pass
        source, world.name = world.name, f"{world.name}-below"
        world.build("post")
        world.post.blocks = True
        request = world.request(parent_session_id=source)
        running = asyncio.create_task(run_to_completion(world.app, request))
        await world.post.started.wait()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        below, world.name = world.name, source
        with pytest.raises(ValueError, match=f"a session below it, '{below}'"):
            await _roll_over(world)
        await world.app.abandon_session(below)
        rollover = await _roll_over(world)
        assert [call.session_id for call in rollover.unknown_tool_calls] == [below]
        assert "- post (" in await _seen(world, rollover.successor_session_id)

    world(scenario, "memory")


def test_an_open_task_of_the_source_does_not_hold_it(world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await _failed(world)
        tasks = InMemoryTaskStore()
        world.build(task_store=tasks)
        await tasks.create_task(TaskCreate(type="job", session_id=world.name))
        await _roll_over(world)

    world(scenario, "memory")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("arrange", [_failed, _reached_a_limit])
def test_a_session_that_was_rolled_over_gets_no_further_attempt(arrange, backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await arrange(world)
        rollover = await _roll_over(world)
        for _ in range(2):  # Before and after the successor has done the work.
            calls = world.model.calls
            outcome = await world.ask()
            assert (outcome.session_id, outcome.ok) == (world.name, False)
            assert world.model.calls == calls
            await _go_on(world, rollover.successor_session_id)
        assert await world.store.load(run_once_attempt_id(world.name, 2)) is None

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_session_followed_by_another_attempt_gets_no_successor(backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await _failed(world)
        second = run_once_attempt_id(world.name, 2)
        assert (await world.ask()).session_id == second
        with pytest.raises(SessionClosedConflict, match=second):
            await _roll_over(world)
        assert await world.store.load(f"{world.name}-next") is None

    world(scenario, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("first", ["successor", "attempt"])
def test_the_first_write_wins_when_both_saw_the_session_free(first, backend, world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await _failed(world)
        store, second = world.store, run_once_attempt_id(world.name, 2)
        successor = f"{world.name}-next"
        if first == "successor":
            close = store.close_ended_session

            async def close_too_late(session_id, **options):
                store.close_ended_session = close
                await _roll_over(world)
                return await close(session_id, **options)

            store.close_ended_session = close_too_late
            assert (await world.ask()).session_id == world.name
        else:
            create = store.create_profiled_fork

            async def create_too_late(**options):
                store.create_profiled_fork = create
                assert (await world.ask()).session_id == second
                return await create(**options)

            store.create_profiled_fork = create_too_late
            with pytest.raises(SessionClosedConflict, match=second):
                await _roll_over(world)
        there = [await store.load(name) is not None for name in (successor, second)]
        assert there == [first == "successor", first == "attempt"]

    world(scenario, backend)


def test_a_source_that_starts_to_wait_while_it_is_rolled_over_gets_no_successor(world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        await _failed(world)
        create = world.store.create_profiled_fork

        async def create_after_a_change(**options):
            def add(_session, checkpoint):
                return {**(checkpoint or {}), "pending_wake": {"added": True}}

            await world.store.transform_checkpoint(world.name, add)
            return await create(**options)

        world.store.create_profiled_fork = create_after_a_change
        with pytest.raises((SessionRunFenced, RuntimeError), match="asleep|changed while"):
            await _roll_over(world)
        assert await world.store.load(f"{world.name}-next") is None

    world(scenario, "memory")


def test_a_used_up_budget_holds_the_successor_and_not_the_rollover(world) -> None:
    price = ModelPrice.fixed(
        provider_name="scripted",
        model="scripted-model",
        match="exact",
        input_per_million=Decimal(1),
        output_per_million=Decimal(1),
    )
    prices = PriceBook(price_book_version="test", prices=(price,))
    cap = BudgetLimit.usd("0.4", scope="app", pricing=prices)

    async def scenario(world):
        world.context_policy = _policy()
        # One call costs 0.5, so the call after the tool's is refused.
        world.build("post", script=_Metered, budget_policy=BudgetPolicy(limits=(cap,)))
        await world.ask(attempts=1)
        assert (await world.store.load(world.name)).status is SessionStatus.INTERRUPTED
        successor = (await _roll_over(world)).successor_session_id
        messages = [Message.text("user", "Go on.")]
        async for _ in world.app.resume(ResumeRequest(session_id=successor, messages=messages)):
            pass
        assert (await world.store.load(successor)).status is SessionStatus.INTERRUPTED
        assert world.model.calls == 1

    world(scenario, "memory")


def test_a_source_past_its_deadline_gets_no_successor(world) -> None:
    async def scenario(world):
        world.context_policy = _policy()
        world.build("block")
        await world.ask(attempts=1, execution_deadline=ExecutionDeadline.after(3))
        assert world.model.calls == 1
        with pytest.raises(ExecutionDeadlineExceeded):
            await _roll_over(world)
        assert await world.store.load(f"{world.name}-next") is None

    world(scenario, "memory")


def test_a_stop_that_owes_its_files_is_followed_only_once_they_are_back(tmp_path) -> None:
    from tests.core.test_closed_turn_stop_recovery import _another_process, _copied_back
    from tests.core.test_recorded_stop_recovery import _recover
    from tests.core.test_stop_during_copy_back import _lost, _place

    async def scenario() -> None:
        world, session_id = await _lost(
            tmp_path, left="completed", kind="static", sync_back="always"
        )
        with _another_process():
            app, _ = world.app(_place(tmp_path, "always"))
            world.context_policy = _policy()
            rolling, _ = world.app(_place(tmp_path, "always"))

            async def follow():
                return await rolling.roll_over_session(
                    session_id, successor_session_id="next", seed=SEED
                )

            with pytest.raises(ValueError, match="roll"):
                await follow()
            assert not _copied_back(tmp_path)
            await _recover(app, session_id)
            assert _copied_back(tmp_path)
            await follow()
            record = (await world.sessions.load_checkpoint(session_id))[KEY]
            assert next_session_of(record) == "next"
            # Another recovery finds nothing to do, and the session stays decided.
            await _recover(app, session_id)
            assert (await world.sessions.load_checkpoint(session_id))[KEY] == record
            await rolling.aclose()
            await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))
