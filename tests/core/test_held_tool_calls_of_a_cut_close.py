"""A close or a stop whose process is lost right after it took a round out of its conversation.

Another worker was creating the proposal of a held call of that round, and goes on. Whoever
finishes the close or the stop sees to it that nobody can approve the call afterwards.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, nullcontext, suppress
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest
from tests.core import test_held_tool_calls
from tests.core.session_store_conformance.support import (
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_held_tool_call_stops import (
    MAIL_A,
    _can_be_approved,
    _creators_are_done,
    _hold_the_creator,
    _lose_the_stop,
    _processes,
    _recover,
    _stop,
)
from tests.core.test_held_tool_calls import (
    PerTool,
    ReadPage,
    _decide,
    calls,
    make_app,
    proposals,
    results,
    say,
    turn,
)
from tests.core.test_held_tool_calls_continued import _TeamA
from tests.core.test_stop_during_child_wait import _abandon

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.resource_access import admit_access
from cayu.runtime import _approval_publication
from cayu.runtime._held_tool_call_stop import TakenRounds
from cayu.runtime._held_tool_calls import HeldToolCalls
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._session_abandonment import SessionAbandonment
from cayu.runtime._tool_round_recovery import UnsafeToolRoundContinuationError
from cayu.sessions import (
    SessionClosedConflict,
    SessionStatus,
    SessionStatusConflict,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.execution import _ExecutionOwner
from cayu.sessions.idempotent_runs import run_once
from cayu.sessions.recovery import SessionExecutionInProgress
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicyDecision

__all__ = ["conformance_postgres_dsn", "session_store_case"]
pytestmark = pytest.mark.store_semantics

ENDS = ("close", "stop", "stop of a sleep")
FINISHED = [(ends, how) for ends in ENDS for how in ("recovery", "sweep")]


def _lose_it_before_it_marks(patch) -> asyncio.Event:
    reached = asyncio.Event()

    async def lost(self, *args):
        patch.undo()
        reached.set()
        await asyncio.Event().wait()

    patch.setattr(TakenRounds, "withdraw", lost)
    return reached


async def _finish(app, how: str) -> None:
    if how == "the same again":
        await app.close_session("talk", reason="No longer needed.")
    elif how == "recovery":
        await _recover(app)
    else:
        await app.recover_abandoned_sessions(inactive_for_seconds=0)


async def _assert_only_one_that_waited_is_offered(run, step: str) -> None:
    offered = [
        name for name in await proposals(run.other) if await _can_be_approved(run.other, name)
    ]
    # One that waited before the round was taken still does.
    assert len(offered) == (step == "waits") and run.mail.calls == []
    assert "held_tool_calls_taken" not in await run.other.session_store.load_checkpoint("talk")


@pytest.mark.parametrize("goes_on", ["before", "after"])
@pytest.mark.parametrize(("ends", "finisher"), [*FINISHED, ("close", "the same again")])
def test_nobody_can_approve_a_call_of_a_round_that_a_lost_process_took(
    session_store_case, ends, finisher, goes_on, monkeypatch
) -> None:
    """Its worker had read that the conversation still asks, and had only to store the approval."""

    asyncio.run(_cut_short(session_store_case, ends, finisher, "opens", goes_on, monkeypatch))


@pytest.mark.parametrize("step", ["no session", "session", "asks", "waits"])
@pytest.mark.parametrize("ends", ENDS)
def test_however_far_the_proposal_was_when_a_lost_process_took_its_round(
    ends, step, tmp_path, monkeypatch
) -> None:
    case = ("memory", tmp_path, None)
    asyncio.run(_cut_short(case, ends, "recovery", step, "before", monkeypatch))


async def _cut_short(case, ends: str, finisher: str, step: str, goes_on: str, monkeypatch) -> None:
    round_ = "beside-sleep" if ends == "stop of a sleep" else "beside-pause"
    async with _processes(case, round_) as run:
        with monkeypatch.context() as creating:
            reached, go_on = _hold_the_creator(creating, step)
            talking = asyncio.create_task(turn(run.app))
            await asyncio.wait_for(reached.wait(), 30)
            await _recover(run.other)
            with monkeypatch.context() as patch:
                lost = _lose_it_before_it_marks(patch)
                ending = asyncio.create_task(
                    run.other.close_session("talk", reason="No longer needed.")
                    if ends == "close"
                    else _stop(run.other)
                )
                await asyncio.wait_for(lost.wait(), 30)
                await _abandon(ending)
            if goes_on == "after":
                await _finish(run.other, finisher)
            go_on.set()
            await _creators_are_done(run.app)
            await _abandon(talking)
        if goes_on == "before":
            await _finish(run.other, finisher)
        assert (await run.other.session_store.load("talk")).status in {
            SessionStatus.FAILED,
            SessionStatus.INTERRUPTED,
        }
        assert await results(run.other) == []
        await _assert_only_one_that_waited_is_offered(run, step)


@pytest.mark.parametrize("step", ["no session", "session", "asks", "opens", "waits"])
def test_the_worker_that_creates_the_proposal_finishes_the_stop_itself(
    step, tmp_path, monkeypatch
) -> None:
    """Whoever stopped the conversation is lost, and its own run, which goes on, sees the stop."""

    async def scenario() -> None:
        async with _processes(("memory", tmp_path, None), "beside-sleep") as run:
            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, step)
                talking = asyncio.create_task(turn(run.app))
                await asyncio.wait_for(reached.wait(), 30)
                with monkeypatch.context() as patch:
                    lost = _lose_it_before_it_marks(patch)
                    ending = asyncio.create_task(_stop(run.other))
                    await asyncio.wait_for(lost.wait(), 30)
                    await _abandon(ending)
                go_on.set()
                await _creators_are_done(run.app)
                await asyncio.wait_for(asyncio.gather(talking, return_exceptions=True), 60)
            stopped = await run.other.session_store.load("talk")
            if stopped.status is not SessionStatus.INTERRUPTED:
                await _recover(run.other)
            await _assert_only_one_that_waited_is_offered(run, step)

    asyncio.run(scenario())


class _Agreeing:
    """The worker stored the approval and let its run go, and waits before its write."""

    def __init__(self, patch) -> None:
        self.reached, self.go = asyncio.Event(), asyncio.Event()
        agree = HeldToolCalls._agree

        async def later(held_calls, conversation_id, session_id) -> None:
            self.reached.set()
            await self.go.wait()
            await agree(held_calls, conversation_id, session_id)

        patch.setattr(HeldToolCalls, "_agree", later)


async def _end(app, ends: str) -> None:
    if ends == "close":
        await app.close_session("talk", reason="No longer needed.")
    else:
        await _stop(app)


async def _offered(run) -> list[str]:
    return [name for name in await proposals(run.other) if await _can_be_approved(run.other, name)]


@asynccontextmanager
async def _about_to_ask(run, monkeypatch):
    """The conversation waits for another person, and its held call has the approval to store."""

    with monkeypatch.context() as patch:
        agreeing = _Agreeing(patch)
        with monkeypatch.context() as creating:
            reached, go_on = _hold_the_creator(creating, "opens")
            talking = asyncio.create_task(turn(run.app))
            await asyncio.wait_for(reached.wait(), 30)
            await _recover(run.other)
            yield agreeing, go_on
            await _abandon(talking)


async def _lose_the_stop_before_it_marks(run, monkeypatch) -> None:
    with monkeypatch.context() as patch:
        lost = _lose_it_before_it_marks(patch)
        stopping = asyncio.create_task(_stop(run.other))
        await asyncio.wait_for(lost.wait(), 30)
        await _abandon(stopping)


def _come_to_wait_after_the_look(patch, agreeing, go_on, *, recorded: bool, run) -> None:
    """The approval is stored after the stop looked, and before the write that takes the round."""

    look = TakenRounds.look

    async def looked(self):
        found = await look(self)
        go_on.set()
        await asyncio.wait_for(agreeing.reached.wait(), 30)
        if recorded:
            agreeing.go.set()
            await _creators_are_done(run.app)
        return found

    patch.setattr(TakenRounds, "look", looked)


def _still_ends_its_run(patch) -> None:
    async def still_runs(*_args, **_kwargs) -> None:
        raise SessionStatusConflict("Its run hasn't let go.")

    patch.setattr(SessionAbandonment, "close_unanswered", still_runs)


async def _lose_the_worker(run) -> None:
    for creator in list(run.app._tool_invocation.held_calls._settling.values()):
        await _abandon(creator)


async def _only_a_pass_is_left(run, monkeypatch, go_on, finish) -> None:
    """``finish`` can't withdraw the call while its worker ends its run, and that one is lost then."""

    with monkeypatch.context() as patch:
        agreeing = _Agreeing(patch)
        go_on.set()
        await asyncio.wait_for(agreeing.reached.wait(), 30)
        _still_ends_its_run(patch)
        await finish()
        await _lose_the_worker(run)
    assert len(await _offered(run)) == 1
    assert "held_tool_calls_taken" in await run.other.session_store.load_checkpoint("talk")
    await run.other.reconcile_orphaned_sessions(inactive_for_seconds=0)
    await _assert_only_one_that_waited_is_offered(run, "opens")


@pytest.mark.parametrize(
    "ends, then",
    [
        *((ends, then) for ends in ("close", "stop") for then in ("worker", "orphans", "recovery")),
        ("close", "the same again"),
        ("close", "sweep"),
        ("stop", "next turn"),
    ],
)
def test_a_stop_need_not_wait_for_a_worker_that_still_ends_its_run(
    session_store_case, ends, then, monkeypatch
) -> None:
    """The worker withdraws the call itself. If it is lost too, whoever comes next does."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            store = run.other.session_store
            async with _about_to_ask(run, monkeypatch) as (agreeing, go_on):
                with monkeypatch.context() as patch:
                    _still_ends_its_run(patch)
                    _come_to_wait_after_the_look(patch, agreeing, go_on, recorded=False, run=run)
                    await _end(run.other, ends)
                assert len(await _offered(run)) == 1
                assert "held_tool_calls_taken" in await store.load_checkpoint("talk")
                if then == "worker":
                    agreeing.go.set()
                    await _creators_are_done(run.app)
                else:
                    await _lose_the_worker(run)
                if then == "orphans":
                    await run.other.reconcile_orphaned_sessions(inactive_for_seconds=0)
                elif then == "next turn":
                    await turn(run.other, "Go on.")
                elif then != "worker":
                    await _finish(run.other, then)
            await _assert_only_one_that_waited_is_offered(run, "opens")

    asyncio.run(scenario())


def test_no_turn_starts_before_the_call_is_withdrawn(session_store_case, monkeypatch) -> None:
    """A sweep wouldn't find the call of a conversation that the turn completed."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            store = run.other.session_store
            async with _about_to_ask(run, monkeypatch) as (agreeing, go_on):
                waited = (await store.load_checkpoint("talk"))["pending_tool_approval"]
                with monkeypatch.context() as patch:
                    _still_ends_its_run(patch)
                    _come_to_wait_after_the_look(patch, agreeing, go_on, recorded=False, run=run)
                    await _stop(run.other)
                    before = await store.load_transcript("talk")
                    with pytest.raises(SessionStatusConflict, match="try again in a moment"):
                        await turn(run.other, "Go on.")
                    assert (await store.load("talk")).status is SessionStatus.INTERRUPTED
                    assert await store.load_transcript("talk") == before
                    assert "held_tool_calls_taken" in await store.load_checkpoint("talk")
                    # The approval that the stop ended doesn't continue it either.
                    late = ToolApprovalRequest(
                        session_id="talk",
                        decision=ToolApprovalDecision.APPROVE,
                        **{
                            key: waited[key]
                            for key in ("approval_id", "tool_round_id", "tool_call_id")
                        },
                    )
                    with pytest.raises(Exception):
                        assert [event async for event in run.other.resolve_tool_approval(late)]
                    assert (await store.load("talk")).status is SessionStatus.INTERRUPTED
                agreeing.go.set()
                await _creators_are_done(run.app)
                await turn(run.other, "Go on.")
                assert (await store.load("talk")).status is SessionStatus.COMPLETED
            await _assert_only_one_that_waited_is_offered(run, "opens")

    asyncio.run(scenario())


def test_a_turn_does_not_wait_for_a_worker_that_is_known_to_be_lost(tmp_path, monkeypatch) -> None:
    """The proposal's own run has not let go, and its execution lease has run out."""

    async def scenario() -> None:
        async with _processes(("sqlite", tmp_path, None), "beside-pause") as run:
            store = run.other.session_store
            stored, never = asyncio.Event(), asyncio.Event()
            publish = _approval_publication.publish_approval_with_exact_replay

            async def lost_after_it(prepared, **kwargs):
                published = await publish(prepared, **kwargs)
                if prepared.session_id != "talk":
                    stored.set()
                    await never.wait()
                return published

            monkeypatch.setattr(
                _approval_publication, "publish_approval_with_exact_replay", lost_after_it
            )
            async with _about_to_ask(run, monkeypatch) as (_, go_on):
                look = TakenRounds.look

                async def looked(self):
                    found = await look(self)
                    go_on.set()
                    await asyncio.wait_for(stored.wait(), 30)
                    return found

                with monkeypatch.context() as patch:
                    patch.setattr(TakenRounds, "look", looked)
                    await _stop(run.other)
                [name] = await proposals(run.other)
                assert await _can_be_approved(run.other, name)
                with pytest.raises(SessionStatusConflict, match="try again in a moment"):
                    await turn(run.other, "Go on.")
                await _its_lease_runs_out(store, name)
                await turn(run.other, "Go on.")
                assert (await store.load("talk")).status is SessionStatus.COMPLETED
                await _assert_only_one_that_waited_is_offered(run, "opens")
                never.set()

    asyncio.run(scenario())


async def _its_lease_runs_out(store, session_id: str) -> None:
    def lapse(connection):
        select = "SELECT owner_json FROM cayu_session_execution_owners WHERE session_id = ?"
        ((stored,),) = connection.execute(select, (session_id,)).fetchall()
        owner = _ExecutionOwner.model_validate_json(stored).model_copy(
            update={
                "owner_id": "another-host",
                "process_identity": None,
                "lease_expires_at": datetime.now(UTC) - timedelta(seconds=1),
            }
        )
        connection.execute(
            "UPDATE cayu_session_execution_owners SET owner_json = ? WHERE session_id = ?",
            (owner.model_dump_json(), session_id),
        )
        connection.commit()

    await store._run_write(lapse)


@pytest.mark.parametrize("finisher", ["recovery", "the run itself"])
def test_a_pass_finds_what_the_end_of_a_stop_could_not_withdraw(
    session_store_case, finisher, monkeypatch
) -> None:
    async def scenario() -> None:
        shape = "beside-pause" if finisher == "recovery" else "beside-sleep"
        async with _processes(session_store_case, shape) as run:
            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, "opens")
                talking = asyncio.create_task(turn(run.app))
                await asyncio.wait_for(reached.wait(), 30)
                if finisher == "recovery":
                    await _recover(run.other)
                await _lose_the_stop_before_it_marks(run, monkeypatch)

                async def finish() -> None:
                    if finisher == "recovery":
                        await _recover(run.other)
                        return
                    # It waits for the worker that asks, which is a task of its own.
                    await _lose_the_worker(run)
                    await asyncio.wait_for(asyncio.gather(talking, return_exceptions=True), 60)
                    if (
                        await run.other.session_store.load("talk")
                    ).status is not SessionStatus.INTERRUPTED:
                        await _recover(run.other)

                await _only_a_pass_is_left(run, monkeypatch, go_on, finish)
                await _abandon(talking)

    asyncio.run(scenario())


@pytest.mark.parametrize("how", ["recorded", "lost before"])
@pytest.mark.parametrize("ends", ["close", "stop"])
def test_a_call_that_waited_before_goes_on_waiting(
    session_store_case, ends, how, monkeypatch
) -> None:
    """Its worker recorded it after the stop looked, or was lost before it could."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            async with _about_to_ask(run, monkeypatch) as (agreeing, go_on):
                with monkeypatch.context() as patch:
                    if how == "recorded":
                        _come_to_wait_after_the_look(patch, agreeing, go_on, recorded=True, run=run)
                    else:
                        go_on.set()
                        await asyncio.wait_for(agreeing.reached.wait(), 30)
                        await _lose_the_worker(run)
                    await _end(run.other, ends)
            await _assert_only_one_that_waited_is_offered(run, "waits")
            checkpoint = await run.other.session_store.load_checkpoint("talk")
            assert "held_tool_calls_waiting" not in checkpoint

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", [ToolApprovalDecision.APPROVE, ToolApprovalDecision.DENY])
@pytest.mark.parametrize("taken", [False, True], ids=["open", "taken"])
def test_a_person_may_answer_before_the_worker_records_the_call(
    session_store_case, taken, decision, monkeypatch
) -> None:
    """It is neither recorded as waiting then, nor withdrawn."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            async with _about_to_ask(run, monkeypatch) as (agreeing, go_on):
                if taken:
                    await _lose_the_stop_before_it_marks(run, monkeypatch)
                go_on.set()
                await asyncio.wait_for(agreeing.reached.wait(), 30)
                [name] = await proposals(run.other)
                await _decide(run.other, name, decision)
                agreeing.go.set()
                await _creators_are_done(run.app)
                checkpoint = await run.other.session_store.load_checkpoint("talk")
                assert not {"held_tool_calls_waiting", "held_tool_calls_taken"} & set(checkpoint)
            assert len(run.mail.calls) == (decision is ToolApprovalDecision.APPROVE)
            assert (await run.other.read_tool_call_proposal(name)).decided_at is not None

    asyncio.run(scenario())


def test_the_record_of_a_waiting_call_goes_with_its_round(session_store_case) -> None:
    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            await turn(run.app)
            [name] = await proposals(run.app)
            store = run.app.session_store
            checkpoint = await store.load_checkpoint("talk")
            assert checkpoint["held_tool_calls_waiting"] == [name]
            await _decide(run.app, "talk", ToolApprovalDecision.DENY)
            assert "held_tool_calls_waiting" not in await store.load_checkpoint("talk")
            assert await _can_be_approved(run.app, name)

    asyncio.run(scenario())


def test_planning_a_recovery_withdraws_nothing(session_store_case, monkeypatch) -> None:
    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            store = run.other.session_store
            async with _about_to_ask(run, monkeypatch) as (agreeing, go_on):
                await _lose_the_stop_before_it_marks(run, monkeypatch)
                go_on.set()
                await asyncio.wait_for(agreeing.reached.wait(), 30)
                before = await store.load_checkpoint("talk")
                await run.other._incomplete_recovery.preflight_incomplete_session(
                    session=await store.load("talk"), inactive_for_seconds=None
                )
                assert len(await _offered(run)) == 1
                assert await store.load_checkpoint("talk") == before
                agreeing.go.set()
                await _creators_are_done(run.app)
            await _assert_only_one_that_waited_is_offered(run, "opens")

    asyncio.run(scenario())


async def _refused_only_after_its_check(run, monkeypatch, take, *, stop_first: bool = False):
    """The worker has only its approval left to store when ``take`` takes the round."""

    with monkeypatch.context() as creating:
        reached, go_on = _hold_the_creator(creating, "opens")
        talking = asyncio.create_task(turn(run.app))
        await asyncio.wait_for(reached.wait(), 30)
        if stop_first:
            with monkeypatch.context() as patch:
                lost = _lose_the_stop(patch, "lost before closing")
                stopping = asyncio.create_task(_stop(run.app))
                await asyncio.wait_for(lost.wait(), 30)
                await take(go_on)
                await _abandon(stopping)
        else:
            await _recover(run.other)
            await take(go_on)
        go_on.set()
        await _creators_are_done(run.app)
        await _abandon(talking)


@pytest.mark.parametrize("lost", [False, True], ids=["alive", "lost"])
def test_archiving_a_round_that_cannot_be_replayed_withdraws_its_held_calls(
    session_store_case, lost, monkeypatch
) -> None:
    async def scenario() -> None:
        async with _processes(session_store_case, "one") as run:

            async def archive(_go_on) -> None:
                async def cannot_replay(*_args, **_kwargs):
                    raise UnsafeToolRoundContinuationError("Its provider state is opaque.")
                    yield

                with monkeypatch.context() as patch:
                    patch.setattr(
                        PendingToolRoundRecovery, "recover_pending_tool_round", cannot_replay
                    )
                    if lost:
                        with monkeypatch.context() as losing:
                            reached = _lose_it_before_it_marks(losing)
                            archiving = asyncio.create_task(_recover(run.other))
                            await asyncio.wait_for(reached.wait(), 30)
                            await _abandon(archiving)
                        # As if the lease of the lost recovery had run out.
                        await run.other.session_store.transform_checkpoint(
                            "talk",
                            lambda _, current: {
                                key: value
                                for key, value in current.items()
                                if key != "incomplete_session_recovery_claim"
                            },
                        )
                    await _recover(run.other)

            await _refused_only_after_its_check(run, monkeypatch, archive, stop_first=True)
            checkpoint = await run.other.session_store.load_checkpoint("talk")
            assert "abandoned_unreplayable_tool_round" in checkpoint
            await _assert_only_one_that_waited_is_offered(run, "opens")

    asyncio.run(scenario())


@pytest.mark.parametrize("finisher", ["alive", "the same again", "sweep", "a pass"])
def test_a_denial_that_ends_the_session_withdraws_the_held_calls_beside_it(
    session_store_case, finisher, monkeypatch
) -> None:
    """The application changed since, so the denied round can't continue."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            policy = PerTool(
                send_mail=ToolPolicyDecision.HOLD, read_page=ToolPolicyDecision.REQUIRE_APPROVAL
            )
            changed, _ = make_app(
                [], [run.mail, ReadPage()], store=run.other.session_store, policy=policy
            )

            async def deny(go_on) -> None:
                pending = (await changed.session_store.load_checkpoint("talk"))[
                    "pending_tool_approval"
                ]
                request = ToolApprovalRequest(
                    session_id="talk",
                    decision=ToolApprovalDecision.DENY,
                    **{
                        key: pending[key]
                        for key in ("approval_id", "tool_round_id", "tool_call_id")
                    },
                )

                async def denied() -> None:
                    assert [event async for event in changed.resolve_tool_approval(request)]

                if finisher == "alive":
                    await denied()
                    return
                with monkeypatch.context() as patch:
                    lost = _lose_it_before_it_marks(patch)
                    denying = asyncio.create_task(denied())
                    await asyncio.wait_for(lost.wait(), 30)
                    await _abandon(denying)
                if finisher == "sweep":
                    await changed.reconcile_orphaned_sessions(inactive_for_seconds=0)
                elif finisher == "a pass":
                    await _only_a_pass_is_left(run, monkeypatch, go_on, denied)
                else:
                    await denied()

            await _refused_only_after_its_check(run, monkeypatch, deny)
            assert (await run.other.session_store.load("talk")).status is SessionStatus.FAILED
            await _assert_only_one_that_waited_is_offered(run, "opens")

    asyncio.run(scenario())


@pytest.mark.parametrize("finisher", ["alive", "the same again", "sweep", "a pass"])
def test_an_attempt_that_is_replaced_leaves_no_held_call_open(
    session_store_case, finisher, monkeypatch
) -> None:
    """``run_once`` closes an attempt that failed by itself and kept its round."""

    request = RunRequest(
        agent_name="mailer", session_id="talk", messages=[Message.text("user", "Write to a.")]
    )

    async def scenario() -> None:
        async with _processes(session_store_case, "one") as run:
            store = run.other.session_store
            with monkeypatch.context() as creating:
                go_on = await _fail_with_an_open_round(run, monkeypatch, creating, request)
                if finisher != "alive":
                    with monkeypatch.context() as patch:
                        lost = _hang_before(patch, HeldToolCalls, "withdraw_taken")
                        replacing = asyncio.create_task(run_once(run.other, request, attempts=2))
                        await asyncio.wait_for(lost.wait(), 30)
                        await _abandon(replacing)
                if finisher == "sweep":
                    await run.other.reconcile_orphaned_sessions(inactive_for_seconds=0)
                    assert await store.load("talk~attempt-2") is None
                else:

                    async def replace() -> None:
                        second = await run_once(run.other, request, attempts=2)
                        assert second.ok and second.session_id == "talk~attempt-2"

                    if finisher == "a pass":
                        await _only_a_pass_is_left(run, monkeypatch, go_on, replace)
                    else:
                        await replace()
                go_on.set()
                await _creators_are_done(run.app)
            checkpoint = await store.load_checkpoint("talk")
            assert checkpoint["abandoned_session"]["tool_round"]["tool_calls"]
            assert "held_tool_calls_taken" not in checkpoint["abandoned_session"]
            await _assert_only_one_that_waited_is_offered(run, "opens")

    asyncio.run(scenario())


async def _fail_with_an_open_round(run, monkeypatch, creating, request) -> asyncio.Event:
    """The conversation fails by itself while its held call has only the approval to store."""

    ask = HeldToolCalls._ask
    reached, go_on = _hold_the_creator(creating, "opens")

    async def breaks(self, *args, **kwargs):
        asking = asyncio.create_task(ask(self, *args, **kwargs))
        asking.add_done_callback(lambda done: done.cancelled() or done.exception())
        await reached.wait()
        raise RuntimeError("The store didn't answer.")

    with monkeypatch.context() as patch:
        patch.setattr(HeldToolCalls, "_ask", breaks)
        with suppress(RuntimeError):
            await run_once(run.app, request)
    store = run.other.session_store
    assert (await store.load("talk")).status is SessionStatus.FAILED
    assert "pending_tool_round" in await store.load_checkpoint("talk")
    return go_on


@pytest.mark.parametrize("status", [SessionStatus.INTERRUPTED, SessionStatus.FAILED])
def test_a_pass_finds_the_call_of_an_archived_round(
    session_store_case, status, monkeypatch
) -> None:
    """Nobody closed the conversation, so it has no record of a close."""

    async def cannot_replay(*_args, **_kwargs):
        raise UnsafeToolRoundContinuationError("Its provider state is opaque.")
        yield

    async def scenario() -> None:
        request = RunRequest(
            agent_name="mailer", session_id="talk", messages=[Message.text("user", "Write to a.")]
        )
        async with _processes(session_store_case, "one") as run:
            store = run.other.session_store
            with monkeypatch.context() as creating:
                go_on = await _fail_with_an_open_round(run, monkeypatch, creating, request)
                with monkeypatch.context() as patch:
                    patch.setattr(
                        PendingToolRoundRecovery, "recover_pending_tool_round", cannot_replay
                    )
                    lost = _lose_it_before_it_marks(patch)
                    archiving = asyncio.create_task(_recover(run.other))
                    await asyncio.wait_for(lost.wait(), 30)
                    await _abandon(archiving)
                # No recovery leaves it failed today, so that state is made here.
                await store.update_status("talk", status)
                assert "abandoned_session" not in await store.load_checkpoint("talk")

                async def nobody() -> None:
                    pass

                await _only_a_pass_is_left(run, monkeypatch, go_on, nobody)

    asyncio.run(scenario())


def _hang_before(patch, owner, name: str) -> asyncio.Event:
    reached = asyncio.Event()

    async def hanging(*_args, **_kwargs) -> None:
        patch.undo()
        reached.set()
        await asyncio.Event().wait()

    patch.setattr(owner, name, hanging)
    return reached


class _EndsAnother(Tool):
    spec = ToolSpec(name="end_talk", input_schema={"type": "object"})

    def __init__(self, ends: str) -> None:
        super().__init__()
        self.ends, self.app, self.refused = ends, None, None

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        try:
            if self.ends == "close":
                await self.app.close_session("talk", reason="No longer needed.")
            else:
                await _stop(self.app)
        except Exception as error:
            self.refused = error
            raise
        return ToolResult(content="Ended.")


@pytest.mark.parametrize("step", ["no session", "opens"])
@pytest.mark.parametrize(
    "ends, shape", [("stop", "one"), ("stop", "beside-pause"), ("close", "beside-pause")]
)
def test_a_tool_with_limited_access_cannot_end_half_of_a_conversation(
    session_store_case, ends, shape, step, monkeypatch
) -> None:
    """That needs an operator's access. It is refused before anything is written."""

    monkeypatch.setattr(
        test_held_tool_calls, "CayuApp", partial(CayuApp, resource_access_policy=_TeamA())
    )

    async def scenario() -> None:
        async with _processes(session_store_case, shape) as run:
            tool = _EndsAnother(ends)
            tool.app = run.other
            run.other.register_provider(
                ScriptedModelProvider([calls(("end_talk", {})), say()], name="closer")
            )
            run.other.register_agent(
                AgentSpec(name="closer", model="scripted", provider_name="closer"), tools=[tool]
            )
            request = partial(RunRequest, labels={"team": "a"})
            talk = request(
                agent_name="mailer", session_id="talk", messages=[Message.text("user", "Write.")]
            )
            end = request(
                agent_name="closer", session_id="ends", messages=[Message.text("user", "End it.")]
            )

            async def talks() -> None:
                caller = await admit_access(run.app, "somebody")
                assert [event async for event in caller.run(talk)]

            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, step)
                talking = asyncio.create_task(talks())
                await asyncio.wait_for(reached.wait(), 30)
                store = run.other.session_store
                if shape != "one":
                    await _recover(run.other)
                before = await store.load("talk"), await store.load_checkpoint("talk")
                caller = await admit_access(run.other, "somebody")
                assert [event async for event in caller.run(end)]
                assert isinstance(tool.refused, NotImplementedError)
                assert (await store.load("talk"), await store.load_checkpoint("talk")) == before
                go_on.set()
                await _creators_are_done(run.app)
                await asyncio.wait_for(asyncio.gather(talking, return_exceptions=True), 60)
            assert len(await _offered(run)) == 1

    asyncio.run(scenario())


# Who withdraws late, and who does so meanwhile. A stop that isn't over yet lets no turn start,
# and only a sweep or a recovery can finish it for its owner. One recovery excludes another.
PAIRS = {
    "stop": ("recovery", "sweep", "next turn"),
    "sweep": ("sweep", "recovery", "next turn"),
    "recovery": ("next turn",),
    "orphans": ("orphans", "next turn"),
    "next turn": ("orphans", "next turn"),
    "denial": ("orphans", "next turn"),
    "close": ("orphans", "next turn"),
}


def _hold_a_withdrawal(patch) -> tuple[asyncio.Event, asyncio.Event]:
    """Stop the next one that withdraws a round's calls once it has read which."""

    reached, go_on = asyncio.Event(), asyncio.Event()
    withdraw_taken = HeldToolCalls._withdraw_taken

    async def slowly(self, session_id: str) -> bool:
        patch.undo()
        reached.set()
        await go_on.wait()
        return await withdraw_taken(self, session_id)

    patch.setattr(HeldToolCalls, "_withdraw_taken", slowly)
    return reached, go_on


async def _deny_the_pause(app) -> None:
    pending = (await app.session_store.load_checkpoint("talk"))["pending_tool_approval"]
    keys = ("approval_id", "tool_round_id", "tool_call_id")
    request = ToolApprovalRequest(
        session_id="talk",
        decision=ToolApprovalDecision.DENY,
        **{key: pending[key] for key in keys},
    )
    assert [event async for event in app.resolve_tool_approval(request)]


async def _withdraws(app, how: str) -> None:
    if how in {"stop", "close"}:
        await _end(app, how)
    elif how == "denial":
        await _deny_the_pause(app)
    elif how == "orphans":
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
    elif how == "next turn":
        await turn(app, "Go on.")
    else:
        await _finish(app, how)


async def _not_yet(*_args) -> bool:
    return False


@asynccontextmanager
async def _a_slow_withdrawal(run, monkeypatch, slow: str, found: str):
    """``slow`` read which calls a round had, and the proposal is as ``found`` says since then."""

    with monkeypatch.context() as patch:
        agreeing = None if found == "missing" else _Agreeing(patch)
        with monkeypatch.context() as creating:
            step = "no session" if found == "missing" else "opens"
            reached, create = _hold_the_creator(creating, step)
            talking = asyncio.create_task(turn(run.app))
            await asyncio.wait_for(reached.wait(), 30)
            await _recover(run.other)
            if slow not in {"stop", "close", "denial"}:
                await _lose_the_stop_before_it_marks(run, monkeypatch)
            if slow in {"orphans", "next turn"}:
                # They come after a recovery that couldn't withdraw it.
                with monkeypatch.context() as failing:
                    failing.setattr(HeldToolCalls, "withdraw_taken", _not_yet)
                    await _recover(run.other)
            app = run.other
            if slow == "denial":
                # The denied round can't continue in an application that changed since.
                asks = PerTool(
                    send_mail=ToolPolicyDecision.HOLD, read_page=ToolPolicyDecision.REQUIRE_APPROVAL
                )
                app, _ = make_app([], [run.mail, ReadPage()], store=app.session_store, policy=asks)
            with monkeypatch.context() as holding:
                held, go_on = _hold_a_withdrawal(holding)
                withdrawing = asyncio.create_task(_withdraws(app, slow))
                await asyncio.wait_for(held.wait(), 30)
            if agreeing is not None:
                create.set()
                await asyncio.wait_for(agreeing.reached.wait(), 30)
                await _lose_the_worker(run)
                patch.undo()
                [name] = await _offered(run)
                if found != "waiting":
                    await _decide(run.other, name, ToolApprovalDecision(found))
            try:
                yield withdrawing, go_on, create
            finally:
                go_on.set()
                create.set()
            await _creators_are_done(run.app)
            await _abandon(talking)


@pytest.mark.parametrize("found", ["missing", "waiting", "approve"])
@pytest.mark.parametrize("slow", PAIRS)
def test_a_slow_withdrawal_leaves_nothing_to_approve(slow, found, tmp_path, monkeypatch) -> None:
    async def scenario() -> None:
        async with _processes(("memory", tmp_path, None), "beside-pause") as run:
            async with _a_slow_withdrawal(run, monkeypatch, slow, found) as at:
                withdrawing, go_on, create = at
                go_on.set()
                await asyncio.wait_for(withdrawing, 60)
                create.set()
            assert await _offered(run) == []
            assert len(run.mail.calls) == (found == "approve")
            checkpoint = await run.other.session_store.load_checkpoint("talk")
            assert "held_tool_calls_taken" not in checkpoint

    asyncio.run(scenario())


async def _asked_again_during(run, monkeypatch, slow, found, quick, creates) -> None:
    async with _a_slow_withdrawal(run, monkeypatch, slow, found) as at:
        withdrawing, go_on, create = at
        before = await proposals(run.other)
        if quick != "next turn":
            await _withdraws(run.other, quick)
        if creates == "before":
            create.set()
            await _creators_are_done(run.app)
            before = await proposals(run.other)
        elif creates == "during":
            # Its session exists, and it hasn't read yet that its round is over.
            with monkeypatch.context() as creating:
                reached, create_on = _hold_the_creator(creating, "session")
                create.set()
                await asyncio.wait_for(reached.wait(), 30)
            [_] = before = await proposals(run.other)
            create = create_on
        again = run.another(calls(MAIL_A), say())
        if slow in {"close", "denial"}:
            with pytest.raises(SessionClosedConflict):
                await turn(again)
            go_on.set()
            await asyncio.wait_for(withdrawing, 60)
            assert await _offered(run) == []
            return
        if quick == "next turn" and slow in {"stop", "sweep", "recovery"}:
            # The stop isn't over yet, and no turn starts before that.
            with pytest.raises(SessionExecutionInProgress):
                await turn(again)
            go_on.set()
            await asyncio.wait_for(withdrawing, 60)
        await turn(again, "Write to a once more.")
        [second] = await _offered(run)
        assert second not in before
        if not withdrawing.done():
            # Of two turns, the second doesn't start, and a stop finds its run over.
            refused = {"next turn": SessionRunFenced, "stop": SessionStatusConflict}.get(slow)
            go_on.set()
            with pytest.raises(refused) if refused else nullcontext():
                await asyncio.wait_for(withdrawing, 60)
        create.set()
    assert await _offered(run) == [second]
    checkpoint = await run.other.session_store.load_checkpoint("talk")
    assert "held_tool_calls_taken" not in checkpoint
    sent = len(run.mail.calls)
    assert sent == (found == "approve")
    await _decide(again, second, ToolApprovalDecision.APPROVE)
    assert len(run.mail.calls) == sent + 1


@pytest.mark.parametrize(
    ("slow", "quick", "found"),
    [
        *((slow, quick, "missing") for slow in PAIRS for quick in PAIRS[slow]),
        *((slow, PAIRS[slow][0], found) for slow in PAIRS for found in ("waiting", "approve")),
        ("orphans", "next turn", "deny"),
    ],
)
def test_a_slow_withdrawal_leaves_the_same_call_of_a_later_turn_alone(
    slow, quick, found, tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        async with _processes(("memory", tmp_path, None), "beside-pause") as run:
            await _asked_again_during(run, monkeypatch, slow, found, quick, "after")

    asyncio.run(scenario())


@pytest.mark.parametrize("creates", ["before", "during", "after"])
@pytest.mark.parametrize("slow", ["orphans", "stop"])
def test_a_call_that_never_got_a_proposal_does_not_lend_its_id(
    session_store_case, slow, creates, monkeypatch
) -> None:
    """Its worker may still create it, before, while or after the later turn asks."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-pause") as run:
            # It ends the wait for the call before there is a proposal to mark.
            quick = PAIRS[slow][0]
            await _asked_again_during(run, monkeypatch, slow, "missing", quick, creates)

    asyncio.run(scenario())
