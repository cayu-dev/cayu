"""A stop and a held call agree, however far the proposal was and whoever closes the round.

Once everything has settled, a call that its conversation records as interrupted can't be
approved, and one that can be approved is recorded as waiting.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import timedelta
from types import SimpleNamespace

import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_held_tool_call_proposals import SendMail, _approve, _identity
from tests.core.test_held_tool_call_rules import Clock
from tests.core.test_held_tool_calls import (
    PerTool,
    ReadPage,
    calls,
    make_app,
    proposals,
    results,
    say,
    turn,
)
from tests.core.test_session_rollover import _SummaryCompactor
from tests.core.test_sleep_until import _work
from tests.core.test_stop_during_child_wait import _abandon, _hang
from tests.core.test_tool_call_subjects import _existing_store

from cayu import Message
from cayu.approvals import ToolCallProposalStatus
from cayu.context import CheckpointCompactionContextPolicy
from cayu.events import EventType
from cayu.runtime import _approval_publication, _held_tool_calls, _pending_tool_round_recovery
from cayu.runtime._held_tool_call_outcomes import UNTOLD_CHECKPOINT_KEY
from cayu.runtime._held_tool_calls import HeldToolCalls
from cayu.runtime._pending_tool_round_recovery import PendingToolRoundRecovery
from cayu.runtime._tool_invocation.admission import ToolInvocationAdmission
from cayu.sessions import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    ResumeRequest,
    SessionStatus,
)
from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint
from cayu.sessions._tool_call_proposal_record import session_held_tool_call
from cayu.tasks import InMemoryTaskStore
from cayu.tools import SleepUntilTool
from cayu.tools.base import ToolContext, ToolResult, ToolSpec
from cayu.tools.outcomes import HELD_TOOL_CALL_KEY
from cayu.tools.policy import ToolPolicyDecision

__all__ = ["conformance_postgres_dsn", "session_store_case"]
pytestmark = pytest.mark.store_semantics

A, B = ({"to": f"{name}@example.test"} for name in "ab")
MAIL_A, MAIL_B, SLOW = ("send_mail", A), ("send_mail", B), ("read_slowly", {})
ROUNDS = {
    "one": [MAIL_A],
    "two": [MAIL_A, MAIL_B],
    "after-slow": [SLOW, MAIL_A],
    "before-slow": [MAIL_A, SLOW],
    "beside-pause": [MAIL_A, ("read_page", {})],
    "beside-sleep": [MAIL_A, ("sleep_until", {"duration_seconds": 30})],
}
# How far the first proposal is when the stop comes. The conversation's round is planned.
STEPS = ("no session", "session", "asks", "opens", "waits")


class ReadSlowly(ReadPage):
    """Runs until ``go`` is set, and no other call runs beside it."""

    spec = ToolSpec(
        name="read_slowly",
        input_schema={"type": "object"},
        effect=ReadPage.spec.effect,
        parallel_safe=False,
        execution_profile_identity=_identity("read-slowly"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.started, self.go = asyncio.Event(), asyncio.Event()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.started.set()
        await self.go.wait()
        return await super().run(ctx, args)


@asynccontextmanager
async def _processes(case, round_: str):
    """The process of the conversation, and another one, with a connection of its own each."""

    store = await _open_store(case)
    other_store = store if case[0] == "memory" else _existing_store(case)
    mail, slow = SendMail(), ReadSlowly()
    policy = PerTool(
        send_mail=ToolPolicyDecision.HOLD, read_page=ToolPolicyDecision.REQUIRE_APPROVAL
    )
    tools = [mail, slow, ReadPage()]
    clock = Clock()
    sleeps = {"tasks": InMemoryTaskStore(), "clock": clock} if round_ == "beside-sleep" else {}
    # Rolling a session over needs one.
    context = {
        "context_policy": CheckpointCompactionContextPolicy(
            compactor=_SummaryCompactor(), max_user_turns=1, compact_after_messages=3
        )
    }
    agent = context if round_ == "beside-pause" else sleeps
    if sleeps:
        tools.append(SleepUntilTool())
    app, _ = make_app([calls(*ROUNDS[round_]), say()], tools, store=store, policy=policy, **agent)
    other, _ = make_app([say(), say()], tools, store=other_store, policy=policy, **agent)

    apps = [app, other]

    def another(*steps):
        apps.append(make_app(list(steps), tools, store=other_store, policy=policy, **agent)[0])
        return apps[-1]

    try:
        yield SimpleNamespace(
            app=app, other=other, another=another, mail=mail, slow=slow, clock=clock
        )
    finally:
        slow.go.set()
        for each in apps:
            await each.aclose()
        await _close_store(other_store)
        if other_store is not store:
            await _close_store(store)


def _hold_the_creator(monkeypatch, step: str) -> tuple[asyncio.Event, asyncio.Event]:
    """Stop whoever creates the first proposal at ``step``; it goes on once the second is set."""

    reached, go_on = asyncio.Event(), asyncio.Event()

    async def wait() -> None:
        monkeypatch.undo()
        reached.set()
        await go_on.wait()

    if step in {"no session", "waits"}:
        original = _held_tool_calls.run_tool_call_once

        async def create(*args, **kwargs):
            if step == "no session":
                await wait()
                return await original(*args, **kwargs)
            outcome = await original(*args, **kwargs)
            await wait()
            return outcome

        monkeypatch.setattr(_held_tool_calls, "run_tool_call_once", create)
    elif step == "opens":
        # The approval is prepared from what was read, and only the store can still refuse it.
        publish = _approval_publication.publish_approval_with_exact_replay

        async def publication(prepared, **kwargs):
            if prepared.session_id != "talk":
                await wait()
            return await publish(prepared, **kwargs)

        monkeypatch.setattr(
            _approval_publication, "publish_approval_with_exact_replay", publication
        )
    else:
        decide = ToolInvocationAdmission.refuse_after_stop

        async def ask(self, session, decided):
            if session_held_tool_call(session) is None:
                return await decide(self, session, decided)
            if step == "session":
                await wait()
                return await decide(self, session, decided)
            asked = await decide(self, session, decided)
            await wait()
            return asked

        monkeypatch.setattr(ToolInvocationAdmission, "refuse_after_stop", ask)
    return reached, go_on


async def _stop(app) -> None:
    async for _ in app.interrupt_session(InterruptSessionRequest(session_id="talk")):
        pass


async def _until_it_stops(app) -> None:
    async with asyncio.timeout(30):
        while (await app.session_store.load("talk")).status is SessionStatus.RUNNING:
            await asyncio.sleep(0.01)
    # What follows the stop's own write needs no more than the store.
    await asyncio.sleep(0.5)


async def _recover(app, session_id: str = "talk") -> None:
    result = await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=None)
    )
    assert IncompleteSessionRecoveryAction.SKIPPED_ACTIVE not in result.actions


def _lose_the_stop(patch, owner: str) -> asyncio.Event:
    """Lose the process that stops the conversation at one of its writes."""

    if owner == "lost before closing":
        return _hang(patch, PendingToolRoundRecovery, "_close_interrupted_tool_round")
    if owner == "lost before publishing":
        return _hang(patch, PendingToolRoundRecovery, "_publish_recovered_tool_outcomes")
    reached = asyncio.Event()
    if owner == "lost after closing":
        close = _pending_tool_round_recovery.close_held_calls

        async def closed(*args):
            patch.undo()
            await close(*args)
            reached.set()
            await asyncio.Event().wait()

        patch.setattr(_pending_tool_round_recovery, "close_held_calls", closed)
    else:
        assert owner == "lost after looking"
        look = HeldToolCalls.settle_stopped

        async def looked(self, *args):
            patch.undo()
            await look(self, *args)
            reached.set()
            await asyncio.Event().wait()

        patch.setattr(HeldToolCalls, "settle_stopped", looked)
    return reached


OWNERS = (
    "alive",
    "another process",
    "lost before closing",
    "lost after closing",
    "lost after looking",
    "lost before publishing",
)


async def _creators_are_done(app) -> None:
    held = app._tool_invocation.held_calls
    await asyncio.wait_for(asyncio.gather(*held._settling.values(), return_exceptions=True), 30)


async def _can_be_approved(app, session_id: str) -> bool:
    checkpoint = await app.session_store.load_checkpoint(session_id)
    outcome = await app.read_tool_call_proposal(session_id)
    waits = outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
    assert waits == (pending_approval_from_checkpoint(checkpoint) is not None)
    return waits


async def _assert_they_agree(run, *, held: int) -> dict[str, str]:
    """Compare what the conversation says of each held call with what a person can approve."""

    app = run.other
    checkpoint = await app.session_store.load_checkpoint("talk")
    assert "pending_tool_round" not in checkpoint
    told = [part for part in await results(app) if part.tool_name == "send_mail"]
    assert len(told) == held
    offered = {name for name in await proposals(app) if await _can_be_approved(app, name)}
    # Nothing that finishes or continues a proposal later asks a person after all.
    for name in set(await proposals(app)) - offered:
        if (await app.session_store.load(name)).status in {
            SessionStatus.RUNNING,
            SessionStatus.INTERRUPTING,
        }:
            await _recover(app, name)
        with suppress(Exception):
            async for _ in app.resume(
                ResumeRequest(session_id=name, messages=[Message.text("user", "Go on.")])
            ):
                pass
        assert not await _can_be_approved(app, name)
    waits = {
        part.structured["metadata"][HELD_TOOL_CALL_KEY]
        for part in told
        if "waits for" in part.content
    }
    assert waits == offered, [part.content for part in told]
    # The next turn tells the outcome of exactly these.
    assert checkpoint.get(UNTOLD_CHECKPOINT_KEY, {}).keys() == offered
    assert all(
        "waits for" in part.content
        or "nterrupted" in part.content
        or "not executed" in part.content
        for part in told
    ), [part.content for part in told]
    assert run.mail.calls == []
    return {part.tool_call_id: part.content for part in told}


async def _stop_at(run, monkeypatch, *, step: str, owner: str) -> None:
    """Stop the conversation while its first proposal is at ``step``, then let that go on."""

    with monkeypatch.context() as creating:
        reached, go_on = _hold_the_creator(creating, step)
        talking = asyncio.create_task(turn(run.app))
        await asyncio.wait_for(reached.wait(), 30)
        await _stopped_by(run, monkeypatch, owner, go_on)
        go_on.set()
        await _creators_are_done(run.app)
        await _finished(talking, owner)


async def _finished(talking: asyncio.Task, owner: str) -> None:
    if owner.startswith("lost"):
        await _abandon(talking)
    else:
        await asyncio.wait_for(asyncio.gather(talking, return_exceptions=True), 30)


async def _stop_is_stored(app) -> None:
    while "pending_session_interrupt" not in await app.session_store.load_checkpoint("talk"):
        await asyncio.sleep(0.01)


async def _stopped_by(run, monkeypatch, owner: str, go_on: asyncio.Event) -> None:
    if owner == "alive":
        await asyncio.wait_for(_stop(run.app), 60)
        return
    if owner == "another process":
        # The conversation's own process sees that stop once what it waits for goes on.
        stopping = asyncio.create_task(_stop(run.other))
        await _stop_is_stored(run.other)
        go_on.set()
        await asyncio.wait_for(stopping, 60)
        return
    with monkeypatch.context() as patch:
        lost = _lose_the_stop(patch, owner)
        stopping = asyncio.create_task(_stop(run.app))
        await asyncio.wait_for(lost.wait(), 30)
        await _recover(run.other)
        await _abandon(stopping)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("owner", OWNERS)
def test_a_stop_while_a_held_call_is_asked_for(
    session_store_case, owner, step, monkeypatch
) -> None:
    asyncio.run(_stops_while_asking(session_store_case, owner, step, "one", monkeypatch))


@pytest.mark.parametrize("round_", ["two", "before-slow"])
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("owner", OWNERS)
def test_a_stop_while_the_first_of_two_calls_is_asked_for(
    owner, step, round_, tmp_path, monkeypatch
) -> None:
    case = ("memory", tmp_path, None)
    asyncio.run(_stops_while_asking(case, owner, step, round_, monkeypatch))


async def _stops_while_asking(case, owner: str, step: str, round_: str, monkeypatch) -> None:
    async with _processes(case, round_) as run:
        await _stop_at(run, monkeypatch, step=step, owner=owner)
        told = await _assert_they_agree(run, held=1 + (round_ == "two"))
        if owner != "another process":
            # Only the call that waited before the stop still does.
            assert ["waits for" in text for text in told.values()] == (
                [step == "waits"] + [False] * (len(told) - 1)
            )
        assert (await turn(run.other, "Go on."))[-1].type == EventType.SESSION_COMPLETED


@pytest.mark.parametrize(
    ("owner", "round_"),
    [
        (owner, round_)
        for owner in OWNERS
        for round_ in ("after-slow", "before-slow")
        # Nobody looks at a proposal whose answer is recorded.
        if (owner, round_) != ("lost after looking", "before-slow")
    ],
)
def test_a_stop_while_a_slow_call_runs_beside_a_held_one(
    session_store_case, owner, round_, monkeypatch
) -> None:
    """The held call wasn't reached yet, or its answer is already recorded."""

    async def scenario() -> None:
        async with _processes(session_store_case, round_) as run:
            talking = asyncio.create_task(turn(run.app))
            await asyncio.wait_for(run.slow.started.wait(), 30)
            before = await proposals(run.app)
            assert len(before) == (round_ == "before-slow")
            await _stopped_by(run, monkeypatch, owner, run.slow.go)
            run.slow.go.set()
            await _finished(talking, owner)
            [told] = (await _assert_they_agree(run, held=1)).values()
            if owner != "another process":
                assert ("waits for" in told) == (round_ == "before-slow")
                assert await proposals(run.other) == before

    asyncio.run(scenario())


@pytest.mark.parametrize("step", [*STEPS, "not reached"])
def test_recovery_of_a_worker_that_was_only_lost_still_asks(
    session_store_case, step, monkeypatch
) -> None:
    async def scenario() -> None:
        round_ = "after-slow" if step == "not reached" else "one"
        async with _processes(session_store_case, round_) as run:
            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, step)
                talking = asyncio.create_task(turn(run.app))
                if step == "not reached":
                    reached = run.slow.started
                await asyncio.wait_for(reached.wait(), 30)
                creating.undo()
                with suppress(Exception):
                    await _recover(run.other)
                go_on.set()
                run.slow.go.set()
                await _creators_are_done(run.app)
                await _abandon(talking)
            await _recover(run.other)
            [told] = (await _assert_they_agree(run, held=1)).values()
            assert "waits for" in told

    asyncio.run(scenario())


@pytest.mark.parametrize("moment", ["before the stop looks", "as it withdraws the call"])
def test_an_approval_at_the_moment_of_the_stop_counts(
    session_store_case, moment, monkeypatch
) -> None:
    async def scenario() -> None:
        async with _processes(session_store_case, "one") as run:

            async def approve() -> None:
                go_on.set()
                await _creators_are_done(run.app)
                [proposal] = await proposals(run.other)
                outcome = await run.other.read_tool_call_proposal(proposal)
                assert outcome.status is ToolCallProposalStatus.PENDING_APPROVAL
                await _approve(run.other, outcome)

            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, "asks")
                talking = asyncio.create_task(turn(run.app))
                await asyncio.wait_for(reached.wait(), 30)
                with monkeypatch.context() as patch:
                    if moment == "before the stop looks":
                        _first(patch, HeldToolCalls, "settle_stopped", approve)
                    else:
                        _first(patch, _held_tool_calls, "withdraw", approve)
                    await _stop(run.app)
                await asyncio.gather(talking, return_exceptions=True)
            assert run.mail.calls == [A]
            [told] = await results(run.other)
            assert "approved this call and it ran" in told.content

    asyncio.run(scenario())


def _first(patch, owner, name: str, act: Callable[[], Awaitable[None]]) -> None:
    """Do ``act`` right before the next call of a function there."""

    original = getattr(owner, name)

    async def acting(*args, **kwargs):
        patch.undo()
        await act()
        return await original(*args, **kwargs)

    patch.setattr(owner, name, acting)


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("ends", ["stop", "close", "rollover", "stop of a sleep"])
def test_whatever_ends_a_pause_ends_what_is_asked_for_beside_it(
    session_store_case, ends, step, monkeypatch
) -> None:
    """The worker that creates the proposal was taken for lost, and goes on afterwards.

    The conversation says nothing of the calls then. One that waited before still does.
    """

    async def scenario() -> None:
        round_ = "beside-sleep" if ends == "stop of a sleep" else "beside-pause"
        async with _processes(session_store_case, round_) as run:
            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, step)
                talking = asyncio.create_task(turn(run.app))
                await asyncio.wait_for(reached.wait(), 30)
                await _recover(run.other)
                if ends.startswith("stop"):
                    await _stop(run.other)
                else:
                    await run.other.close_session("talk", reason="No longer needed.")
                if ends == "rollover":
                    rollover = await run.other.roll_over_session(
                        "talk",
                        successor_session_id="next",
                        seed="What was said before.",
                    )
                    assert rollover.successor_session_id == "next"
                go_on.set()
                await _creators_are_done(run.app)
                await _abandon(talking)
            assert await results(run.other) == []
            offered = [
                name
                for name in await proposals(run.other)
                if await _can_be_approved(run.other, name)
            ]
            assert len(offered) == (step == "waits") and run.mail.calls == []

    asyncio.run(scenario())


def test_a_call_held_beside_a_sleep_waits_while_the_conversation_sleeps(session_store_case) -> None:
    async def scenario() -> None:
        async with _processes(session_store_case, "beside-sleep") as run:
            assert (await turn(run.app))[-1].type == EventType.SESSION_INTERRUPTED
            [name] = await proposals(run.app)
            assert await _can_be_approved(run.app, name)
            run.clock.now += timedelta(seconds=31)
            await _work(run.app)
            assert (await run.app.session_store.load("talk")).status is SessionStatus.COMPLETED
            [mail, slept] = await results(run.app)
            assert "waits for" in mail.content and "woke" in slept.content
            await _approve(run.app, await run.app.read_tool_call_proposal(name))
            assert run.mail.calls == [A]

    asyncio.run(scenario())


@pytest.mark.parametrize("step", STEPS)
def test_a_stop_of_a_sleep_whose_worker_is_still_creating(
    session_store_case, step, monkeypatch
) -> None:
    """The session still runs then, so the stop first learns of the sleep in its own write."""

    async def scenario() -> None:
        async with _processes(session_store_case, "beside-sleep") as run:
            with monkeypatch.context() as creating:
                reached, go_on = _hold_the_creator(creating, step)
                talking = asyncio.create_task(turn(run.app))
                await asyncio.wait_for(reached.wait(), 30)
                assert (await run.other.session_store.load("talk")).status is SessionStatus.RUNNING
                stopping = asyncio.create_task(_stop(run.other))
                await _until_it_stops(run.other)
                go_on.set()
                await _creators_are_done(run.app)
                await asyncio.wait_for(asyncio.gather(talking, stopping), 60)
            assert await results(run.other) == []
            offered = [
                name
                for name in await proposals(run.other)
                if await _can_be_approved(run.other, name)
            ]
            assert len(offered) == (step == "waits") and run.mail.calls == []

    asyncio.run(scenario())
