"""At most one proposal of a held call can ever run, whichever build of the application asks."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_held_tool_call_proposals import ARGS, SendMail, _approve
from tests.core.test_held_tool_calls import MAIL, _decide, calls, make_app, results, say, turn
from tests.core.test_tool_call_proposals import AdoptWhenAsked
from tests.core.test_tool_call_subjects import _existing_store

from cayu import Message
from cayu.approvals import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalStatus,
)
from cayu.events import EventType
from cayu.execution_profiles import ExecutionProfileAdoptionIntent
from cayu.runtime import ExecutionProfileBehaviorIdentity, _held_tool_calls
from cayu.sessions import InterruptSessionRequest, ResumeRequest, SessionQuery
from cayu.tools import ToolPolicy
from cayu.tools.base import ToolContext, ToolResult
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult

__all__ = ["conformance_postgres_dsn", "session_store_case"]
pytestmark = pytest.mark.store_semantics

Status = ToolCallProposalStatus
WINDOW = timedelta(hours=1)


class Slow(SendMail):
    """Runs until ``go`` is set, when a test asks for that."""

    def __init__(self) -> None:
        super().__init__()
        self.started, self.go = asyncio.Event(), asyncio.Event()
        self.go.set()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.started.set()
        await self.go.wait()
        return await super().run(ctx, args)


def _build(version: str) -> type[Slow]:
    identity = ExecutionProfileBehaviorIdentity(
        name="tests:held:send-mail", behavior_version=version, implementation_version=version
    )
    spec = SendMail.spec.model_copy(update={"execution_profile_identity": identity})
    return type("Slow", (Slow,), {"spec": spec})


class HoldForAnHour(ToolPolicy):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:held:hour", behavior_version="1", implementation_version="1"
    )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(
            decision=ToolPolicyDecision.HOLD, approval_expires_in_seconds=WINDOW.total_seconds()
        )


def _adoption(key: str) -> ExecutionProfileAdoptionIntent:
    return ExecutionProfileAdoptionIntent(
        idempotency_key=key,
        reason="A new build.",
        requested_by=ResolutionActor(subject="ops", source=ResolutionActorSource.REQUEST),
    )


async def _again(app, key: str = "deploy-2") -> None:
    """The conversation goes on under this build, which makes the same call."""

    request = ResumeRequest(
        session_id="talk",
        messages=[Message.text("user", "Again.")],
        profile_adoption=_adoption(key),
    )
    async for _event in app.resume(request):
        pass


@asynccontextmanager
async def _two_workers(case, *, changed: bool = True, policy=None):
    """A worker of the old build whose call waits, and one of the build after it."""

    store = await _open_store(case)
    other = store if case[0] == "memory" else _existing_store(case)
    now = datetime.now(UTC)
    clock = SimpleNamespace(old=now, new=now)
    fields = {} if policy is None else {"policy": policy}
    old_tool, new_tool = _build("1")(), _build("2" if changed else "1")()
    old, _ = make_app(
        [calls(MAIL), say()], [old_tool], store=store, clock=lambda: clock.old, **fields
    )
    new, _ = make_app(
        [calls(MAIL), say(), calls(MAIL), say()],
        [new_tool],
        store=other,
        clock=lambda: clock.new,
        adopts=AdoptWhenAsked(),
        **fields,
    )
    await turn(old)
    [first] = await _all(old)
    try:
        yield SimpleNamespace(
            old=old,
            new=new,
            old_tool=old_tool,
            new_tool=new_tool,
            first=first,
            clock=clock,
            store=other,
        )
    finally:
        await old.aclose()
        await new.aclose()
        await _close_store(other)
        if other is not store:
            await _close_store(store)


async def _all(app) -> list[str]:
    """The proposals of the call, the first one first."""

    sessions = (await app.session_store.list_sessions(SessionQuery())).sessions
    names = [s.id for s in sessions if s.id.startswith("held-tool-call-")]
    return sorted(names, key=lambda name: (len(name), name))


async def _statuses(app) -> list[ToolCallProposalStatus]:
    return [(await app.read_tool_call_proposal(name)).status for name in await _all(app)]


async def _told(app) -> str:
    return (await results(app))[-1].content


def _just_before_the_close(monkeypatch, act: Callable[[str], Awaitable[None]]) -> None:
    close = _held_tool_calls._close

    async def beaten(app, session_id, *args, **kwargs):
        await act(session_id)
        return await close(app, session_id, *args, **kwargs)

    monkeypatch.setattr(_held_tool_calls, "_close", beaten)


async def _try_to_run(app, request: ToolApprovalRequest) -> None:
    """What a person's click on the old request does, with or without adopting a new build."""

    for adoption in (None, _adoption("click")):
        with suppress(Exception):
            async for _ in app.resolve_tool_approval(
                request.model_copy(update={"profile_adoption": adoption})
            ):
                pass


def _click(outcome) -> ToolApprovalRequest:
    return ToolApprovalRequest(
        session_id=outcome.session_id,
        approval_id=outcome.approval_id,
        tool_round_id=outcome.tool_round_id,
        tool_call_id=outcome.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
    )


def test_an_unanswered_request_ends_as_replaced_and_no_build_can_run_it(
    session_store_case,
) -> None:
    async def scenario() -> None:
        async with _two_workers(session_store_case) as at:
            waiting = await at.new.read_tool_call_proposal(at.first)
            assert waiting.approval_refusal is not None
            await _again(at.new)
            closed = await at.new.read_tool_call_proposal(at.first)
            assert closed.status is Status.CLOSED
            assert closed.reason.startswith("The conversation made this call again")
            assert waiting.approval_refusal in closed.reason
            assert await _statuses(at.new) == [Status.CLOSED, Status.PENDING_APPROVAL]
            [_, second] = await _all(at.new)
            assert "waits" in await _told(at.new) and second in await _told(at.new)

            # Whoever still has the old request open: its own build, this one, and a third.
            third_tool = _build("3")()
            third, _ = make_app([], [third_tool], store=at.store, adopts=AdoptWhenAsked())
            for app in (at.old, at.new, third):
                await _try_to_run(app, _click(waiting))
            assert at.old_tool.calls == at.new_tool.calls == third_tool.calls == []
            await _approve(at.new, await at.new.read_tool_call_proposal(second))
            assert (at.old_tool.calls, at.new_tool.calls) == ([], [ARGS])
            assert await _statuses(at.new) == [Status.CLOSED, Status.COMPLETED]

    asyncio.run(scenario())


@pytest.mark.parametrize("changed", [False, True], ids=["as-asked", "changed"])
@pytest.mark.parametrize("became", ["ran", "running", "denied"])
def test_a_decision_made_in_that_moment_counts(
    became, changed, session_store_case, monkeypatch
) -> None:
    if changed and became == "denied":
        pytest.skip("Only an approval changes a call.")
    arguments = {"to": "team@example.test"} if changed else ARGS

    async def scenario() -> None:
        async with _two_workers(session_store_case) as at:
            deciding: list[asyncio.Task] = []

            async def decide(session_id: str) -> None:
                if became == "denied":
                    await _decide(at.old, session_id, ToolApprovalDecision.DENY)
                    return
                if became == "running":
                    at.old_tool.go.clear()
                outcome = await at.old.read_tool_call_proposal(session_id)
                run_as = arguments if changed else None
                deciding.append(asyncio.create_task(_approve(at.old, outcome, run_as)))
                if became == "running":
                    await at.old_tool.started.wait()
                else:
                    await deciding[0]

            _just_before_the_close(monkeypatch, decide)
            await _again(at.new)
            told = await _told(at.new)
            assert at.first in told and await _all(at.new) == [at.first]
            says = {"ran": "it ran", "running": "approved this call", "denied": "person denied"}
            assert says[became] in told
            notice = "their arguments, not the ones you proposed"
            assert (notice in told) == changed
            if became == "running":
                # Made once more while it still runs: it joins that one, which is no new request.
                await _again(at.new, "deploy-2b")
                assert at.first in await _told(at.new) and await _all(at.new) == [at.first]
                assert (notice in await _told(at.new)) == changed
                at.old_tool.go.set()
                await deciding[0]
            ended = Status.DENIED if became == "denied" else Status.COMPLETED
            assert await _statuses(at.new) == [ended]
            ran = [] if became == "denied" else [arguments]
            assert (at.old_tool.calls, at.new_tool.calls) == (ran, [])

    asyncio.run(scenario())


@pytest.mark.parametrize("dies", ["before the close", "inside the close", "after the close"])
def test_a_worker_lost_around_the_close_leaves_one_request(
    dies, session_store_case, monkeypatch
) -> None:
    async def scenario() -> None:
        async with _two_workers(session_store_case) as at:
            waiting = await at.old.read_tool_call_proposal(at.first)

            async def lost(*args, **kwargs):
                raise RuntimeError("The worker is gone.")

            with monkeypatch.context() as patch:
                if dies == "before the close":
                    patch.setattr(_held_tool_calls, "_close", lost)
                elif dies == "inside the close":
                    patch.setattr(at.new._session_abandonment, "_finish", lost)
                else:
                    patch.setattr(_held_tool_calls, "run_tool_call_once", lost)
                await _again(at.new)
            assert await _all(at.new) == [at.first]
            assert at.first not in "".join(part.content for part in (await results(at.new))[1:])

            events = await turn(at.new, "Go on.")
            assert events[-1].type == EventType.SESSION_COMPLETED
            assert await _statuses(at.new) == [Status.CLOSED, Status.PENDING_APPROVAL]
            [_, second] = await _all(at.new)
            await _try_to_run(at.old, _click(waiting))
            await _approve(at.new, await at.new.read_tool_call_proposal(second))
            assert (at.old_tool.calls, at.new_tool.calls) == ([], [ARGS])

    asyncio.run(scenario())


@pytest.mark.parametrize("approved", [False, True], ids=["unanswered", "approved-meanwhile"])
def test_a_request_out_of_time_is_closed_for_a_worker_whose_clock_is_behind(
    approved, session_store_case, monkeypatch
) -> None:
    async def scenario() -> None:
        async with _two_workers(session_store_case, changed=False, policy=HoldForAnHour()) as at:
            waiting = await at.old.read_tool_call_proposal(at.first)
            at.clock.new += WINDOW + timedelta(seconds=1)
            if approved:

                async def approve(session_id: str) -> None:
                    await _approve(at.old, waiting)

                _just_before_the_close(monkeypatch, approve)
            await turn(at.new, "Again.")
            await _try_to_run(at.old, _click(waiting))
            if approved:
                assert await _statuses(at.new) == [Status.COMPLETED]
                assert "it ran" in await _told(at.new) and at.old_tool.calls == [ARGS]
            else:
                assert await _statuses(at.new) == [Status.CLOSED, Status.PENDING_APPROVAL]
                assert at.old_tool.calls == at.new_tool.calls == []

    asyncio.run(scenario())


def test_a_request_that_broke_off_is_closed_before_the_next_one(session_store_case) -> None:
    async def scenario() -> None:
        async with _two_workers(session_store_case, changed=False) as at:
            waiting = await at.old.read_tool_call_proposal(at.first)
            # Somebody stopped its session, which could be continued and ask again.
            async for _ in at.old.interrupt_session(InterruptSessionRequest(session_id=at.first)):
                pass
            await turn(at.new, "Again.")
            assert await _statuses(at.new) == [Status.CLOSED, Status.PENDING_APPROVAL]
            await _try_to_run(at.old, _click(waiting))
            assert at.old_tool.calls == []

    asyncio.run(scenario())


def test_an_approved_call_that_broke_off_in_its_tool_is_not_asked_for_again(
    session_store_case,
) -> None:
    async def scenario() -> None:
        async with _two_workers(session_store_case, changed=False) as at:
            at.old_tool.go.clear()
            outcome = await at.old.read_tool_call_proposal(at.first)
            approving = asyncio.create_task(_approve(at.old, outcome))
            await at.old_tool.started.wait()
            approving.cancel()
            await asyncio.wait([approving])
            # It may have had its effect, and a person can still have it settled.
            await turn(at.new, "Again.")
            assert await _all(at.new) == [at.first]
            assert "approved this call" in await _told(at.new)

    asyncio.run(scenario())


def test_the_same_call_asks_again_once_the_first_one_ran(session_store_case) -> None:
    async def scenario() -> None:
        async with _two_workers(session_store_case, changed=False) as at:
            await _approve(at.old, await at.old.read_tool_call_proposal(at.first))
            await turn(at.new, "Again.")
            assert await _statuses(at.new) == [Status.COMPLETED, Status.PENDING_APPROVAL]
            assert at.first not in await _told(at.new)

    asyncio.run(scenario())
