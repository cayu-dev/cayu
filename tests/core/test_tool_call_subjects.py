"""``CayuApp.propose_tool_call_once``: one live proposal about each subject."""

from __future__ import annotations

import asyncio
import inspect
import multiprocessing
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _new_postgres_store,
    _open_store,
    _public_authority_alias_codec,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_sleep_until_children import _sleep
from tests.core.test_tool_call_proposal_reads import _drain

import cayu
from cayu import AgentSpec, CayuApp
from cayu.approvals import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalOutcome,
    ToolCallProposalStatus,
)
from cayu.budgets import BudgetLimit, ModelPrice, RunLimits, default_price_book
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.environments import Environment, EnvironmentFactory, EnvironmentSpec
from cayu.knowledge.reliance import KNOWLEDGE_RELIANCE_CHECKPOINT_KEY
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime._tool_call_proposals import ToolCallProposalProvider
from cayu.runtime._tool_call_subjects import _Subject, _unanswered
from cayu.sessions import InterruptSessionRequest, PendingActionQuery, RunRequest
from cayu.sessions._pending_approval_reader import APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionClosedConflict
from cayu.sessions.store import SessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    SleepUntilTool,
    StaticToolPolicy,
    UserInputTool,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.vaults.redaction import SecretRedactor

__all__ = ["conformance_postgres_dsn", "session_store_case"]

Status = ToolCallProposalStatus
ADA = ResolutionActor(subject="ada")
ROW = _Subject.of("payer", "pay", "invoice-7")
FIRST, SECOND = ROW.session_id(1), ROW.session_id(2)


class Pay(Tool):
    spec = ToolSpec(
        name="pay",
        description="Pay one invoice.",
        input_schema={"type": "object", "properties": {"amount": {"type": "integer"}}},
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:subjects:pay", behavior_version="1", implementation_version="1"
        ),
    )

    def __init__(self, *, fails: bool = False) -> None:
        self.paid: list[dict] = []
        self.fails = fails
        self.entered = asyncio.Event()
        self.go = asyncio.Event()
        self.go.set()

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.paid.append(dict(args))
        self.entered.set()
        await self.go.wait()
        return ToolResult(content="Refused." if self.fails else "Paid.", is_error=self.fails)


class PayV2(Pay):
    spec = Pay.spec.model_copy(
        update={
            "execution_profile_identity": ExecutionProfileBehaviorIdentity(
                name="tests:subjects:pay", behavior_version="2", implementation_version="1"
            )
        }
    )


def _app(tool: Tool, store=None, policy=None) -> CayuApp:
    app = CayuApp(session_store=store or InMemorySessionStore(), enable_logging=False)
    app.register_agent(
        AgentSpec(name="payer", model="unused"),
        tools=[tool],
        tool_policy=policy or AlwaysRequireApprovalToolPolicy(tools=["pay"]),
    )
    return app


def _ask(app: CayuApp, amount: int = 7, *, subject: str = "invoice-7", call=None, **fields):
    agent, tool, arguments = call or ("payer", "pay", {"amount": amount})
    return app.propose_tool_call_once(agent, tool, arguments, subject=subject, **fields)


async def _decide(app: CayuApp, asked: ToolCallProposalOutcome, decision: str) -> None:
    request = ToolApprovalRequest(
        session_id=asked.session_id,
        approval_id=asked.approval_id,
        tool_round_id=asked.tool_round_id,
        tool_call_id=asked.tool_call_id,
        decision=ToolApprovalDecision(decision),
        resolved_by=ADA,
    )
    async for _ in app.resolve_tool_approval(request):
        pass


async def _open(app: CayuApp) -> list[str]:
    page = await app.session_store.query_pending_actions(PendingActionQuery())
    return [action.session.id for action in page.actions]


async def _asked_or(app: CayuApp, decision: str | None) -> None:
    asked = await _ask(app)
    if decision is not None:
        await _decide(app, asked, decision)


async def _pending(tool: Pay) -> CayuApp:
    app = _app(tool)
    await _asked_or(app, None)
    return app


async def _completed(tool: Pay) -> CayuApp:
    app = _app(tool)
    await _asked_or(app, "approve")
    return app


async def _denied(tool: Pay) -> CayuApp:
    app = _app(tool)
    await _asked_or(app, "deny")
    return app


async def _failed_after_approval(tool: Pay) -> CayuApp:
    tool.fails = True
    return await _completed(tool)


async def _failed_unasked(tool: Pay) -> CayuApp:
    tool.fails = True
    app = _app(tool, policy=StaticToolPolicy())
    await _asked_or(app, None)
    return app


async def _blocked(tool: Pay) -> CayuApp:
    app = _app(tool, policy=StaticToolPolicy(deny={"pay"}))
    await _asked_or(app, None)
    return app


async def _expired(tool: Pay) -> CayuApp:
    app = _app(tool, policy=AlwaysRequireApprovalToolPolicy(expires_in_seconds=0.05))
    asked = await _ask(app)
    await asyncio.sleep(0.2)
    await _decide(app, asked, "approve")
    return app


async def _closed(tool: Pay) -> CayuApp:
    app = _app(tool)
    await _asked_or(app, None)
    await app.close_session(FIRST, reason="Not this month.", closed_by=ADA)
    return app


async def _being_carried_out(tool: Pay) -> CayuApp:
    tool.go.clear()
    app = _app(tool)
    asked = await _ask(app)
    tool.approving = asyncio.create_task(_decide(app, asked, "approve"))
    await tool.entered.wait()
    return app


async def _outcome_unknown(tool: Pay) -> CayuApp:
    """Stopped inside the tool; its session can still be recovered."""

    app = await _being_carried_out(tool)
    tool.approving.cancel()
    await asyncio.gather(tool.approving, return_exceptions=True)
    return app


async def _abandoned(tool: Pay) -> CayuApp:
    """Stopped inside the tool, and given up."""

    app = await _outcome_unknown(tool)
    await app.close_session(FIRST, reason="Nobody knows.", closed_by=ADA)
    return app


# The proposal is priced in dollars, so a budget in another currency stops it.
EUROS = BudgetLimit(max_estimated_cost=1, currency="EUR", pricing=default_price_book())


async def _approved_over_its_budget(tool: Pay) -> CayuApp:
    """Another session spent the budget they share while the approval waited."""

    price = ModelPrice.fixed(
        provider_name=_Provider.name,
        model="spender",
        input_per_million=1000,
        output_per_million=1000,
    )
    book = default_price_book()
    shared = BudgetLimit(
        max_estimated_cost=1,
        scope="app",
        pricing=book.model_copy(update={"prices": (*book.prices, price)}),
    )
    app = _app(tool)
    spends = ModelStreamEvent.completed({"usage": {"input_tokens": 2000, "output_tokens": 2000}})
    app.register_provider(_Provider([[ModelStreamEvent.text_delta("Spent."), spends]]))
    app.register_agent(AgentSpec(name="spender", model="spender", provider_name=_Provider.name))
    asked = await _ask(app, budget_limits=(shared,))
    request = RunRequest(
        agent_name="spender", messages=[Message.text("user", "go")], budget_limits=(shared,)
    )
    await _drain(app.run(request))
    await _decide(app, asked, "approve")
    return app


async def _never_asked(tool: Pay) -> CayuApp:
    app = _app(tool)
    await _ask(app, budget_limits=(EUROS,))
    return app


async def _failed_before_asking(tool: Pay) -> CayuApp:
    async def broken(self, request):
        raise RuntimeError("process ran out of memory")
        yield

    app = _app(tool)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ToolCallProposalProvider, "stream", broken)
        await _ask(app)
    return app


async def _failed_without_an_environment(tool: Pay) -> CayuApp:
    class Unavailable(EnvironmentFactory):
        async def create(self, request):
            raise RuntimeError("no machine is free")

    app = _app(tool)
    app.register_environment_factory(EnvironmentSpec(name="office"), Unavailable(), default=True)
    await _ask(app)
    return app


QUESTION = ("payer", "ask_user", {"question": "Which one?"})
SLEEP = ("payer", "sleep_until", {"duration_seconds": 3600})
DELEGATE = ("payer", "subagent", {"agent": "child", "task": "wait"})


def _pausing(*tools: Tool) -> CayuApp:
    app = CayuApp(
        session_store=InMemorySessionStore(), task_store=InMemoryTaskStore(), enable_logging=False
    )
    app.register_agent(AgentSpec(name="payer", model="unused"), tools=list(tools))
    return app


async def _asks_a_question(tool: Pay) -> CayuApp:
    app = _pausing(UserInputTool())
    await _ask(app, call=QUESTION)
    return app


async def _sleeps(tool: Pay) -> CayuApp:
    app = _pausing(SleepUntilTool())
    await _ask(app, call=SLEEP)
    return app


async def _waits_on_a_child(tool: Pay) -> CayuApp:
    app = CayuApp(
        session_store=InMemorySessionStore(), task_store=InMemoryTaskStore(), enable_logging=False
    )
    app.register_provider(_Provider([_sleep(3600)]), default=True)
    app.register_agent(AgentSpec(name="child", model="test"), tools=[SleepUntilTool()])
    delegate = SubagentTool(
        app,
        agents={"child": SubagentSpec(agent_name="child", mode="foreground")},
        execution_profile_identity=_identity("delegate"),
    )
    app.register_agent(AgentSpec(name="payer", model="unused"), tools=[delegate])
    await _ask(app, call=DELEGATE)
    return app


async def _stop(app: CayuApp) -> None:
    await _drain(app.interrupt_session(InterruptSessionRequest(session_id=FIRST, reason="Stop.")))
    # The stop is still open until the stopping process has looked for the session's children.
    assert await app.drain_background_interruptions()


async def _stopped_while_waiting(tool: Pay) -> CayuApp:
    app = await _pending(tool)
    await _stop(app)
    return app


class _SlowPolicy(AlwaysRequireApprovalToolPolicy):
    """Takes until ``go`` to decide the first call."""

    def __init__(self) -> None:
        super().__init__(tools=["pay"])
        self.entered, self.go = asyncio.Event(), asyncio.Event()

    async def authorize(self, request):
        self.entered.set()
        await self.go.wait()
        return await super().authorize(request)


async def _ended_while_policy_decides(tool: Pay, end) -> CayuApp:
    policy = _SlowPolicy()
    app = _app(tool, policy=policy)
    asking = asyncio.create_task(_ask(app))
    await policy.entered.wait()
    await end(app, asking)
    policy.go.set()
    await asyncio.gather(asking, return_exceptions=True)
    return app


async def _stopped_while_policy_decides(tool: Pay) -> CayuApp:
    async def stop(app, asking):
        await _stop(app)

    return await _ended_while_policy_decides(tool, stop)


async def _cancelled_while_policy_decides(tool: Pay) -> CayuApp:
    async def cancel(app, asking):
        asking.cancel()
        await asyncio.wait([asking])

    return await _ended_while_policy_decides(tool, cancel)


async def _over_its_limit(tool: Pay, decision: str) -> CayuApp:
    app = _app(tool)
    asked = await _ask(app, limits=RunLimits(max_elapsed_seconds=3600, scope="session"))
    clock = app._run_limit_controller._clock
    app._run_limit_controller._clock = lambda: datetime.now(UTC) + timedelta(hours=2)
    await _decide(app, asked, decision)
    app._run_limit_controller._clock = clock
    return app


async def _approved_over_its_limit(tool: Pay) -> CayuApp:
    return await _over_its_limit(tool, "approve")


async def _denied_over_its_limit(tool: Pay) -> CayuApp:
    return await _over_its_limit(tool, "deny")


async def _past_its_deadline(tool: Pay) -> CayuApp:
    app = _app(tool)
    await _ask(
        app,
        execution_deadline=ExecutionDeadline(expires_at=datetime.now(UTC) + timedelta(hours=1)),
    )
    session = await app.session_store.load(FIRST)
    await app.session_store.replace_execution_deadline(
        FIRST,
        ExecutionDeadline(expires_at=datetime.now(UTC) + timedelta(seconds=0.2)),
        expected_session_instance_id=session.instance_id,
        expected_run_epoch=session.run_epoch,
    )
    await asyncio.sleep(0.3)
    return app


async def _denied_past_its_deadline(tool: Pay) -> CayuApp:
    app = await _past_its_deadline(tool)
    await _decide(app, await app.read_tool_call_proposal(FIRST), "deny")
    return app


# How the first proposal ended, and whether the subject is asked about again: by default,
# and when the caller always says yes.
CASES = [
    (_pending, Status.PENDING_APPROVAL, False, False),
    (_completed, Status.COMPLETED, False, False),
    (_denied, Status.DENIED, False, False),
    (_failed_after_approval, Status.FAILED, False, True),
    (_failed_unasked, Status.FAILED, True, True),
    (_blocked, Status.BLOCKED, True, True),
    (_expired, Status.EXPIRED, True, True),
    (_closed, Status.CLOSED, True, True),
    (_being_carried_out, Status.UNSETTLED, False, False),
    (_outcome_unknown, Status.UNSETTLED, False, False),
    (_abandoned, Status.UNSETTLED, False, True),
    (_never_asked, Status.UNSETTLED, True, True),
    (_failed_before_asking, Status.UNSETTLED, True, True),
    (_failed_without_an_environment, Status.UNSETTLED, True, True),
    (_asks_a_question, Status.UNSETTLED, False, False),
    (_sleeps, Status.UNSETTLED, False, False),
    (_waits_on_a_child, Status.UNSETTLED, False, False),
    (_stopped_while_waiting, Status.UNSETTLED, True, True),
    (_stopped_while_policy_decides, Status.FAILED, True, True),
    (_cancelled_while_policy_decides, Status.FAILED, True, True),
    (_approved_over_its_limit, Status.FAILED, False, True),
    (_approved_over_its_budget, Status.FAILED, False, True),
    (_denied_over_its_limit, Status.DENIED, False, False),
    (_denied_past_its_deadline, Status.DENIED, False, False),
]
CALLS = {_asks_a_question: QUESTION, _sleeps: SLEEP, _waits_on_a_child: DELEGATE}


def test_the_cases_cover_every_status() -> None:
    assert {status for _, status, _, _ in CASES} == set(ToolCallProposalStatus)


@pytest.mark.parametrize("answer", ["default", "yes", "no"])
@pytest.mark.parametrize(
    ("reach", "status", "by_default", "when_told"), CASES, ids=[c[0].__name__[1:] for c in CASES]
)
def test_what_each_status_means_for_the_next_pass(
    reach, status, by_default, when_told, answer
) -> None:
    async def scenario():
        tool = Pay()
        app = await reach(tool)
        call = CALLS.get(reach)
        row = _Subject.of(*call[:2], "invoice-7") if call else ROW
        first = await app.read_tool_call_proposal(row.session_id(1))
        consulted = []

        def ask_again(outcome):
            consulted.append(outcome)
            return answer == "yes"

        option = {} if answer == "default" else {"ask_again": ask_again}
        current = await _ask(app, call=call, **option)
        open_now = await _open(app)
        tool.go.set()
        await app.aclose()
        return row, first, consulted, current, open_now

    row, first, consulted, current, open_now = asyncio.run(scenario())
    assert first.status is status
    again = {"default": by_default, "yes": when_told, "no": False}[answer]
    assert row.number(current.session_id) == (2 if again else 1)
    if not again:
        assert current == first
    # A child session's own wake is no question about the subject.
    assert len([sid for sid in open_now if sid.startswith(row.prefix)]) <= 1
    # What waits, is under way, is done or was denied is never the caller's to ask again.
    expected = [first] if when_told and answer != "default" else []
    assert consulted == expected


@pytest.mark.store_semantics
@pytest.mark.parametrize(
    "reach", [_stopped_while_waiting, _never_asked, _failed_before_asking, _past_its_deadline]
)
def test_a_record_this_version_does_not_know_leaves_the_proposal_alone(
    session_store_case, reach, monkeypatch
) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        monkeypatch.setitem(globals(), "InMemorySessionStore", lambda: store)
        app = await reach(Pay())
        await store.transform_checkpoint(
            FIRST, lambda _, checkpoint: {**checkpoint, "work_of_a_later_version": {"open": True}}
        )
        before = await store.load(FIRST), await app.read_tool_call_proposal(FIRST)
        current = await _ask(app, ask_again=lambda outcome: True)
        after = await store.load(FIRST), await app.read_tool_call_proposal(FIRST)
        sessions = (await store.list_sessions()).sessions
        await app.aclose()
        await _close_store(store)
        return before, current, after, len(sessions)

    before, current, after, sessions = asyncio.run(scenario())
    assert before == after and current == before[1] and sessions == 1


def test_a_failure_after_the_wait_counts_as_answered_without_a_recorded_decision() -> None:
    waited = ToolCallProposalOutcome(
        session_id=FIRST, status=Status.FAILED, tool_call_id="call", approval_id="approval"
    )
    assert not _unanswered(waited)
    assert _unanswered(waited.model_copy(update={"approval_id": None}))


def test_a_deadline_that_passed_while_it_waited_is_a_refusal() -> None:
    async def scenario():
        app = await _past_its_deadline(Pay())
        asked = await _ask(app, ask_again=lambda outcome: False)
        first = await app.read_tool_call_proposal(FIRST)
        await app.aclose()
        return asked, first

    asked, first = asyncio.run(scenario())
    assert asked.session_id == SECOND and asked.status is Status.PENDING_APPROVAL
    assert first.status is Status.CLOSED and "deadline passed" in first.reason


def _copy_after_each_write(app: CayuApp, path: Path) -> list[Path]:
    """Copies of the database: what a process that died after each write leaves."""

    store, copies = app._runtime_session_store, []

    def copying(write):
        async def written(*args, **kwargs):
            result = await write(*args, **kwargs)
            copy = path.with_name(f"copy-{len(copies)}.sqlite")
            with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(copy)) as into:
                source.backup(into)
            copies.append(copy)
            return result

        return written

    for name, method in inspect.getmembers(store, inspect.iscoroutinefunction):
        if name.startswith(("publish", "append", "transition", "apply", "compare", "claim")):
            setattr(store, name, copying(method))
    return copies


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_a_decision_whose_process_died_is_never_closed_or_asked_again(
    decision, tmp_path: Path
) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _app(Pay(), SQLiteSessionStore(path))
        asked = await _ask(app)
        copies = _copy_after_each_write(app, path)
        await _decide(app, asked, decision)
        await app.aclose()
        seen = []
        for copy in copies:
            # Another build, which couldn't run an approved call.
            app = _app(PayV2(), SQLiteSessionStore(copy))
            claimed = APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY in (
                await app.session_store.load_checkpoint(FIRST)
            )
            current = await _ask(app, ask_again=lambda outcome: outcome.decided_at is None)
            seen.append((claimed, current.session_id, current.status))
            await app.aclose()
        return seen

    seen = asyncio.run(scenario())
    assert any(claimed for claimed, _, _ in seen)
    assert {session_id for _, session_id, _ in seen} == {FIRST}
    assert Status.CLOSED not in {status for _, _, status in seen}


@pytest.mark.parametrize("answer", [None, lambda outcome: False])
def test_a_proposal_this_build_cannot_run_is_closed_and_asked_again(answer, tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        old = _app(Pay(), SQLiteSessionStore(path))
        await _ask(old)
        await old.aclose()
        tool = PayV2()
        app = _app(tool, SQLiteSessionStore(path))
        refusal = (await app.read_tool_call_proposal(FIRST)).approval_refusal
        asked = await _ask(app, ask_again=answer)
        first = await app.read_tool_call_proposal(FIRST)
        same = await _ask(app, ask_again=answer)
        waiting = await _open(app)
        await _decide(app, asked, "approve")
        done = await _ask(app)
        await app.aclose()
        return refusal, first, asked, same, waiting, done, tool.paid

    refusal, first, asked, same, waiting, done, paid = asyncio.run(scenario())
    assert refusal and first.status is Status.CLOSED and first.reason == refusal
    assert asked.session_id == SECOND and asked.approval_refusal is None
    assert same == asked and waiting == [asked.session_id]
    assert done.status is Status.COMPLETED and done.session_id == asked.session_id
    assert paid == [{"amount": 7}]


@pytest.mark.parametrize("died", ["before the proposal", "inside the close"])
def test_a_process_that_died_while_asking_again_leaves_it_to_the_next(
    died, tmp_path: Path, monkeypatch
) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        old = _app(Pay(), SQLiteSessionStore(path))
        await _ask(old)
        await old.aclose()
        dying = _app(PayV2(), SQLiteSessionStore(path))

        async def dies(*args, **kwargs):
            raise RuntimeError("process died")

        if died == "inside the close":
            # The session is closed, and nothing has said so yet.
            monkeypatch.setattr(dying._session_abandonment, "_finish", dies)
        else:
            monkeypatch.setattr(dying, "propose_tool_call", dies)
        with pytest.raises(RuntimeError, match="process died"):
            await _ask(dying)
        assert await _open(dying) == []
        await dying.aclose()
        app = _app(PayV2(), SQLiteSessionStore(path))
        # Asking again was settled when it was closed, so nobody is consulted.
        asked = await _ask(app, ask_again=lambda outcome: False)
        waiting = await _open(app)
        await app.aclose()
        return asked, waiting

    asked, waiting = asyncio.run(scenario())
    assert asked.status is Status.PENDING_APPROVAL
    assert waiting == [asked.session_id] == [SECOND]


def test_a_cut_off_close_of_a_call_nobody_was_asked_about_is_finished(monkeypatch) -> None:
    async def scenario():
        app = await _never_asked(Pay())

        async def dies(*args, **kwargs):
            raise RuntimeError("process died")

        with monkeypatch.context() as patch:
            patch.setattr(app._session_abandonment, "_finish", dies)
            with pytest.raises(RuntimeError, match="process died"):
                await _ask(app)
        first = await app.read_tool_call_proposal(FIRST)
        asked = await _ask(app, ask_again=lambda outcome: False)
        await app.aclose()
        return first, asked

    first, asked = asyncio.run(scenario())
    assert first.status is Status.CLOSED and first.closed_by.source is ResolutionActorSource.SYSTEM
    assert asked.session_id == SECOND and asked.status is Status.PENDING_APPROVAL


@pytest.mark.store_semantics
def test_an_approval_raised_after_the_proposal_was_read_is_not_withdrawn(
    session_store_case,
) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        app = _app(Pay(), store)
        asked = await _ask(app)
        read, stale = app.read_tool_call_proposal, []

        async def read_too_early(session_id):
            current = await read(session_id)
            if not stale:
                stale.append(ToolCallProposalOutcome(session_id=FIRST, status=Status.UNSETTLED))
                return stale[0]
            return current

        app.read_tool_call_proposal = read_too_early
        raced = await _ask(app, 9)
        app.read_tool_call_proposal = read
        after, waiting = await _ask(app), await _open(app)
        await app.aclose()
        await _close_store(store)
        return asked, raced, after, waiting

    asked, raced, after, waiting = asyncio.run(scenario())
    assert raced.session_id == FIRST and raced.status is Status.UNSETTLED
    assert after == asked and waiting == [FIRST]


def test_a_persons_close_that_was_cut_off_stays_theirs(monkeypatch) -> None:
    async def scenario():
        app = await _pending(Pay())

        async def dies(*args, **kwargs):
            raise RuntimeError("process died")

        with monkeypatch.context() as patch:
            patch.setattr(app._session_abandonment, "_finish", dies)
            with pytest.raises(RuntimeError, match="process died"):
                await app.close_session(FIRST, reason="Not this month.", closed_by=ADA)
        kept = await _ask(app, ask_again=lambda outcome: False)
        asked = await _ask(app)
        await app.aclose()
        return kept, asked

    kept, asked = asyncio.run(scenario())
    assert kept.status is Status.CLOSED and kept.reason == "Not this month."
    assert kept.closed_by == ADA and asked.session_id == SECOND


@pytest.mark.parametrize("stranded", [False, True])
def test_callers_at_once_raise_one_proposal(stranded: bool, tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        if stranded:
            old = _app(Pay(), SQLiteSessionStore(path))
            await _ask(old)
            await old.aclose()
        apps = [_app(PayV2(), SQLiteSessionStore(path)) for _ in range(3)]
        raced = await asyncio.gather(*(_ask(app) for app in apps for _ in range(2)))
        settled = await _ask(apps[0])
        waiting = await _open(apps[0])
        for app in apps:
            await app.aclose()
        return raced, settled, waiting

    raced, settled, waiting = asyncio.run(scenario())
    current = SECOND if stranded else FIRST
    assert waiting == [current] == [settled.session_id]
    assert settled.status is Status.PENDING_APPROVAL
    assert any(outcome.approval_id == settled.approval_id for outcome in raced)
    for outcome in raced:
        assert outcome.session_id == current
        assert outcome.status in {Status.PENDING_APPROVAL, Status.UNSETTLED}


def _existing_store(case) -> SessionStore:
    kind, folder, dsn = case
    codec = _public_authority_alias_codec()
    if kind == "sqlite":
        return SQLiteSessionStore(folder / "sessions.sqlite", public_authority_alias_codec=codec)
    return _new_postgres_store(dsn, public_authority_alias_codec=codec)


@pytest.mark.store_semantics
@pytest.mark.parametrize("ended", ["deployed", "stopped"])
def test_what_the_knowledge_store_adds_to_an_approval_does_not_hold_it(
    session_store_case, ended
) -> None:
    async def scenario():
        store = await _open_store(session_store_case)

        def app_with(tool: Tool) -> CayuApp:
            app, scope = _app(tool, store), KnowledgeAccessScope.privileged()
            app.register_environment(
                Environment(
                    EnvironmentSpec(name="office"),
                    knowledge_store=InMemoryKnowledgeStore(access_scope=scope),
                    knowledge_access_scope=scope,
                ),
                default=True,
            )
            return app

        old = app_with(Pay())
        await _ask(old)
        assert KNOWLEDGE_RELIANCE_CHECKPOINT_KEY in await store.load_checkpoint(FIRST)
        if ended == "stopped":
            await _stop(old)
        app = app_with(PayV2() if ended == "deployed" else Pay())
        asked, again, waiting = await _ask(app), await _ask(app), await _open(app)
        await _decide(app, asked, "approve")
        done = await _ask(app)
        first = await app.read_tool_call_proposal(FIRST)
        await old.aclose()
        await app.aclose()
        await _close_store(store)
        return first, asked, again, waiting, done

    first, asked, again, waiting, done = asyncio.run(scenario())
    assert first.status is Status.CLOSED and asked.session_id == SECOND
    assert again == asked and waiting == [SECOND] and done.status is Status.COMPLETED


def test_a_stop_that_is_not_finished_is_not_asked_again(monkeypatch, tmp_path: Path) -> None:
    async def scenario():
        looked, finish = asyncio.Event(), asyncio.Event()
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        old, app = _app(Pay(), store), _app(Pay(), store)
        stopper = old._background_interruption_coordinator
        complete = stopper.complete_pending_interruption_cascade

        async def held(*args, **kwargs):
            looked.set()
            await finish.wait()
            return await complete(*args, **kwargs)

        monkeypatch.setattr(stopper, "complete_pending_interruption_cascade", held)
        await _ask(old)
        stopping = asyncio.create_task(_stop(old))
        # Generous for a busy machine: it only has to end when the stop fails.
        await asyncio.wait_for(looked.wait(), timeout=60)
        early, nothing = await _ask(app), await _open(app)
        finish.set()
        await stopping
        asked, waiting = await _ask(app), await _open(app)
        await _decide(app, asked, "approve")
        done = await _ask(app)
        await old.aclose()
        await app.aclose()
        return early, nothing, asked, waiting, done

    early, nothing, asked, waiting, done = asyncio.run(scenario())
    assert (early.session_id, early.status, nothing) == (FIRST, Status.UNSETTLED, [])
    assert asked.session_id == SECOND and waiting == [SECOND]
    assert (done.session_id, done.status) == (SECOND, Status.COMPLETED)


def _asks_in_its_own_process(case, stranded, ready, answers) -> None:
    async def scenario():
        store = _existing_store(case)
        app = _app(PayV2() if stranded else Pay(), store)
        await store.list_sessions()
        ready.wait(60)
        asked = await _ask(app)
        await app.aclose()
        await _close_store(store)
        return asked.session_id

    answers.put(asyncio.run(scenario()))


@pytest.mark.store_semantics
@pytest.mark.parametrize("stranded", [False, True])
def test_processes_at_once_raise_one_proposal(session_store_case, stranded) -> None:
    if session_store_case[0] == "memory":
        pytest.skip("A store in memory belongs to one process.")

    async def prepare():
        store = await _open_store(session_store_case)
        if stranded:
            await _ask(_app(Pay(), store))
        await _close_store(store)

    async def read():
        store = _existing_store(session_store_case)
        waiting = await _open(_app(Pay(), store))
        sessions = {session.id for session in (await store.list_sessions()).sessions}
        await _close_store(store)
        return waiting, sessions

    asyncio.run(prepare())
    context = multiprocessing.get_context("spawn")
    ready, answers = context.Barrier(3), context.Queue()
    callers = [
        context.Process(
            target=_asks_in_its_own_process, args=(session_store_case, stranded, ready, answers)
        )
        for _ in range(3)
    ]
    for caller in callers:
        caller.start()
    answered = [answers.get(timeout=120) for _ in callers]
    for caller in callers:
        caller.join(30)
    waiting, sessions = asyncio.run(read())
    current = SECOND if stranded else FIRST
    assert answered == [current] * 3 and waiting == [current]
    assert sessions == ({FIRST, SECOND} if stranded else {FIRST})


def test_a_proposal_replaced_while_it_is_read_is_not_the_answer(tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        await _ask(_app(Pay(), SQLiteSessionStore(path)))
        slow, other = (_app(PayV2(), SQLiteSessionStore(path)) for _ in range(2))
        compare = slow._compare_session_execution_profile

        async def replaced_first(*args, **kwargs):
            slow._compare_session_execution_profile = compare
            assert (await _ask(other)).session_id == SECOND
            return await compare(*args, **kwargs)

        slow._compare_session_execution_profile = replaced_first
        assert (await _ask(slow)).session_id == SECOND
        assert await _open(slow) == [SECOND]

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_a_decision_made_before_the_close_wins(decision, tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        tool = Pay()
        old = _app(tool, SQLiteSessionStore(path))
        asked = await _ask(old)
        app = _app(PayV2(), SQLiteSessionStore(path))
        abandonment = app._session_abandonment
        close = abandonment.close_unanswered

        async def answered_first(*args, **kwargs):
            await _decide(old, asked, decision)
            return await close(*args, **kwargs)

        abandonment.close_unanswered = answered_first
        current = await _ask(app)
        abandonment.close_unanswered = close
        again = await _ask(app)
        sessions = (await app.session_store.list_sessions()).sessions
        await old.aclose()
        await app.aclose()
        return current, again, len(sessions), tool.paid

    current, again, sessions, paid = asyncio.run(scenario())
    assert current == again and current.session_id == FIRST and sessions == 1
    assert current.status is (Status.COMPLETED if decision == "approve" else Status.DENIED)
    assert current.decided_by == ADA and len(paid) == (decision == "approve")


def test_a_decision_made_after_the_close_is_refused(tmp_path: Path) -> None:
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        tool = Pay()
        old = _app(tool, SQLiteSessionStore(path))
        asked = await _ask(old)
        app = _app(PayV2(), SQLiteSessionStore(path))
        current = await _ask(app)
        with pytest.raises(SessionClosedConflict):
            await _decide(old, asked, "approve")
        first = await app.read_tool_call_proposal(FIRST)
        await old.aclose()
        await app.aclose()
        return current, first, tool.paid

    current, first, paid = asyncio.run(scenario())
    assert current.session_id == SECOND
    assert first.status is Status.CLOSED and first.decided_by is None and paid == []


def test_other_arguments_wait_until_the_subject_is_asked_about_again() -> None:
    async def scenario():
        tool = Pay()
        app = _app(tool)
        asked = await _ask(app, 7)
        same = await _ask(app, 8)
        await app.close_session(FIRST, reason="The amount changed.", closed_by=ADA)
        changed = await _ask(app, 8)
        await _decide(app, changed, "approve")
        await app.aclose()
        return asked, same, changed, tool.paid

    asked, same, changed, paid = asyncio.run(scenario())
    assert same == asked and changed.session_id == SECOND
    assert paid == [{"amount": 8}]


def _guide_block(function_name: str) -> dict:
    guide = Path(cayu.__file__).parent / "guides" / "long-running.md"
    [example] = [
        block
        for block in re.findall(r"```python\n(.*?)```", guide.read_text("utf-8"), re.DOTALL)
        if f"async def {function_name}(" in block
    ]
    names: dict = {}
    exec(compile(example, "long-running", "exec"), names)
    return names


def test_the_guides_example_asks_once_and_again_after_a_change(tmp_path: Path) -> None:
    names = _guide_block("propose_payment")

    def invoices(tool: type[Pay]) -> CayuApp:
        class PayInvoice(tool):
            spec = tool.spec.model_copy(update={"name": "pay_invoice", "input_schema": {}})

        app = CayuApp(session_store=SQLiteSessionStore(tmp_path / "s.db"), enable_logging=False)
        app.register_agent(
            AgentSpec(name="invoices", model="unused"),
            tools=[PayInvoice()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay_invoice"]),
        )
        return app

    async def scenario():
        asked = []
        for tool in (Pay, Pay, PayV2):
            app = invoices(tool)
            asked.append(await names["propose_payment"](app, "7"))
            await app.aclose()
        return asked

    asked = asyncio.run(scenario())
    row = _Subject.of("invoices", "pay_invoice", "pay-7")
    assert [row.number(outcome.session_id) for outcome in asked] == [1, 1, 2]
    assert {outcome.status for outcome in asked} == {Status.PENDING_APPROVAL}


def _costs_app(path: Path, tool_cls: type[Pay] = Pay) -> tuple[CayuApp, Pay]:
    class FileRecommendation(tool_cls):
        spec = tool_cls.spec.model_copy(update={"name": "file_recommendation", "input_schema": {}})

    tool = FileRecommendation()
    app = CayuApp(session_store=SQLiteSessionStore(path), enable_logging=False)
    app.register_agent(
        AgentSpec(name="costs", model="unused"),
        tools=[tool],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["file_recommendation"]),
    )
    return app, tool


class _RevisionRecords:
    def __init__(self, revision: int) -> None:
        self.revision = revision

    async def current_revision(self, recommendation_id: str) -> int:
        return self.revision


@pytest.mark.parametrize("first_to_propose", ["rev1", "rev2"])
def test_the_guides_replacement_example_leaves_one_waiting_across_overlapping_passes(
    first_to_propose: str, tmp_path: Path
) -> None:
    names = _guide_block("propose_filing")
    propose_filing = names["propose_filing"]
    rev1_id = _Subject.of("costs", "file_recommendation", "filing-rec-1-r1").session_id(1)
    rev2_id = _Subject.of("costs", "file_recommendation", "filing-rec-1-r2").session_id(1)

    async def scenario():
        path = tmp_path / "overlap.db"
        records = _RevisionRecords(revision=1)
        app1, _ = _costs_app(path)
        app2, _ = _costs_app(path)
        first_proposed, second_proposed = asyncio.Event(), asyncio.Event()

        def gate(app: CayuApp, *, is_first: bool, commit_rev2: bool) -> None:
            propose = app.propose_tool_call_once

            async def gated(*args, **kwargs):
                if not is_first:
                    await first_proposed.wait()
                if commit_rev2:
                    records.revision = 2
                outcome = await propose(*args, **kwargs)
                if is_first:
                    first_proposed.set()
                    await second_proposed.wait()
                else:
                    second_proposed.set()
                return outcome

            app.propose_tool_call_once = gated

        gate(app1, is_first=first_to_propose == "rev1", commit_rev2=False)
        gate(app2, is_first=first_to_propose == "rev2", commit_rev2=True)

        r1, r2 = await asyncio.gather(
            propose_filing(app1, records, "rec-1", 1, {"savings": 100}),
            propose_filing(app2, records, "rec-1", 2, {"savings": 200}),
        )
        waiting = await _open(app2)
        rev1_after = await app2.read_tool_call_proposal(rev1_id)
        rev2_after = await app2.read_tool_call_proposal(rev2_id)
        # A stale pass for revision 1 keeps it closed instead of reopening it.
        stale = await propose_filing(app2, records, "rec-1", 1, {"savings": 100})
        waiting_after_stale = await _open(app2)
        await app1.aclose()
        await app2.aclose()
        return r1, r2, waiting, rev1_after, rev2_after, stale, waiting_after_stale

    r1, r2, waiting, rev1_after, rev2_after, stale, waiting_after_stale = asyncio.run(scenario())
    assert waiting == [rev2_id] and waiting_after_stale == [rev2_id]
    assert r1.session_id == rev1_id and r2.session_id == rev2_id
    assert rev1_after.status is Status.CLOSED and rev1_after.closed_by == names["SCANNER"]
    assert rev2_after.status is Status.PENDING_APPROVAL
    assert stale.session_id == rev1_id and stale.status is Status.CLOSED


def test_the_guides_replacement_example_handles_slow_pass_restart_and_approval_race(
    tmp_path: Path,
) -> None:
    names = _guide_block("propose_filing")
    propose_filing = names["propose_filing"]
    rev1_row = _Subject.of("costs", "file_recommendation", "filing-rec-1-r1")
    rev2_row = _Subject.of("costs", "file_recommendation", "filing-rec-1-r2")
    rev1_id, rev2_id = rev1_row.session_id(1), rev2_row.session_id(1)

    # 1. Slow pass asks for revision 1 for the first time after revision 2 was proposed.
    async def slow_pass():
        path = tmp_path / "slow.db"
        records = _RevisionRecords(revision=2)
        app, _ = _costs_app(path)
        r2 = await propose_filing(app, records, "rec-1", 2, {"savings": 200})
        r1 = await propose_filing(app, records, "rec-1", 1, {"savings": 100})
        waiting = await _open(app)
        await app.aclose()
        return r1, r2, waiting

    r1, r2, waiting = asyncio.run(slow_pass())
    assert waiting == [rev2_id]
    assert r2.session_id == rev2_id and r2.status is Status.PENDING_APPROVAL
    assert r1.session_id == rev1_id and r1.status is Status.CLOSED
    assert r1.closed_by == names["SCANNER"]

    # 2. A new app on the same SQLite file between proposing and closing, followed by another pass.
    async def restart_between_propose_and_close():
        path = tmp_path / "restart.db"
        records = _RevisionRecords(revision=1)
        app1, _ = _costs_app(path)
        await propose_filing(app1, records, "rec-1", 1, {"savings": 100})
        records.revision = 2

        async def worker_dies(*args, **kwargs):
            raise RuntimeError("worker died")

        app1.close_session = worker_dies
        with pytest.raises(RuntimeError, match="worker died"):
            await propose_filing(app1, records, "rec-1", 2, {"savings": 200})
        both_waiting = await _open(app1)
        await app1.aclose()

        app2, _ = _costs_app(path)
        r2_after = await propose_filing(app2, records, "rec-1", 2, {"savings": 200})
        waiting_after = await _open(app2)
        rev1_after = await app2.read_tool_call_proposal(rev1_id)
        await app2.aclose()

        # A deploy that makes revision 2's waiting proposal unapprovable still asks again.
        app3, _ = _costs_app(path, tool_cls=PayV2)
        reasked = await propose_filing(app3, records, "rec-1", 2, {"savings": 200})
        waiting_after_deploy = await _open(app3)
        await app3.aclose()
        return both_waiting, r2_after, waiting_after, rev1_after, reasked, waiting_after_deploy

    (
        both_waiting,
        r2_after,
        waiting_after,
        rev1_after,
        reasked,
        waiting_after_deploy,
    ) = asyncio.run(restart_between_propose_and_close())
    assert set(both_waiting) == {rev1_id, rev2_id}
    assert waiting_after == [rev2_id]
    assert r2_after.session_id == rev2_id and r2_after.status is Status.PENDING_APPROVAL
    assert rev1_after.status is Status.CLOSED and rev1_after.closed_by == names["SCANNER"]
    assert (
        reasked.session_id == rev2_row.session_id(2) and reasked.status is Status.PENDING_APPROVAL
    )
    assert waiting_after_deploy == [rev2_row.session_id(2)]

    # 3. A person approves revision 1 just before it is closed.
    async def approved_just_before_close():
        path = tmp_path / "approve-race.db"
        records = _RevisionRecords(revision=1)
        app, tool = _costs_app(path)
        asked_r1 = await propose_filing(app, records, "rec-1", 1, {"savings": 100})
        records.revision = 2
        close = app.close_session
        close_attempted = False

        async def approve_first(session_id, **kwargs):
            nonlocal close_attempted
            close_attempted = True
            if session_id == rev1_id:
                await _decide(app, asked_r1, "approve")
            return await close(session_id, **kwargs)

        app.close_session = approve_first
        r2_outcome = await propose_filing(app, records, "rec-1", 2, {"savings": 200})
        r1_after = await app.read_tool_call_proposal(rev1_id)
        waiting_after = await _open(app)
        await app.aclose()
        return close_attempted, r1_after, r2_outcome, waiting_after, tool.paid

    close_attempted, r1_after, r2_outcome, waiting_after, paid = asyncio.run(
        approved_just_before_close()
    )
    assert close_attempted
    assert r1_after.status is Status.COMPLETED and r1_after.decision == "approved"
    assert r1_after.decided_by == ADA and paid == [{"savings": 100}]
    assert r2_outcome.session_id == rev2_id and r2_outcome.status is Status.PENDING_APPROVAL
    assert waiting_after == [rev2_id]

    # 4. Unrelated sessions sharing the recommendation label (or lacking a revision label) stay open.
    async def unrelated_sessions_untouched():
        path = tmp_path / "scoped.db"
        records = _RevisionRecords(revision=1)
        app, _ = _costs_app(path)
        await propose_filing(app, records, "rec-1", 1, {"savings": 100})
        unrelated_no_workflow = await app.propose_tool_call_once(
            "costs",
            "file_recommendation",
            {"savings": 50},
            subject="other-workflow-rec-1",
            labels={"recommendation": "rec-1"},
        )
        unrelated_other_workflow = await app.propose_tool_call_once(
            "costs",
            "file_recommendation",
            {"savings": 75},
            subject="other-workflow-rev-rec-1",
            labels={"workflow": "other-workflow", "recommendation": "rec-1", "revision": "0"},
        )
        same_workflow_no_revision = await app.propose_tool_call_once(
            "costs",
            "file_recommendation",
            {"savings": 25},
            subject="costs-filing-note-rec-1",
            labels={"workflow": "costs-filing", "recommendation": "rec-1"},
        )
        records.revision = 2
        r2_outcome = await propose_filing(app, records, "rec-1", 2, {"savings": 200})
        r1_after = await app.read_tool_call_proposal(rev1_id)
        waiting_after = await _open(app)
        await app.aclose()
        return (
            unrelated_no_workflow.session_id,
            unrelated_other_workflow.session_id,
            same_workflow_no_revision.session_id,
            r1_after,
            r2_outcome,
            waiting_after,
        )

    (
        no_wf_id,
        other_wf_id,
        no_rev_id,
        r1_after,
        r2_outcome,
        waiting_after,
    ) = asyncio.run(unrelated_sessions_untouched())
    assert r1_after.status is Status.CLOSED and r1_after.closed_by == names["SCANNER"]
    assert r2_outcome.session_id == rev2_id and r2_outcome.status is Status.PENDING_APPROVAL
    assert set(waiting_after) == {rev2_id, no_wf_id, other_wf_id, no_rev_id}


async def _past_deadline_with(store, **fields) -> tuple[Tool, CayuApp, InMemoryTaskStore]:
    """A question that waits, and can't be approved any more or, with these fields, denied."""

    tool, tasks = Pay(), InMemoryTaskStore()
    app = CayuApp(session_store=store, task_store=tasks, enable_logging=False)
    app.register_environment(Environment(spec=EnvironmentSpec(name="office")))
    app.register_agent(
        AgentSpec(name="payer", model="unused"),
        tools=[tool],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay"]),
    )
    asked = await _ask(app, execution_deadline=ExecutionDeadline.after(3600), **fields)
    if "environment_name" not in fields:
        await tasks.create_task(TaskCreate(type="follow-up", task_id="open", session_id=FIRST))
    session = await store.load(FIRST)
    await store.replace_execution_deadline(
        FIRST,
        ExecutionDeadline.after(0.2),
        expected_session_instance_id=session.instance_id,
        expected_run_epoch=session.run_epoch,
    )
    await asyncio.sleep(0.3)
    for decision in ("approve", "deny"):
        with pytest.raises(ExecutionDeadlineExceeded):
            await _decide(app, asked, decision)
    return tool, app, tasks


@pytest.mark.store_semantics
@pytest.mark.parametrize("died", [None, "before the proposal", "inside the close"])
def test_a_stuck_question_with_an_environment_is_closed_and_asked_once(
    session_store_case, monkeypatch, died
) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        tool, app, _ = await _past_deadline_with(store, environment_name="office")
        if died is not None:

            async def dies(*args, **kwargs):
                raise RuntimeError("process died")

            with monkeypatch.context() as patch:
                if died == "inside the close":
                    patch.setattr(app._session_abandonment, "_finish", dies)
                else:
                    patch.setattr(app, "propose_tool_call", dies)
                with pytest.raises(RuntimeError, match="process died"):
                    await _ask(app, environment_name="office")
            assert await _open(app) == []
        raced = await asyncio.gather(*(_ask(app, environment_name="office") for _ in range(3)))
        settled = await _ask(app, environment_name="office")
        first, waiting = await app.read_tool_call_proposal(FIRST), await _open(app)
        sessions = {session.id for session in (await store.list_sessions()).sessions}
        await app.aclose()
        await _close_store(store)
        return first, raced, settled, waiting, sessions, tool.paid

    first, raced, settled, waiting, sessions, paid = asyncio.run(scenario())
    assert first.status is Status.CLOSED and "deadline passed" in first.reason
    assert waiting == [SECOND] and sessions == {FIRST, SECOND} and paid == []
    assert settled.session_id == SECOND and settled.status is Status.PENDING_APPROVAL
    assert {outcome.session_id for outcome in raced} == {SECOND}


@pytest.mark.store_semantics
def test_a_stuck_question_with_an_unfinished_task_is_returned(session_store_case) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        _, app, tasks = await _past_deadline_with(store)
        stuck = await asyncio.gather(*(_ask(app) for _ in range(3)))
        waiting = await _open(app)
        sessions = {session.id for session in (await store.list_sessions()).sessions}
        # Once the task ended, the same call gets out of it.
        await tasks.cancel_task("open")
        asked = await _ask(app)
        after = await _open(app)
        await app.aclose()
        await _close_store(store)
        return stuck, waiting, sessions, asked, after

    stuck, waiting, sessions, asked, after = asyncio.run(scenario())
    for outcome in stuck:
        assert outcome.session_id == FIRST and outcome.status is Status.PENDING_APPROVAL
        assert "deadline passed" in outcome.approval_refusal
    assert waiting == [FIRST] and sessions == {FIRST}
    assert asked.session_id == SECOND and after == [SECOND]


def test_a_subject_belongs_to_one_agent_and_tool_and_names_only_its_own_sessions() -> None:
    async def scenario():
        app = _app(Pay(), policy=StaticToolPolicy(deny={"pay"}))
        app.register_agent(
            AgentSpec(name="other", model="unused"),
            tools=[Pay()],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
        subjects = ("a", "a.ask-2", "a-n19", "a%", "a_", "räksmörgås", "請求書", "A", "a ")
        for _ in range(2):
            asked = [(await _ask(app, subject=subject)).session_id for subject in subjects]
        other = await app.propose_tool_call_once("other", "pay", {"amount": 7}, subject="a")
        for subject in ("", " ", 7):
            with pytest.raises(ValueError, match="subject"):
                await _ask(app, subject=subject)
        for owned in ({"session_id": "mine"}, {"task_id": "task-1"}):
            with pytest.raises(ValueError, match=next(iter(owned))):
                await _ask(app, **owned)
        with pytest.raises(KeyError):
            await app.propose_tool_call_once("nobody", "pay", subject="a")
        await app.aclose()
        return subjects, asked, other

    subjects, asked, other = asyncio.run(scenario())
    assert asked == [_Subject.of("payer", "pay", subject).session_id(2) for subject in subjects]
    assert len({session_id[:-3] for session_id in asked}) == len(subjects)
    assert other.session_id == _Subject.of("other", "pay", "a").session_id(1)


def test_the_text_order_of_the_ids_is_the_order_of_their_numbers() -> None:
    numbers = [*range(1, 1200), 10**8 - 1, 10**8, 10**9 - 1]
    ids = [ROW.session_id(number) for number in numbers]
    assert ids == sorted(ids) and [ROW.number(session_id) for session_id in ids] == numbers
    for other in ("", "n", "n1", "n29", "n110", "n9", "n991", "n2100", "n19x", "n1\uff19", "o"):
        assert ROW.number(ROW.prefix + other) is None
    # Behind a digit count of 10 the text order would break.
    with pytest.raises(ValueError, match="999999999"):
        ROW.session_id(10**9)


def test_the_subject_is_the_title_of_its_sessions_and_holds_no_secret() -> None:
    async def scenario():
        store = InMemorySessionStore()
        app = _app(Pay(), store)
        titles = []
        for subject, fields in (
            ("invoice-7", {}),
            ("invoice 8\nof\x1fAda", {}),
            ("x" * 300, {}),
            ("invoice-9", {"title": "Pay Ada"}),
        ):
            asked = await _ask(app, subject=subject, **fields)
            # A later pass with the same title reads it back.
            assert await _ask(app, subject=subject, **fields) == asked
            titles.append((await store.load(asked.session_id)).metadata["cayu:title"])
        await app.aclose()
        app = CayuApp(
            session_store=InMemorySessionStore(),
            enable_logging=False,
            secret_redactor=SecretRedactor("canary value"),
        )
        app.register_agent(AgentSpec(name="payer", model="unused"), tools=[Pay()])
        for secret in ("pay canary value", "pay canary\nvalue"):
            with pytest.raises(ValueError, match="registered secret") as refused:
                await _ask(app, subject=secret)
            assert "canary" not in str(refused.value)
        sessions = (await app.session_store.list_sessions()).sessions
        await app.aclose()
        return titles, sessions

    titles, sessions = asyncio.run(scenario())
    assert titles == ["invoice-7", "invoice 8 of Ada", "x" * 256, "Pay Ada"] and sessions == []


def test_the_latest_of_many_is_found_whatever_was_deleted() -> None:
    async def scenario():
        app = _app(Pay(), policy=StaticToolPolicy(deny={"pay"}))
        for _ in range(12):
            await _ask(app)
        store, reads = app.session_store, []
        last_numbered = store.load_last_numbered_session

        async def counted(prefix, *, before=None):
            reads.append(before)
            return await last_numbered(prefix, before=before)

        store.load_last_numbered_session = counted

        async def current() -> int | None:
            return ROW.number((await _ask(app, ask_again=lambda outcome: False)).session_id)

        found = [await current()]
        for number in (1, 2, 7, 11):
            await store.delete_session(ROW.session_id(number))
        found.append(await current())
        looked = len(reads)
        # Without the last one, an older answer is the latest there is.
        await store.delete_session(ROW.session_id(12))
        found.append(await current())
        asked = await _ask(app)
        await app.aclose()
        return found, looked, asked

    found, looked, asked = asyncio.run(scenario())
    assert found == [12, 12, 10] and looked == 2
    assert asked.session_id == ROW.session_id(11)


def test_a_session_that_took_an_id_is_passed_over() -> None:
    async def scenario():
        tool = Pay()
        app = _app(tool)
        app.register_agent(
            AgentSpec(name="other", model="unused"),
            tools=[tool],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
        for taken in (ROW.session_id(1), ROW.session_id(3), ROW.session_id(40), ROW.prefix + "nx"):
            await app.propose_tool_call("other", "pay", {"amount": 1}, session_id=taken)
        numbers = []
        for _ in range(3):
            asked = await _ask(app)
            assert await _ask(app) == asked
            numbers.append(ROW.number(asked.session_id))
            await app.close_session(asked.session_id, reason="Not this month.", closed_by=ADA)
        await app.aclose()
        return numbers

    assert asyncio.run(scenario()) == [2, 4, 5]


@pytest.mark.parametrize("mine", ["earlier", "later"])
def test_callers_who_counted_from_different_sessions_leave_one_waiting(mine) -> None:
    """The last one was deleted between two callers' reads, so they ask as 2 and as 3."""

    async def scenario():
        app = _app(Pay(), policy=StaticToolPolicy(deny={"pay"}))
        await _ask(app)
        await _ask(app)
        waiting = _app(Pay(), app.session_store)
        propose = waiting.propose_tool_call
        others = ROW.session_id(3 if mine == "earlier" else 2)

        async def other_first(*args, session_id, **fields):
            await app.session_store.delete_session(SECOND)
            await propose(*args, session_id=others, **fields)
            return await propose(*args, session_id=session_id, **fields)

        waiting.propose_tool_call = other_first
        last = app.session_store.load_last_numbered_session
        if mine == "earlier":
            first = await app.session_store.load(FIRST)

            async def read_before(prefix, *, before=None):
                # The deletion comes first for this caller.
                app.session_store.load_last_numbered_session = last
                return first

            app.session_store.load_last_numbered_session = read_before
        asked = await _ask(waiting)
        open_now = await _open(waiting)
        await app.aclose()
        await waiting.aclose()
        return asked, open_now

    asked, open_now = asyncio.run(scenario())
    assert open_now == [asked.session_id] == [ROW.session_id(3)]
    assert asked.status is Status.PENDING_APPROVAL


def test_a_store_without_the_range_read_raises_no_question() -> None:
    class Custom(InMemorySessionStore):
        invocation_lifecycle_command_version = 1
        _last_numbered_session_id = SessionStore._last_numbered_session_id

    async def scenario():
        app = _app(Pay(), Custom())
        with pytest.raises(NotImplementedError, match="load_last_numbered_session"):
            await _ask(app)
        sessions = (await app.session_store.list_sessions()).sessions
        await app.aclose()
        return sessions

    assert asyncio.run(scenario()) == []
