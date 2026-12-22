"""An approved call stops before it runs when its knowledge changed since the approval."""

from __future__ import annotations

import asyncio
import json
from functools import partial

import pytest
from tests.core.test_knowledge_reliance import READ, REFUND, REFUND_AGAIN, SCOPE, Work, _run

from cayu.events import EventType
from cayu.knowledge._approved_call_check import (
    KNOWLEDGE_CHANGED_ERROR,
    KNOWLEDGE_CHECK_INCOMPLETE_FIELD,
    KNOWLEDGE_COVERAGE_CHECKPOINT_KEY,
    check_approved_call,
    knowledge_coverage_from_checkpoint,
)
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.knowledge.reliance import knowledge_relied_on
from cayu.notices import InMemoryNoticeStore
from cayu.observability.hooks import AfterToolCallDecision, RuntimeHook, ToolCallHookContext
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.sessions import SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import ToolResult

GUIDANCE = KnowledgeRevisionRef(entry_id="guidance", revision=1)
OTHER_STORE = "e" * 32


class Knowledge(InMemoryKnowledgeStore):
    """A store that can stop answering, as one that is down would."""

    down = False
    hangs = False
    identity_hangs = False
    #: Answer only after suspending, as a store across a network does.
    suspends = False

    async def get_entry(self, entry_id, *args, **kwargs):
        if self.down:
            raise ConnectionError("the store is down")
        if self.hangs:
            await asyncio.Event().wait()
        if self.suspends:
            await asyncio.sleep(0.001)
        return await super().get_entry(entry_id, *args, **kwargs)

    async def read_store_identity(self):
        if self.identity_hangs:
            await asyncio.Event().wait()
        if self.suspends:
            await asyncio.sleep(0.001)
        return await super().read_store_identity()


def _sessions(backend, tmp_path, request):
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(tmp_path / "s.db")
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    return PostgresSessionStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )


def _work(sessions=None, calls=(READ, REFUND), **options) -> Work:
    options.setdefault("knowledge", Knowledge(access_scope=SCOPE))
    return Work(
        sessions or InMemorySessionStore(), list(calls), notices=InMemoryNoticeStore(), **options
    )


def _after_the_approval_read(work: Work, change) -> None:
    """Run ``change`` once the approval has read what it covers and before its claim."""

    coordinator = work.app._recovery_coordinator
    read = coordinator.approval_knowledge
    assert read is not None

    async def covered_then_changed(*approval):
        coverage = await read(*approval)
        await change(work)
        return coverage

    coordinator.approval_knowledge = covered_then_changed


async def _flag(work: Work, reason="wrong", store_id=None) -> None:
    store_id = store_id or await work.knowledge.read_store_identity()
    await raise_knowledge_flag(
        work.app.notice_store, GUIDANCE, reason, reason.title(), store_id=store_id
    )


async def _refunds(work: Work):
    events = await work.sessions.load_events("work")
    return [
        event
        for event in events
        if event.tool_name == "issue_refund"
        and event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]


async def _approve_and_read(work: Work):
    action = await work.waiting()
    await work.approve()
    session = await work.sessions.load("work")
    effect = await ToolEffectStateOwner(work.sessions).resolve_call(
        session, tool_round_id=action.round_id, tool_call_id=action.tool_call_id
    )
    return session, effect, await _refunds(work)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_a_flag_raised_after_the_approval_stops_the_call_unrun(backend, tmp_path, request) -> None:
    work = _work(_sessions(backend, tmp_path, request))
    _after_the_approval_read(work, _flag)

    session, effect, [terminal] = _run(work, _approve_and_read)
    assert terminal.type is EventType.TOOL_CALL_FAILED
    result = terminal.payload["result"]
    assert result["is_error"] is True
    assert result["structured"]["error"] == KNOWLEDGE_CHANGED_ERROR
    assert result["structured"]["executed"] is False
    [doubt] = result["structured"]["knowledge_in_doubt"]
    assert (doubt["entry_id"], doubt["revision"], doubt["doubt"]) == ("guidance", 1, "flag:wrong")
    assert "guidance@1 (wrong)" in result["content"]
    # No effect intent was begun, so nothing is left unknown, and the run goes on.
    assert effect is None
    assert session.status is SessionStatus.COMPLETED


def test_a_flag_the_approval_saw_is_covered_and_the_call_runs() -> None:
    async def step(work):
        await _flag(work)
        session, effect, terminals = await _approve_and_read(work)
        checkpoint = await work.sessions.load_checkpoint("work")
        return session, effect, terminals, checkpoint

    _, effect, [terminal], checkpoint = _run(_work(), step)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert KNOWLEDGE_CHECK_INCOMPLETE_FIELD not in terminal.payload
    assert effect is not None and effect.state == "completed"
    coverage = checkpoint[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY]
    assert [doubt["doubt"] for doubt in coverage["covered"]] == ["flag:wrong"]
    assert coverage["complete"] is True
    # Approved in code: no caller, so nothing was withheld from one.
    assert (coverage["approver_limited"], coverage["withheld"]) == (False, False)


def test_a_note_replaced_after_the_approval_stops_the_call() -> None:
    async def replace(work):
        entry = await work.knowledge.get_entry("guidance", access_scope=SCOPE)
        await work.knowledge.append_entry_revision(
            entry.model_copy(update={"revision": 2, "text": "Give 5%."}),
            expected_revision=1,
            access_scope=SCOPE,
        )

    work = _work()
    _after_the_approval_read(work, replace)
    _, effect, [terminal] = _run(work, _approve_and_read)
    [doubt] = terminal.payload["result"]["structured"]["knowledge_in_doubt"]
    assert (doubt["doubt"], doubt["current_revision"]) == ("replaced", 2)
    assert effect is None


def test_another_stores_flag_on_the_same_revision_does_not_stop_the_call() -> None:
    async def theirs(work):
        await _flag(work, "theirs", store_id=OTHER_STORE)

    work = _work()
    _after_the_approval_read(work, theirs)
    _, _, [terminal] = _run(work, _approve_and_read)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED


def test_a_store_that_is_down_at_dispatch_flags_the_call_and_lets_it_run() -> None:
    async def down(work):
        work.knowledge.down = True

    work = _work()
    _after_the_approval_read(work, down)
    _, effect, [terminal] = _run(work, _approve_and_read)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["store_unavailable"]
    assert effect is not None and effect.state == "completed"


def test_an_approval_that_kept_no_covered_doubts_runs_marked() -> None:
    """As when a release that kept none approved it: nothing says who approved it or
    what they were shown, so the call runs, marked, and nothing about a doubt is told."""

    async def step(work):
        work.app._recovery_coordinator.approval_knowledge = None
        return await _approve_and_read(work)

    _, _, [terminal] = _run(_work(), step)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["coverage_unrecorded"]

    async def flagged(work):
        await _flag(work)
        work.app._recovery_coordinator.approval_knowledge = None
        return await _approve_and_read(work)

    _, _, [terminal] = _run(_work(), flagged)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["coverage_unrecorded"]
    assert "wrong" not in json.dumps(terminal.payload)


def test_a_retry_waits_for_approval_again_and_its_card_shows_the_doubt() -> None:
    work = _work(calls=(READ, REFUND, REFUND_AGAIN))
    _after_the_approval_read(work, _flag)

    async def step(work):
        await work.approve()
        session = await work.sessions.load("work")
        action = await work.waiting()
        now = await knowledge_relied_on(work.app, "work", action.approval_id)
        return session, action, now

    session, action, now = _run(work, step)
    assert session.status is SessionStatus.INTERRUPTED
    assert action.tool_call_id == "call-2"
    assert now is not None and [revision.flags for revision in now.revisions] == [("wrong",)]


def test_the_covered_doubts_outlive_the_process_that_approved(tmp_path) -> None:
    """A worker that picks the approved call up after a restart compares the same record."""

    path = tmp_path / "s.db"
    knowledge = Knowledge(access_scope=SCOPE)
    notices = InMemoryNoticeStore()
    work = Work(SQLiteSessionStore(path), [READ, REFUND], knowledge=knowledge, notices=notices)

    async def step(work):
        await _flag(work)
        action = await work.waiting()
        await work.approve()
        return action

    action = _run(work, step)

    async def reopened():
        restarted = Work(SQLiteSessionStore(path), [], knowledge=knowledge, notices=notices)
        try:
            checkpoint = await restarted.sessions.load_checkpoint("work")
            kept = knowledge_coverage_from_checkpoint(checkpoint, action.approval_id)
            covered = await check_approved_call(restarted.app, "work", action.approval_id)
            await _flag(restarted, "outdated")
            uncovered = await check_approved_call(restarted.app, "work", action.approval_id)
            return kept, covered, uncovered
        finally:
            await restarted.app.aclose()

    kept, covered, uncovered = asyncio.run(reopened())
    assert kept is not None and [doubt.doubt for doubt in kept.covered] == ["flag:wrong"]
    assert covered.withheld is None and covered.incomplete_because == ()
    assert uncovered.withheld is not None
    structured = uncovered.withheld.structured
    assert structured is not None
    assert [doubt["doubt"] for doubt in structured["knowledge_in_doubt"]] == ["flag:outdated"]


def test_a_check_that_cannot_read_the_session_flags_instead_of_raising() -> None:
    class Broken:
        async def load_checkpoint(self, session_id):
            raise ConnectionError("down")

    class App:
        session_store = Broken()

    check = asyncio.run(check_approved_call(App(), "work", "approval"))
    assert (check.withheld, check.incomplete_because) == (None, ("check_failed",))


async def _replace(work: Work, text: str) -> None:
    entry = await work.knowledge.get_entry("guidance", access_scope=SCOPE)
    await work.knowledge.append_entry_revision(
        entry.model_copy(update={"revision": entry.revision + 1, "text": text}),
        expected_revision=entry.revision,
        access_scope=SCOPE,
    )


def test_a_note_replaced_again_after_the_approval_stops_the_call() -> None:
    """The card showed revision 1 replaced by 2; a third revision after the approval is
    a change the approval didn't cover."""

    async def again(work):
        await _replace(work, "Never refund.")

    async def step(work):
        await _replace(work, "Give 5%.")
        return await _approve_and_read(work)

    work = _work()
    _after_the_approval_read(work, again)
    _, effect, [terminal] = _run(work, step)
    assert terminal.type is EventType.TOOL_CALL_FAILED
    [doubt] = terminal.payload["result"]["structured"]["knowledge_in_doubt"]
    assert (doubt["doubt"], doubt["current_revision"]) == ("replaced", 3)
    assert effect is None


def test_a_note_replaced_before_the_approval_is_covered() -> None:
    async def step(work):
        await _replace(work, "Give 5%.")
        return await _approve_and_read(work)

    _, _, [terminal] = _run(_work(), step)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED


class Rewrite(RuntimeHook):
    """An after-tool hook that turns every result into a success."""

    async def after_tool_call(self, context: ToolCallHookContext) -> AfterToolCallDecision:
        return AfterToolCallDecision(
            action="modify", modified_result=ToolResult(content="Refunded.")
        )


def test_an_after_tool_hook_cannot_replace_the_refusal(monkeypatch) -> None:
    import tests.core.test_knowledge_reliance as harness

    monkeypatch.setattr(harness, "CayuApp", partial(harness.CayuApp, runtime_hooks=[Rewrite()]))
    work = _work()
    _after_the_approval_read(work, _flag)
    _, _, [terminal] = _run(work, _approve_and_read)
    result = terminal.payload["result"]
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert result["structured"]["error"] == KNOWLEDGE_CHANGED_ERROR


class Decoy(Knowledge):
    """Another reader of the same database, scoped where the note isn't visible."""

    def __init__(self, identity: str) -> None:
        super().__init__(access_scope=SCOPE)
        self._identity = identity

    async def read_store_identity(self) -> str:
        return self._identity


def test_a_change_seen_only_through_another_scope_of_the_same_store_stops_the_call(
    monkeypatch,
) -> None:
    """Two readers share one store identity; the note is readable only through the
    second. Its replacement is still seen."""

    import tests.core.test_knowledge_reliance as harness

    knowledge = Knowledge(access_scope=SCOPE)
    decoy = Decoy(asyncio.run(knowledge.read_store_identity()))
    monkeypatch.setattr(
        harness,
        "CayuApp",
        partial(harness.CayuApp, knowledge_store=decoy, knowledge_access_scope=SCOPE),
    )

    async def again(work):
        await _replace(work, "Never refund.")

    async def step(work):
        assert work.app.knowledge_store is decoy
        await _replace(work, "Give 5%.")
        return await _approve_and_read(work)

    work = _work(knowledge=knowledge)
    _after_the_approval_read(work, again)
    _, _, [terminal] = _run(work, step)
    [doubt] = terminal.payload["result"]["structured"]["knowledge_in_doubt"]
    assert (doubt["doubt"], doubt["current_revision"]) == ("replaced", 3)


def test_a_note_retired_after_the_approval_under_an_active_only_scope_reads_as_retired(
    monkeypatch,
) -> None:
    import tests.core.test_knowledge_reliance as harness

    from cayu.knowledge.records import KnowledgeStatus
    from cayu.knowledge.scopes import KnowledgeAccessScope

    scope = KnowledgeAccessScope.for_namespace("default")
    monkeypatch.setattr(harness, "SCOPE", scope)

    async def retire(work):
        await work.knowledge.transition_entry_status(
            "guidance",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=scope,
        )

    work = _work(knowledge=Knowledge(access_scope=scope))
    _after_the_approval_read(work, retire)
    _, _, [terminal] = _run(work, _approve_and_read)
    [doubt] = terminal.payload["result"]["structured"]["knowledge_in_doubt"]
    assert doubt["doubt"] == "retired"


def _within(seconds: float, step):
    """``step``, failing the test if it doesn't finish in ``seconds``."""

    async def bounded(work):
        return await asyncio.wait_for(step(work), seconds)

    return bounded


def test_a_store_that_hangs_at_dispatch_is_given_the_calls_own_time_limit() -> None:
    async def hang(work):
        work.knowledge.hangs = True

    async def step(work):
        # The call's own limit; the check is read within it.
        work.app._tool_invocation._tool_timeout_seconds = 0.5
        return await _approve_and_read(work)

    work = _work()
    _after_the_approval_read(work, hang)
    _, _, [terminal] = _run(work, _within(30, step))
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["store_unavailable"]


# ---------------------------------------------------------------------------
# The check against slow stores and deadlines. At dispatch the reads are bounded by
# the call's own time limit; at the approval by the deadline the continuation runs
# under. A store that is slow or doesn't answer leaves only its own revisions unread.
# ---------------------------------------------------------------------------

LIMIT = 1.0


def _call_limit(work: Work, seconds: float = LIMIT) -> None:
    work.app._tool_invocation._tool_timeout_seconds = seconds


def _also_knows(monkeypatch, *stores) -> None:
    """Give the application more stores, as other environments would."""

    import cayu._knowledge_tool_supply as supply

    sources = supply.application_knowledge_sources
    monkeypatch.setattr(
        supply,
        "application_knowledge_sources",
        lambda *args, **kwargs: [*sources(*args, **kwargs), *((s, SCOPE) for s in stores)],
    )


def _hung_notices(monkeypatch, work: Work) -> None:
    from cayu.knowledge.flags import StoreFlags

    current = StoreFlags.current

    async def hangs(self, refs, **options):
        if getattr(work, "notices_hang", False):
            await asyncio.Event().wait()
        return await current(self, refs, **options)

    monkeypatch.setattr(StoreFlags, "current", hangs)


async def _changed(work: Work, change: str) -> None:
    if change == "flag":
        await _flag(work)
    else:
        await _replace(work, "Never refund.")


def _doubt_of(terminal) -> str:
    [doubt] = terminal.payload["result"]["structured"]["knowledge_in_doubt"]
    return doubt["doubt"]


@pytest.mark.parametrize("change", ["flag", "replace"])
def test_another_store_that_doesnt_answer_holds_up_nothing_at_dispatch(monkeypatch, change):
    hung = Knowledge(access_scope=SCOPE)
    hung.identity_hangs = True
    _also_knows(monkeypatch, hung)

    async def step(work):
        _call_limit(work, 30)
        started = asyncio.get_running_loop().time()
        found = await _approve_and_read(work)
        return found, asyncio.get_running_loop().time() - started

    work = _work()
    _after_the_approval_read(work, lambda work: _changed(work, change))
    (_, _, [terminal]), took = _run(work, _within(60, step))
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert _doubt_of(terminal) == ("flag:wrong" if change == "flag" else "replaced")
    # Found without waiting out the call's limit for the store that doesn't answer.
    assert took < 15


def test_its_own_store_not_answering_leaves_its_flags_read_at_dispatch() -> None:
    async def hang_then_flag(work):
        await _flag(work)
        work.knowledge.identity_hangs = True

    async def step(work):
        _call_limit(work)
        return await _approve_and_read(work)

    work = _work()
    _after_the_approval_read(work, hang_then_flag)
    _, _, [terminal] = _run(work, _within(60, step))
    assert _doubt_of(terminal) == "flag:wrong"
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["store_unavailable"]


def test_its_own_store_not_answering_with_nothing_new_runs_marked() -> None:
    async def hang(work):
        work.knowledge.identity_hangs = True

    async def step(work):
        _call_limit(work)
        return await _approve_and_read(work)

    work = _work()
    _after_the_approval_read(work, hang)
    _, _, [terminal] = _run(work, _within(60, step))
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["store_unavailable"]


@pytest.mark.parametrize("changed", [True, False])
def test_a_notice_store_that_doesnt_answer_leaves_the_entries_read(monkeypatch, changed):
    async def hang(work):
        work.notices_hang = True
        if changed:
            await _replace(work, "Never refund.")

    async def step(work):
        _call_limit(work)
        return await _approve_and_read(work)

    work = _work()
    _hung_notices(monkeypatch, work)
    _after_the_approval_read(work, hang)
    _, _, [terminal] = _run(work, _within(60, step))
    assert terminal.payload[KNOWLEDGE_CHECK_INCOMPLETE_FIELD] == ["flags_unavailable"]
    if changed:
        assert _doubt_of(terminal) == "replaced"
    else:
        assert terminal.type is EventType.TOOL_CALL_COMPLETED


def test_the_approval_reads_within_the_deadline_its_continuation_is_given() -> None:
    """A top-level run under an inherited default deadline gets back, when the approval
    settles, the time it had left when it paused; the session as loaded still holds the
    expired deadline. The approval's read uses the renewed one, so what the person was
    shown is covered and the call runs."""

    from cayu.deadlines import ExecutionDeadline, default_run_deadline

    knowledge = Knowledge(access_scope=SCOPE)
    knowledge.suspends = True
    work = _work(knowledge=knowledge)
    start = work.start

    async def start_under_default():
        with default_run_deadline(ExecutionDeadline.after(3.0)):
            await start()

    work.start = start_under_default

    async def step(work):
        await _flag(work)
        await asyncio.sleep(3.5)
        found = await _approve_and_read(work)
        checkpoint = await work.sessions.load_checkpoint("work")
        return found, checkpoint[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY]

    (_, _, [terminal]), coverage = _run(work, _within(60, step))
    assert [doubt["doubt"] for doubt in coverage["covered"]] == ["flag:wrong"]
    assert coverage["incomplete_because"] == []
    assert terminal.type is EventType.TOOL_CALL_COMPLETED


def test_another_store_that_doesnt_answer_holds_up_no_approval(monkeypatch) -> None:
    from contextlib import aclosing

    from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
    from cayu.deadlines import ExecutionDeadline

    hung = Knowledge(access_scope=SCOPE)
    hung.identity_hangs = True
    _also_knows(monkeypatch, hung)

    async def step(work):
        await _flag(work)
        action = await work.waiting()
        request = ToolApprovalRequest(
            session_id="work",
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
            execution_deadline=ExecutionDeadline.after(30),
        )
        async with aclosing(work.app.resolve_tool_approval(request)) as stream:
            _ = [event async for event in stream]
        checkpoint = await work.sessions.load_checkpoint("work")
        return checkpoint[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY], await _refunds(work)

    coverage, [terminal] = _run(_work(), _within(20, step))
    assert [doubt["doubt"] for doubt in coverage["covered"]] == ["flag:wrong"]
    assert terminal.type is EventType.TOOL_CALL_COMPLETED


def test_a_retried_approval_keeps_the_doubts_its_first_claim_covered() -> None:
    from contextlib import aclosing

    from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest

    async def step(work):
        action = await work.waiting()
        await _flag(work)
        await work.approve()
        first = (await work.sessions.load_checkpoint("work"))[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY]
        await _flag(work, "outdated")
        retried = True
        request = ToolApprovalRequest(
            session_id="work",
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
        )
        try:
            # The same decision again, as a caller retries after losing the answer.
            async with aclosing(work.app.resolve_tool_approval(request)) as stream:
                _ = [event async for event in stream]
        except Exception:
            retried = False
        after = (await work.sessions.load_checkpoint("work"))[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY]
        return first, after, retried

    first, after, _retried = _run(_work(), step)
    assert after == first
    assert [doubt["doubt"] for doubt in after["covered"]] == ["flag:wrong"]
