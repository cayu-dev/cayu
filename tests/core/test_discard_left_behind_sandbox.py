"""A sandbox that a lost worker left behind a failed session, which nothing records as owed.

A failing run normally stores that its sandbox is owed together with its status. The sessions
here stand for those where that wasn't stored.
"""

from __future__ import annotations

import asyncio
import contextlib
import os

import pytest
from tests.core.test_environment_allocation_record_faults import (
    FAULTS,
    SESSION_ID,
    Binding,
    Case,
    Factory,
    ProcessDied,
    Provider,
    faulty_store_calls,
)

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.environments._copy_back_attempt import asked_of_environment
from cayu.providers import ModelStreamEvent
from cayu.runtime import _sandbox_discard, _session_outcome_publication
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.runtime._sandbox_discard import discard_is_unfinished
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.sessions._completion_finalization import (
    pending_completion_finalization_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
)
from cayu.sessions.requests import ResumeRequest
from cayu.tools.base import Tool, ToolResult, ToolSpec

__all__ = ["faulty_store_calls"]

REPORT = "may have left the sandbox of environment 'sandbox' behind"


async def _recover(app):
    return await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=SESSION_ID)
    )


async def _fail(app):
    request = RunRequest(
        agent_name="agent", session_id=SESSION_ID, messages=[Message.text("user", "go")]
    )
    async for _ in app.run(request):
        pass
    await app.drain_environment_cleanups(timeout_s=5)


@pytest.fixture
def case(faulty_store_calls):
    return Case(by_name=False, attests=True, keeps_interrupted=False, outcomes=())


@pytest.fixture
def left(case, monkeypatch):
    """A store whose failed session has a container that its worker never removed."""

    return _leave_one(case, monkeypatch)


@pytest.fixture
def make_left(faulty_store_calls, monkeypatch):
    def make():
        case = Case(by_name=False, attests=True, keeps_interrupted=False, outcomes=())
        return case, _leave_one(case, monkeypatch)

    return make


def _leave_one(case, monkeypatch, fail=None):
    store = InMemorySessionStore(ownership_clock=case.now)
    store.world = case.world

    async def not_stored(*_args, **_kwargs):
        return None

    async def die(*_args, **_kwargs):
        # The finalization has started, and its own marker isn't stored yet.
        case.world.dead = True
        raise ProcessDied("finalize")

    with monkeypatch.context() as lost:
        lost.setattr(_session_outcome_publication, "failed_run_marker", not_stored)
        lost.setattr(EnvironmentLifecycle, "checkpoint_completion_finalization", die)
        case.in_process(lambda: fail(store) if fail else _fail(case.app(store, "fail")))
    assert case.world.living
    checkpoint = store._checkpoints[SESSION_ID]
    assert pending_completion_finalization_from_checkpoint(checkpoint) is None
    return store


def test_recovery_reports_the_sandbox_and_a_discard_removes_it(case, left):
    async def scenario():
        app = case.app(left, "complete")
        for _ in range(2):
            # The first recovery publishes the failure, the second finds nothing left to do.
            reported = await _recover(app)
            assert reported.status is SessionStatus.FAILED
            assert REPORT in reported.message
            assert "cayu session discard-sandbox" in reported.message
        assert list(case.world.living) == ["container-1"]

        result = await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        assert result.status is SessionStatus.FAILED
        assert "container-1" in result.message and "was removed" in result.message
        assert not case.world.living
        [event] = [
            event
            for event in await left.load_events(SESSION_ID)
            if event.payload.get("error_type") == "SandboxDiscarded"
        ]
        assert event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED
        assert event.payload["reason"] == "nobody needs it"

        assert REPORT not in (await _recover(app)).message
        with pytest.raises(SessionStatusConflict, match="nothing to discard"):
            await app.discard_session_sandbox(SESSION_ID, reason="again")

    case.in_process(scenario)
    case.check(left)


async def _discards(store):
    return [
        event
        for event in await store.load_events(SESSION_ID)
        if event.payload.get("error_type") == "SandboxDiscarded"
    ]


async def _after_the_answer(case, store, answer, follower):
    """What was said, what is stored, and what others then do with the session agree."""

    decided = discard_is_unfinished(await store.load_checkpoint(SESSION_ID))
    done = bool(await _discards(store)) and not decided
    if "othing was" in answer:
        assert not decided and not done, answer
    if "was removed" in answer:
        assert not case.world.living, answer
    if follower == "resume":
        go_on = ResumeRequest(session_id=SESSION_ID, messages=[Message.text("user", "go on")])
        if decided:
            before = await store.load(SESSION_ID)
            # The first try can only have fenced a recovery whose process died.
            for _ in range(2):
                with pytest.raises((SessionRunFenced, ValueError), match="given up|fenced"):
                    async for _ in case.app(store, "complete").resume(go_on):
                        pass
            assert (await store.load(SESSION_ID)).status is before.status
            assert discard_is_unfinished(await store.load_checkpoint(SESSION_ID))
    if follower == "recovery":
        await _recover(case.app(store, "complete"))
    else:
        await case.app(store, "complete").reconcile_orphaned_sessions(inactive_for_seconds=0)
    assert not discard_is_unfinished(await store.load_checkpoint(SESSION_ID))
    if decided or done:
        [event] = await _discards(store)
        assert event.payload["reason"] == "nobody needs it"
        assert "container-1" in event.payload["error"]
        assert not case.world.living
    else:
        # Nobody else gives anything up.
        assert not await _discards(store)
        assert list(case.world.living) == ["container-1"]


FOLLOWERS = ("sweep", "recovery", "resume")


def _walk(make_left, fault, at, follower):
    """Discard with one fault at the store's ``at``-th call. Whether it was still reached."""

    case, store = make_left()
    answers = []

    async def discard():
        case.world.faults, case.world.calls = [(fault, at)], 0
        app = case.app(store, "complete")
        try:
            result = await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
            answers.append(result.message)
        except Exception as error:
            answers.append(str(error))

    case.in_process(discard)
    case.world.faults = []
    hit = bool(case.world.hits)
    case.in_process(lambda: _after_the_answer(case, store, answers[0] if answers else "", follower))
    return hit


@pytest.mark.parametrize("fault", FAULTS)
def test_every_stop_and_refusal_leaves_a_true_answer(make_left, fault):
    # Every third call, each kind of fault at others. ``CAYU_DISCARD_WALK`` takes every call
    # and lets every follower meet it.
    whole = bool(os.environ.get("CAYU_DISCARD_WALK"))
    at = 1 if whole else 1 + FAULTS.index(fault) % 3
    while True:
        followers = FOLLOWERS if whole else [FOLLOWERS[at // 3 % 3]]
        if not all([_walk(make_left, fault, at, follower) for follower in followers]):
            break
        at += 1 if whole else 3
    assert at > 10


def test_nothing_is_decided_while_another_recovery_has_the_session(case, left):
    async def scenario():
        owner, other = case.app(left, "complete"), case.app(left, "complete")
        ownership = owner._recovery_ownership
        claim, claimed, go_on = ownership.claim, asyncio.Event(), asyncio.Event()

        async def hold(*args, **kwargs):
            held = await claim(*args, **kwargs)
            claimed.set()
            await go_on.wait()
            return held

        ownership.claim = hold
        recovery = asyncio.create_task(_recover(owner))
        await claimed.wait()
        refused = await other.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert IncompleteSessionRecoveryAction.DISCARDED_SANDBOX not in refused.actions
        assert "Nothing was given up" in refused.message
        assert not discard_is_unfinished(await left.load_checkpoint(SESSION_ID))
        go_on.set()
        assert REPORT in (await recovery).message
        assert list(case.world.living) == ["container-1"]
        done = await other.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert "was removed" in done.message

    case.in_process(scenario)


def test_an_app_without_the_agent_decides_nothing(case, left):
    async def scenario():
        await _recover(case.app(left, "complete"))
        bare = CayuApp(session_store=left, enable_logging=False, clock=case.now)
        refused = await bare.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert refused.actions == (IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,)
        await _after_the_answer(case, left, "Nothing was given up", "sweep")

    case.in_process(scenario)


def test_a_request_that_finds_an_earlier_decision_says_so(case, left, monkeypatch):
    async def scenario():
        owner, other = case.app(left, "complete"), case.app(left, "complete")
        remove, decided, go_on = _sandbox_discard.remove_sandbox, asyncio.Event(), asyncio.Event()

        async def hold(*args):
            decided.set()
            await go_on.wait()
            return await remove(*args)

        monkeypatch.setattr(_sandbox_discard, "remove_sandbox", hold)
        first = asyncio.create_task(
            owner.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        )
        await decided.wait()
        second = await other.discard_session_sandbox(SESSION_ID, reason="me too")
        assert "given up already" in second.message and "Nothing was" not in second.message
        bare = CayuApp(session_store=left, enable_logging=False, clock=case.now)
        for app in (other, bare):
            third = await app.discard_session_sandbox(
                SESSION_ID, reason="me too", recover_first=True
            )
            assert "given up already" in third.message and "Nothing was" not in third.message
        go_on.set()
        assert "was removed" in (await first).message
        await _after_the_answer(case, left, "", "sweep")

    case.in_process(scenario)


# What a discard that recovers first does with each answer of that recovery. An action that
# is added needs a line here.
KEPT, SETTLED = "nothing is given up", "the recovery's answer is the result"
AFTER_A_RECOVERY = {
    IncompleteSessionRecoveryAction.TERMINALIZED_ZERO_WORK: KEPT,
    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE: KEPT,
    IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER: KEPT,
    IncompleteSessionRecoveryAction.SKIPPED_TERMINAL: KEPT,
    IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT: KEPT,
    IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_OWNERSHIP: KEPT,
    IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE: KEPT,
    IncompleteSessionRecoveryAction.PENDING_APPROVAL: KEPT,
    IncompleteSessionRecoveryAction.PENDING_USER_INPUT: KEPT,
    IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT: KEPT,
    IncompleteSessionRecoveryAction.PENDING_SUBAGENT: KEPT,
    IncompleteSessionRecoveryAction.AMBIGUOUS_PENDING_USER_INPUT: KEPT,
    IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND: KEPT,
    IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_OBSERVATION: KEPT,
    IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION: SETTLED,
    IncompleteSessionRecoveryAction.RECONCILED_ENVIRONMENT_LIFECYCLE: KEPT,
    IncompleteSessionRecoveryAction.REAPED_ALLOCATION: KEPT,
    IncompleteSessionRecoveryAction.PENDING_ALLOCATION_CLEANUP: KEPT,
    IncompleteSessionRecoveryAction.REPAIRED_PROVIDER_OPERATION_RESOLUTION: KEPT,
    IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED: KEPT,
    IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT: KEPT,
    IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN: KEPT,
    IncompleteSessionRecoveryAction.CLOSED: KEPT,
    IncompleteSessionRecoveryAction.DISCARDED_SANDBOX: SETTLED,
    IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT: KEPT,
    IncompleteSessionRecoveryAction.FAILED: KEPT,
    # It raised instead.
    None: KEPT,
}


def _recovery_that(app, monkeypatch, action, status, tries):
    """Answer the app's next recovery with ``action``, or raise. ``tries``: what failed first."""

    recover = app._session_recovery.recover_incomplete_session

    async def unreachable():
        raise OSError("The sandbox does not answer.")

    async def answer(request):
        monkeypatch.setattr(app._session_recovery, "recover_incomplete_session", recover)
        if tries is not None:
            with contextlib.suppress(OSError):
                await asked_of_environment(
                    unreachable(), "a copy-back" if tries == "copy" else None
                )
        if action is None:
            raise RuntimeError("Recovery failed.")
        return IncompleteSessionRecoveryResult(
            session_id=request.session_id,
            previous_status=status,
            status=status,
            actions=(action,),
            message="What recovery says.",
        )

    monkeypatch.setattr(app._session_recovery, "recover_incomplete_session", answer)


async def _recover_first(app):
    """The answer of a discard that recovers first, and whether it removed the sandbox."""

    try:
        result = await app.discard_session_sandbox(SESSION_ID, reason="gone", recover_first=True)
    except RuntimeError as error:
        return " ".join([str(error), *error.__notes__]), False
    removed = "was removed" in result.message
    assert removed == (result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX) or (
        result.message == "What recovery says."
    )
    return result.message, removed


def test_every_answer_of_a_recovery_is_decided():
    assert set(AFTER_A_RECOVERY) == {*IncompleteSessionRecoveryAction, None}


@pytest.mark.parametrize("action", [*IncompleteSessionRecoveryAction, None])
def test_only_a_failed_try_to_save_lets_recover_first_remove_the_sandbox(
    make_left, monkeypatch, action
):
    case, store = make_left()
    after = AFTER_A_RECOVERY[action]

    async def scenario():
        app = case.app(store, "complete")
        # A call to the environment that was no try to save, such as for a tool's result,
        # counts no more than none.
        for tries, status in [
            *((None, status) for status in SessionStatus),
            ("tool", SessionStatus.FAILED),
        ]:
            _recovery_that(app, monkeypatch, action, status, tries)
            answer, removed = await _recover_first(app)
            assert not removed and list(case.world.living) == ["container-1"]
            assert not discard_is_unfinished(await store.load_checkpoint(SESSION_ID))
            assert await _discards(store) == []
            if after is KEPT:
                assert "Nothing was given up" in answer
                assert "without --recover-first" in answer
            else:
                assert answer == "What recovery says."
        _recovery_that(app, monkeypatch, action, SessionStatus.FAILED, "copy")
        answer, removed = await _recover_first(app)
        assert removed == (after is KEPT) == (not case.world.living)

    case.in_process(scenario)


def test_recover_first_keeps_a_sandbox_that_recovery_cannot_try_to_save(case, left):
    async def scenario():
        app = case.app(left, "complete")
        # The first recovery still publishes the failure, the second finds nothing to do.
        for _ in range(2):
            answer, removed = await _recover_first(app)
            assert not removed and list(case.world.living) == ["container-1"]
            assert "left nothing by which recovery could try" in answer
            assert "without --recover-first" in answer
        assert await _discards(left) == []
        result = await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert "was removed" in result.message and not case.world.living

    case.in_process(scenario)


class _Pay(Tool):
    spec = ToolSpec(
        name="pay",
        description="Pay.",
        input_schema={"type": "object", "properties": {}},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:pay", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx, args):
        return ToolResult(content="Paid.")


def test_an_open_tool_round_outlives_the_discard(case, monkeypatch):
    async def call(_self, _request):
        yield ModelStreamEvent.tool_call(id="call-1", name="pay", arguments={})
        yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})

    def app_with_tool(store):
        app = case.app(store, "complete")
        app.register_agent(AgentSpec(name="payer", model="fake-model"), tools=[_Pay()])
        return app

    async def fail(store):
        append = store.append_events

        async def lose_the_result(session_id, events):
            if any(event.type is EventType.TOOL_CALL_COMPLETED for event in events):
                raise OSError("The tool's event was not stored.")
            await append(session_id, events)

        request = RunRequest(
            agent_name="payer", session_id=SESSION_ID, messages=[Message.text("user", "go")]
        )
        with monkeypatch.context() as fault:
            fault.setattr(Provider, "stream", call)
            fault.setattr(store, "append_events", lose_the_result)
            async for _ in app_with_tool(store).run(request):
                pass

    store = _leave_one(case, monkeypatch, fail)

    async def scenario():
        app = app_with_tool(store)
        before = (await store.load_checkpoint(SESSION_ID))["pending_tool_round"]
        result = await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert "was removed" in result.message
        checkpoint = await store.load_checkpoint(SESSION_ID)
        assert checkpoint["pending_tool_round"] == before
        assert not discard_is_unfinished(checkpoint)

    case.in_process(scenario)


@pytest.mark.parametrize("ends", ["the bind fails", "the bind is cut off", "no reconnect"])
def test_a_sandbox_kept_for_the_next_turn_is_no_leftover(monkeypatch, faulty_store_calls, ends):
    case = Case(by_name=False, attests=True, keeps_interrupted=True, outcomes=("interrupt",))
    store = InMemorySessionStore(ownership_clock=case.now)
    case.run(store)
    assert list(case.world.living) == ["container-1"]

    async def broken(*_args, **_kwargs):
        if ends == "the bind is cut off":
            raise asyncio.CancelledError
        raise RuntimeError("The sandbox does not answer.")

    async def fail():
        go_on = ResumeRequest(session_id=SESSION_ID, messages=[Message.text("user", "go on")])
        with contextlib.suppress(asyncio.CancelledError):
            async for _ in case.app(store, "complete").resume(go_on):
                pass

    async def fail_the_session():
        # A cut-off turn ends as interrupted. A person can end that as failed.
        if (await store.load(SESSION_ID)).status is not SessionStatus.FAILED:
            await store.update_status(SESSION_ID, SessionStatus.FAILED)

    with monkeypatch.context() as outage:
        if ends == "no reconnect":
            outage.setattr(Factory, "create", broken)
        else:
            outage.setattr(Binding, "bind", broken)
        case.in_process(fail)
    case.in_process(fail_the_session)
    assert list(case.world.living) == ["container-1"]

    async def scenario():
        app = case.app(store, "complete")
        assert REPORT not in (await _recover(app)).message
        with pytest.raises(SessionStatusConflict, match="nothing to discard"):
            await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert list(case.world.living) == ["container-1"]

    case.in_process(scenario)


def test_a_sandbox_that_cannot_be_reached_is_named(case, left, monkeypatch):
    async def unreachable(*_args, **_kwargs):
        raise OSError("The provider does not answer")

    async def scenario():
        app = case.app(left, "complete")
        with monkeypatch.context() as outage:
            outage.setattr(Factory, "reap_allocation", unreachable)
            outage.setattr(Factory, "is_allocation_disposed", unreachable)
            result = await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")
        assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        assert "container-1" in result.message and "may still be running" in result.message
        assert "The provider does not answer" in result.message
        assert list(case.world.living) == ["container-1"]

    case.in_process(scenario)


def test_a_failed_session_without_a_leftover_is_left_alone(case):
    store = InMemorySessionStore(ownership_clock=case.now)

    async def scenario():
        app = case.app(store, "fail")
        await _fail(app)
        assert not case.world.living
        assert REPORT not in (await _recover(app)).message
        with pytest.raises(SessionStatusConflict, match="nothing to discard"):
            await app.discard_session_sandbox(SESSION_ID, reason="nobody needs it")

    case.in_process(scenario)


def test_a_worker_that_still_removes_its_sandbox_is_not_disturbed(case, monkeypatch):
    store = InMemorySessionStore(ownership_clock=case.now)
    reached, opened = asyncio.Event(), asyncio.Event()
    store_marker = EnvironmentLifecycle.checkpoint_completion_finalization

    async def slow(*args, **kwargs):
        reached.set()
        await opened.wait()
        return await store_marker(*args, **kwargs)

    async def not_stored(*_args, **_kwargs):
        return None

    monkeypatch.setattr(EnvironmentLifecycle, "checkpoint_completion_finalization", slow)
    monkeypatch.setattr(_session_outcome_publication, "failed_run_marker", not_stored)

    async def scenario():
        worker = asyncio.create_task(_fail(case.app(store, "fail")))
        await reached.wait()
        other = case.app(store, "complete")
        assert REPORT not in (await _recover(other)).message
        # Whether it is refused by an error or by its result, nothing is removed.
        with contextlib.suppress(SessionStatusConflict):
            result = await other.discard_session_sandbox(SESSION_ID, reason="impatient")
            assert IncompleteSessionRecoveryAction.DISCARDED_SANDBOX not in result.actions
        assert list(case.world.living) == ["container-1"]
        opened.set()
        await worker
        assert not case.world.living

    case.in_process(scenario)
