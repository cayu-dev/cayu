"""Approving a recorded call compares only what running that call reads.

The rest of the execution profile is compared before the model continues.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_approval_adoption_prior_effect import _LostAcknowledgement
from tests.core.test_tool_approval_profile_adoption import (
    _AdoptExplicitRequests,
    _approve,
    _AskFirst,
    _collect,
    _decided,
    _FileBug,
    _intent,
    _pause,
    _Reporter,
    _still_pending,
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalProfileAdoptionRefused
from cayu.context.base import (
    CheckpointCompactionContextPolicy,
    MessageWindowContextPolicy,
    TranscriptDigestCompactor,
)
from cayu.events import EventType
from cayu.messages import Message
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.tools.policy import ToolPolicyDecision

_CONTEXT_CHANGES = {
    "context_selection": (
        MessageWindowContextPolicy(max_messages=40),
        MessageWindowContextPolicy(max_messages=80),
    ),
    "context_compaction": (
        CheckpointCompactionContextPolicy(
            compactor=TranscriptDigestCompactor(max_summary_chars=4000)
        ),
        CheckpointCompactionContextPolicy(
            compactor=TranscriptDigestCompactor(max_summary_chars=6000)
        ),
    ),
}


def _app(
    store, *, context_policy, tool=None, profile_policy=None, task_store=None, clock=None
) -> CayuApp:
    app = CayuApp(
        session_store=store,
        task_store=task_store,
        execution_profile_policy=profile_policy,
        clock=clock,
        enable_logging=False,
    )
    app.register_provider(_Reporter(), default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
        tools=[tool or _FileBug()],
        tool_policy=_AskFirst(),
        context_policy=context_policy,
    )
    return app


def _context_changed(changed: str, *, tool=None, profile_policy=None):
    before, after = _CONTEXT_CHANGES[changed]
    store = InMemorySessionStore()
    requested = asyncio.run(_pause(_app(store, context_policy=before)))
    app = _app(store, context_policy=after, tool=tool, profile_policy=profile_policy)
    return store, requested, app


def _profile_fingerprint(store) -> str:
    checkpoint = asyncio.run(store.load_checkpoint("bug-report"))
    return checkpoint["active_invocation_execution_profile"]["profile"]["fingerprint"]


@pytest.mark.parametrize("changed", sorted(_CONTEXT_CHANGES))
def test_a_context_change_lets_the_call_run_and_refuses_the_model_continuation(
    changed: str,
) -> None:
    tool = _FileBug()
    store, requested, app = _context_changed(changed, tool=tool)
    recorded_profile = _profile_fingerprint(store)

    events = asyncio.run(_collect(app.resolve_tool_approval(_approve(requested))))

    # The approved call ran once, under the profile it was recorded with.
    assert tool.calls == [{"title": "Crash on save"}]
    assert not _still_pending(store)
    types = [e.type for e in events]
    assert EventType.TOOL_CALL_COMPLETED in types
    assert EventType.MODEL_STARTED not in types[types.index(EventType.TOOL_CALL_COMPLETED) :]
    completed = next(e for e in events if e.type is EventType.TOOL_CALL_COMPLETED)
    assert completed.payload["execution_profile_fingerprint"] == recorded_profile
    assert types[-1] is EventType.SESSION_FAILED
    assert asyncio.run(store.load("bug-report")).status is SessionStatus.FAILED

    # The model continuation compared the whole profile and refused the change.
    durable = asyncio.run(store.load_events("bug-report"))
    [rejected] = [e for e in durable if e.type is EventType.SESSION_EXECUTION_PROFILE_REJECTED]
    assert rejected.payload["decision"] == "rejected"
    assert rejected.payload["changed_component_classes"] == [changed]
    assert rejected.payload["expected_profile"]["fingerprint"] == recorded_profile
    assert rejected.payload["candidate_profile"]["fingerprint"] != recorded_profile
    assert all(e.payload.get("text") != "Filed." for e in durable)

    # The same approval again only replays the closed round.
    again = asyncio.run(_collect(app.resolve_tool_approval(_approve(requested))))
    assert tool.calls == [{"title": "Crash on save"}]
    assert EventType.TOOL_CALL_COMPLETED not in [e.type for e in again]

    # A resume decides on the changed profile by the ordinary rules: an adoption
    # the application's policy accepts continues with the call's result.
    policy = _AdoptExplicitRequests()
    resumed = asyncio.run(
        _collect(
            _app(store, context_policy=_CONTEXT_CHANGES[changed][1], profile_policy=policy).resume(
                ResumeRequest(
                    session_id="bug-report",
                    messages=[Message.text("user", "Go on.")],
                    profile_adoption=_intent(),
                )
            )
        )
    )
    [adopted] = _decided(resumed)
    assert adopted.payload["decision"] == "adopted"
    assert adopted.payload["changed_component_classes"] == [changed]
    assert resumed[-1].type is EventType.SESSION_COMPLETED
    assert tool.calls == [{"title": "Crash on save"}]


def test_a_context_change_cannot_carry_a_changed_tool_with_it() -> None:
    tool = _FileBug(behavior_version="2")
    store, requested, app = _context_changed("context_selection", tool=tool)

    with pytest.raises(ExecutionProfileMismatchError) as refused:
        asyncio.run(_collect(app.resolve_tool_approval(_approve(requested))))

    assert "tool_implementations" in {c.value for c in refused.value.changed_component_classes}
    assert tool.calls == []
    assert _still_pending(store)


def test_a_changed_tool_policy_still_refuses_the_approval() -> None:
    store = InMemorySessionStore()
    before, after = _CONTEXT_CHANGES["context_selection"]
    requested = asyncio.run(_pause(_app(store, context_policy=before)))
    tool = _FileBug()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Reporter(), default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
        tools=[tool],
        tool_policy=_AskFirst(ToolPolicyDecision.ALLOW),
        context_policy=after,
    )

    with pytest.raises(ExecutionProfileMismatchError) as refused:
        asyncio.run(_collect(app.resolve_tool_approval(_approve(requested))))

    assert "execution_policies" in {c.value for c in refused.value.changed_component_classes}
    assert tool.calls == []
    assert _still_pending(store)


def test_an_unresolved_effect_still_needs_the_version_that_prepared_it() -> None:
    store = InMemorySessionStore()
    before, after = _CONTEXT_CHANGES["context_selection"]
    original = _app(store, context_policy=before, tool=_LostAcknowledgement())
    requested = asyncio.run(_pause(original))
    interrupted = asyncio.run(_collect(original.resolve_tool_approval(_approve(requested))))
    assert interrupted[-1].type is EventType.SESSION_INTERRUPTED

    tool = _LostAcknowledgement()
    with pytest.raises(ToolApprovalProfileAdoptionRefused, match="unresolved external tool"):
        asyncio.run(
            _collect(
                _app(store, context_policy=after, tool=tool).resolve_tool_approval(
                    _approve(requested)
                )
            )
        )
    assert tool.calls == []
    assert not [
        e
        for e in asyncio.run(store.load_events("bug-report"))
        if e.type is EventType.SESSION_EXECUTION_PROFILE_REJECTED
    ]


def test_a_denial_after_a_context_change_still_ends_the_session() -> None:
    tool = _FileBug()
    store, requested, app = _context_changed("context_selection", tool=tool)
    denial = _approve(requested).model_copy(
        update={"decision": ToolApprovalDecision.DENY, "reason": "Not a bug."}
    )

    events = asyncio.run(_collect(app.resolve_tool_approval(denial)))

    assert tool.calls == []
    assert not _still_pending(store)
    assert [e.type for e in events] == [
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.SESSION_FAILED,
    ]
    assert events[-1].payload["reason"] == "tool_approval_denied_after_profile_change"


class _Crash(BaseException):
    """The process stops here: nothing after it runs."""


@pytest.mark.parametrize("crash_before_session_event", [False, True])
def test_a_task_owned_approval_replays_its_settled_failure(
    monkeypatch, crash_before_session_event: bool
) -> None:
    before, after = _CONTEXT_CHANGES["context_selection"]
    store, tasks, tool = InMemorySessionStore(), InMemoryTaskStore(), _FileBug()

    def app() -> CayuApp:
        return _app(store, context_policy=after, tool=tool, task_store=tasks)

    async def scenario() -> list:
        await tasks.create_task(TaskCreate(task_id="file-bug", type="file"))
        paused = await _collect(
            _app(store, context_policy=before, task_store=tasks).run(
                RunRequest(
                    agent_name="reporter",
                    session_id="bug-report",
                    task_id="file-bug",
                    messages=[Message.text("user", "Save crashes the editor.")],
                )
            )
        )
        requested = next(
            e for e in paused if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
        ).payload
        if crash_before_session_event:
            fail_task = tasks.fail_task

            async def crash_after_task_failure(*args, **kwargs):
                await fail_task(*args, **kwargs)
                raise _Crash()

            with monkeypatch.context() as patch:
                patch.setattr(tasks, "fail_task", crash_after_task_failure)
                with pytest.raises(_Crash):
                    await _collect(app().resolve_tool_approval(_approve(requested)))
            assert (await tasks.load_task("file-bug")).status is TaskStatus.FAILED
            assert (await store.load("bug-report")).status is SessionStatus.FAILED
        else:
            first = await _collect(app().resolve_tool_approval(_approve(requested)))
            assert [e.type for e in first][-2:] == [
                EventType.TASK_FAILED,
                EventType.SESSION_FAILED,
            ]
        if crash_before_session_event:
            with pytest.raises(SessionStatusConflict, match="recover_incomplete_session"):
                await _collect(app().resolve_tool_approval(_approve(requested)))
            await app().recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="bug-report")
            )
        # An exact retry in a new process replays the settled failure.
        return await _collect(app().resolve_tool_approval(_approve(requested)))

    retried = asyncio.run(scenario())

    assert tool.calls == [{"title": "Crash on save"}]
    assert (asyncio.run(tasks.load_task("file-bug"))).status is TaskStatus.FAILED
    assert asyncio.run(store.load("bug-report")).status is SessionStatus.FAILED
    durable = asyncio.run(store.load_events("bug-report"))
    counts = {
        kind: sum(e.type is kind for e in durable)
        for kind in (
            EventType.SESSION_EXECUTION_PROFILE_REJECTED,
            EventType.TASK_FAILED,
            EventType.SESSION_FAILED,
        )
    }
    assert set(counts.values()) == {1}
    assert [e.type for e in retried] == [
        EventType.SESSION_CHECKPOINTED,
        EventType.SESSION_FAILED,
    ]


def _validate_crashing_at_model_continuation(original, *, after_rejection: bool):
    # The post-close check is the only call that defers nothing and records.
    async def validate(self, **kwargs):
        if "deferred_component_classes" in kwargs or "record_rejection" in kwargs:
            return await original(self, **kwargs)
        if not after_rejection:
            raise _Crash()
        try:
            return await original(self, **kwargs)
        except ExecutionProfileMismatchError:
            raise _Crash() from None

    return validate


def _crash_after_close(
    monkeypatch, store, tasks, crash_point: str, *, task: bool, worker_id: str | None = None
):
    """Approve under a changed context and stop the process at ``crash_point``."""

    import cayu.runtime._execution_profile_continuation as continuation

    before, after = _CONTEXT_CHANGES["context_selection"]
    tool = _FileBug()

    async def scenario() -> None:
        if task:
            await tasks.create_task(TaskCreate(task_id="file-bug", type="file"))
        claim = await tasks.claim_task(worker_id) if worker_id is not None else None
        paused = await _collect(
            _app(store, context_policy=before, task_store=tasks).run(
                RunRequest(
                    agent_name="reporter",
                    session_id="bug-report",
                    task_id="file-bug" if task else None,
                    task_worker_id=worker_id,
                    task_lease_expires_at=claim.lease_expires_at if claim else None,
                    messages=[Message.text("user", "Save crashes the editor.")],
                )
            )
        )
        requested = next(
            e for e in paused if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
        ).payload
        with monkeypatch.context() as patch:
            if crash_point in {"before_rejection", "after_rejection"}:
                patch.setattr(
                    continuation.ExecutionProfileContinuation,
                    "validate",
                    _validate_crashing_at_model_continuation(
                        continuation.ExecutionProfileContinuation.validate,
                        after_rejection=crash_point == "after_rejection",
                    ),
                )
            elif crash_point == "after_task_failure":
                fail_task = tasks.fail_task

                async def crash_after_task_failure(*args, **kwargs):
                    await fail_task(*args, **kwargs)
                    raise _Crash()

                patch.setattr(tasks, "fail_task", crash_after_task_failure)
            else:
                transition_status = store.transition_status
                committed = crash_point == "after_session_status"

                async def crash_on_failure(session_id, *, from_statuses, to_status):
                    if to_status is SessionStatus.FAILED and not committed:
                        raise _Crash()
                    result = await transition_status(
                        session_id, from_statuses=from_statuses, to_status=to_status
                    )
                    if to_status is SessionStatus.FAILED:
                        raise _Crash()
                    return result

                patch.setattr(store, "transition_status", crash_on_failure)
            with pytest.raises(_Crash):
                await _collect(
                    _app(
                        store, context_policy=after, tool=tool, task_store=tasks
                    ).resolve_tool_approval(_approve(requested, task_worker_id=worker_id))
                )

    asyncio.run(scenario())
    return tool


def _counts(store) -> dict:
    durable = asyncio.run(store.load_events("bug-report"))
    return {
        kind: sum(e.type is kind for e in durable)
        for kind in (
            EventType.TOOL_CALL_STARTED,
            EventType.MODEL_STARTED,
            EventType.SESSION_EXECUTION_PROFILE_REJECTED,
            EventType.TASK_FAILED,
            EventType.SESSION_FAILED,
        )
    }


@pytest.mark.parametrize(
    ("crash_point", "task"),
    [
        ("before_rejection", False),
        ("before_rejection", True),
        ("after_rejection", False),
        ("after_rejection", True),
        ("after_task_failure", True),
        ("before_session_failure", False),
        ("before_session_failure", True),
        ("after_session_status", False),
        ("after_session_status", True),
    ],
)
def test_recovery_fails_a_closed_approval_whose_model_continuation_is_refused(
    monkeypatch, crash_point: str, task: bool
) -> None:
    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    tool = _crash_after_close(monkeypatch, store, tasks, crash_point, task=task)
    assert tool.calls == [{"title": "Crash on save"}]
    if crash_point not in {"after_session_status", "after_task_failure"}:
        assert asyncio.run(store.load("bug-report")).status is SessionStatus.RUNNING

    recovering = _app(
        store, context_policy=_CONTEXT_CHANGES["context_selection"][1], tool=tool, task_store=tasks
    )
    request = IncompleteSessionRecoveryRequest(session_id="bug-report")
    recovered = asyncio.run(recovering.recover_incomplete_session(request))
    again = asyncio.run(recovering.recover_incomplete_session(request))

    assert recovered.status is SessionStatus.FAILED
    assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
    assert asyncio.run(store.load("bug-report")).status is SessionStatus.FAILED
    assert tool.calls == [{"title": "Crash on save"}]
    assert _counts(store) == {
        EventType.TOOL_CALL_STARTED: 1,
        EventType.MODEL_STARTED: 1,
        EventType.SESSION_EXECUTION_PROFILE_REJECTED: 1,
        EventType.TASK_FAILED: int(task),
        EventType.SESSION_FAILED: 1,
    }
    if task:
        assert asyncio.run(tasks.load_task("file-bug")).status is TaskStatus.FAILED


def test_recovery_records_the_refusal_only_once_it_holds_the_claim(monkeypatch) -> None:
    """The record refreshes activity, so before the claim it would refuse that claim."""

    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    tool = _crash_after_close(monkeypatch, store, tasks, "before_rejection", task=True)
    recovering = _app(
        store, context_policy=_CONTEXT_CHANGES["context_selection"][1], tool=tool, task_store=tasks
    )
    request = IncompleteSessionRecoveryRequest(session_id="bug-report", inactive_for_seconds=3600)

    async def stored():
        return (
            await store.load("bug-report"),
            await store.load_checkpoint("bug-report"),
            await store.load_events("bug-report"),
        )

    before = asyncio.run(stored())
    store._ownership_clock = lambda: datetime.now(UTC) + timedelta(seconds=1800)
    recent = asyncio.run(recovering.recover_incomplete_session(request))
    assert recent.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
    assert asyncio.run(stored()) == before

    store._ownership_clock = lambda: datetime.now(UTC) + timedelta(seconds=7200)
    recovered = asyncio.run(recovering.recover_incomplete_session(request))
    assert recovered.actions == (IncompleteSessionRecoveryAction.FAILED,)
    assert _counts(store)[EventType.SESSION_EXECUTION_PROFILE_REJECTED] == 1
    assert _counts(store)[EventType.SESSION_FAILED] == 1


def test_a_recovery_that_crashes_does_not_record_the_refusal_twice(monkeypatch) -> None:
    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    tool = _crash_after_close(monkeypatch, store, tasks, "before_rejection", task=True)
    recovering = _app(
        store, context_policy=_CONTEXT_CHANGES["context_selection"][1], tool=tool, task_store=tasks
    )
    request = IncompleteSessionRecoveryRequest(session_id="bug-report")
    fail_task = tasks.fail_task

    async def crash_after_task_failure(*args, **kwargs):
        await fail_task(*args, **kwargs)
        raise _Crash()

    with monkeypatch.context() as patch:
        patch.setattr(tasks, "fail_task", crash_after_task_failure)
        with pytest.raises(_Crash):
            asyncio.run(recovering.recover_incomplete_session(request))

    # The first recovery fenced a new run epoch before it stopped.
    recovered = asyncio.run(recovering.recover_incomplete_session(request))

    assert recovered.actions == (IncompleteSessionRecoveryAction.FAILED,)
    assert _counts(store) == {
        EventType.TOOL_CALL_STARTED: 1,
        EventType.MODEL_STARTED: 1,
        EventType.SESSION_EXECUTION_PROFILE_REJECTED: 1,
        EventType.TASK_FAILED: 1,
        EventType.SESSION_FAILED: 1,
    }


def test_recovery_still_refuses_when_the_failure_path_reads_a_changed_class(
    monkeypatch,
) -> None:
    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    _crash_after_close(monkeypatch, store, tasks, "before_rejection", task=False)
    tool = _FileBug(behavior_version="2")
    recovering = _app(
        store, context_policy=_CONTEXT_CHANGES["context_selection"][1], tool=tool, task_store=tasks
    )

    with pytest.raises(ExecutionProfileMismatchError) as refused:
        asyncio.run(
            recovering.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="bug-report")
            )
        )

    assert "tool_implementations" in {c.value for c in refused.value.changed_component_classes}
    assert tool.calls == []
    assert asyncio.run(store.load("bug-report")).status is SessionStatus.RUNNING
    assert _counts(store)[EventType.SESSION_FAILED] == 0


def test_recovery_leaves_a_closed_approval_to_its_live_owner(monkeypatch) -> None:
    import cayu.runtime._execution_profile_continuation as continuation

    before, after = _CONTEXT_CHANGES["context_selection"]
    store, tool = InMemorySessionStore(), _FileBug()
    original = continuation.ExecutionProfileContinuation.validate

    async def scenario():
        requested = await _pause(_app(store, context_policy=before))
        closed, release = asyncio.Event(), asyncio.Event()

        async def validate(self, **kwargs):
            if "deferred_component_classes" not in kwargs and "record_rejection" not in kwargs:
                closed.set()
                await release.wait()
            return await original(self, **kwargs)

        monkeypatch.setattr(continuation.ExecutionProfileContinuation, "validate", validate)
        owner = asyncio.create_task(
            _collect(
                _app(store, context_policy=after, tool=tool).resolve_tool_approval(
                    _approve(requested)
                )
            )
        )
        await closed.wait()
        # A worker's sweep recovers only sessions whose owner went quiet.
        recovered = await _app(store, context_policy=after, tool=tool).recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="bug-report", inactive_for_seconds=60)
        )
        release.set()
        return recovered, await owner

    recovered, owned = asyncio.run(scenario())

    assert recovered.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
    assert owned[-1].type is EventType.SESSION_FAILED
    assert tool.calls == [{"title": "Crash on save"}]
    assert _counts(store) == {
        EventType.TOOL_CALL_STARTED: 1,
        EventType.MODEL_STARTED: 1,
        EventType.SESSION_EXECUTION_PROFILE_REJECTED: 1,
        EventType.TASK_FAILED: 0,
        EventType.SESSION_FAILED: 1,
    }


def _closed_approval_worker(monkeypatch, *, cancel, ownership_clock, clock=None):
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore(ownership_clock=ownership_clock)
    tool = _crash_after_close(
        monkeypatch, store, tasks, "after_rejection", task=True, worker_id="worker"
    )
    task = asyncio.run(tasks.cancel_task("file-bug") if cancel else tasks.load_task("file-bug"))
    app = _app(
        store,
        context_policy=_CONTEXT_CHANGES["context_selection"][1],
        tool=tool,
        task_store=tasks,
        clock=clock or (lambda: task.lease_expires_at + timedelta(seconds=1)),
    )
    return app, store, tasks, task


@pytest.mark.parametrize("cancel", [False, True])
def test_closed_approval_recovery_observes_heartbeat_during_lease_clock_read(monkeypatch, cancel):
    now = datetime.now(UTC)
    app, store, tasks, task = _closed_approval_worker(
        monkeypatch, cancel=cancel, ownership_clock=lambda: now
    )
    now = task.lease_expires_at - timedelta(seconds=1)

    async def renew_before_expiry():
        nonlocal now
        await tasks.heartbeat(task.id, task.worker_id, claim_generation=task.claim_generation)
        now = task.lease_expires_at + timedelta(seconds=1)
        return now

    monkeypatch.setattr(tasks, "lease_clock", renew_before_expiry)

    async def scenario():
        try:
            session = await store.load(task.session_id)
            result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session.id)
            )
            assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
            renewed = await tasks.load_task(task.id)
            assert result.execution_lease_expires_at == renewed.lease_expires_at > now
            assert await store.load(session.id) == session
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_closed_approval_recovery_uses_app_clock_without_lease_clock_or_handoffs(monkeypatch):
    app_now = now = datetime.now(UTC)
    app, store, tasks, task = _closed_approval_worker(
        monkeypatch, cancel=False, ownership_clock=lambda: now, clock=lambda: app_now
    )
    monkeypatch.setattr(tasks, "supports_lease_clock", False)
    monkeypatch.setattr(tasks, "supports_exact_interrupted_task_handoffs", False)
    monkeypatch.setattr(tasks, "supports_interrupted_task_handoffs", False)
    # The store would allow settlement already, but recovery has only application time.
    now = task.lease_expires_at
    app_now = now - timedelta(seconds=1)

    async def scenario():
        nonlocal app_now
        try:
            request = IncompleteSessionRecoveryRequest(session_id=task.session_id)
            session = await store.load(task.session_id)
            live = await app.recover_incomplete_session(request)
            assert live.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
            assert live.execution_lease_expires_at == task.lease_expires_at
            assert await store.load(task.session_id) == session

            app_now = task.lease_expires_at
            recovered = await app.recover_incomplete_session(request)
            assert recovered.actions == (IncompleteSessionRecoveryAction.FAILED,)
            assert (await store.load(task.session_id)).status is SessionStatus.FAILED
            assert (await tasks.load_task(task.id)).status is TaskStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel", [False, True])
def test_closed_approval_worker_uses_expired_scan_without_lease_clock(monkeypatch, cancel):
    from cayu.tasks import run_task_worker_until_idle

    now = datetime.now(UTC)
    app, store, tasks, task = _closed_approval_worker(
        monkeypatch, cancel=cancel, ownership_clock=lambda: now
    )
    now = task.lease_expires_at + timedelta(seconds=1)
    monkeypatch.setattr(tasks, "supports_lease_clock", False)
    if not cancel:
        monkeypatch.setattr(tasks, "supports_exact_interrupted_task_handoffs", False)
        monkeypatch.setattr(tasks, "load_expired_interrupted_task_handoff_candidate", None)

    async def no_work(*args):
        raise AssertionError("The approved call already ran")

    async def scenario():
        try:
            assert await tasks.list_expired_interrupted_task_handoff_candidates() == [task]
            if cancel:
                assert await tasks.load_expired_interrupted_task_handoff_candidate(task.id) is None
            # Public recovery has neither a clock nor a positive exact lookup.
            result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=task.session_id)
            )
            assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
            assert result.execution_lease_expires_at == task.lease_expires_at
            assert "Cannot verify expiry" in result.message
            assert task.lease_expires_at.isoformat() in result.message
            assert "expired-owner scan" in result.message
            for _ in range(2):
                await run_task_worker_until_idle(
                    app, tasks, no_work, worker_id="replacement", reclaim=False
                )
            assert (await store.load(task.session_id)).status is SessionStatus.FAILED
            expected = TaskStatus.CANCELLED if cancel else TaskStatus.FAILED
            assert (await tasks.load_task(task.id)).status is expected
        finally:
            await app.aclose()

    asyncio.run(scenario())
    counts = _counts(store)
    assert counts[EventType.SESSION_FAILED] == counts[EventType.TOOL_CALL_STARTED] == 1
    assert counts[EventType.TASK_FAILED] == int(not cancel)


def test_closed_approval_recovery_leaves_requested_cancellation_to_the_worker(monkeypatch) -> None:
    from cayu.tasks.worker import _recover_expired_interrupted_task_handoffs

    now = datetime.now(UTC)
    store = InMemorySessionStore()
    tasks = InMemoryTaskStore(ownership_clock=lambda: now)
    tool = _crash_after_close(
        monkeypatch, store, tasks, "after_rejection", task=True, worker_id="worker"
    )
    pending = asyncio.run(tasks.cancel_task("file-bug"))
    assert pending.status_reason == "cancellation_requested"
    recovering = _app(
        store,
        context_policy=_CONTEXT_CHANGES["context_selection"][1],
        tool=tool,
        task_store=tasks,
        clock=lambda: now,
    )
    request = IncompleteSessionRecoveryRequest(session_id="bug-report")
    live = asyncio.run(recovering.recover_incomplete_session(request))
    assert live.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)

    now = pending.lease_expires_at + timedelta(seconds=1)
    recovered = asyncio.run(recovering.recover_incomplete_session(request))
    assert recovered.status is SessionStatus.FAILED
    assert asyncio.run(tasks.load_task(pending.id)) == pending
    counts = _counts(store)
    assert counts[EventType.SESSION_FAILED] == 1
    assert counts[EventType.TASK_FAILED] == 0

    asyncio.run(
        _recover_expired_interrupted_task_handoffs(
            recovering, tasks, worker_id="next-worker", after=None, limit=10, stop=None
        )
    )
    assert asyncio.run(tasks.load_task(pending.id)).status is TaskStatus.CANCELLED


def test_an_approval_retry_replays_the_task_failure_recovery_wrote() -> None:
    from tests.core.task_terminalization_conformance import task_backed_session_invocation

    from cayu.runtime._continuation_task_failure import (
        ApprovalTaskFailureIdentity,
        approval_task_failure_receipt_matches,
        approval_task_recovery_terminalization_request,
        approval_task_terminalization_idempotency_key,
    )

    identity = ApprovalTaskFailureIdentity(
        approval_id="approval-1",
        tool_round_id="round-1",
        tool_call_id="call-1",
        resolution_request_digest="digest-1",
    )

    async def scenario() -> bool:
        tasks = InMemoryTaskStore()
        await tasks.create_task(TaskCreate(task_id="file-bug", type="file"))
        claimed = await tasks.claim_task("worker-1", lease_seconds=1)
        attached = await tasks.attach_task(
            claimed.id,
            session_id="bug-report",
            session_invocation=await task_backed_session_invocation(
                tasks, claimed.id, "bug-report"
            ),
            worker_id=claimed.worker_id,
            claim_generation=claimed.claim_generation,
        )
        await asyncio.sleep(1.05)
        # Recovery fails the task for the worker's expired claim.
        await tasks.recover_attached_task_failure(
            approval_task_recovery_terminalization_request(
                task_id="file-bug",
                task_worker_id="worker-1",
                claim_generation=claimed.claim_generation,
                session_id="bug-report",
                identity=identity,
            ),
            session_id="bug-report",
            session_instance_id=attached.session_instance_id,
        )
        # The worker's own retry of the approval then proves the same failure.
        return approval_task_failure_receipt_matches(
            receipt=await tasks.load_task_terminalization_receipt(
                "file-bug",
                approval_task_terminalization_idempotency_key(
                    task_id="file-bug", session_id="bug-report", identity=identity
                ),
            ),
            task=await tasks.load_task("file-bug"),
            task_id="file-bug",
            task_worker_id="worker-1",
            task_handoff_id=attached.interrupted_handoff_id,
            session_id="bug-report",
            session_instance_id=attached.session_instance_id,
            identity=identity,
        )

    assert asyncio.run(scenario())
