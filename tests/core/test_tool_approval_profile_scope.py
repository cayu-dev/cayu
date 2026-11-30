"""Approving a recorded call compares only what running that call reads.

The rest of the execution profile is compared before the model continues.
"""

from __future__ import annotations

import asyncio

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
from cayu.sessions.records import SessionStatus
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


def _app(store, *, context_policy, tool=None, profile_policy=None, task_store=None) -> CayuApp:
    app = CayuApp(
        session_store=store,
        task_store=task_store,
        execution_profile_policy=profile_policy,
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


@pytest.mark.parametrize("crash_before_session_failure", [False, True])
def test_a_task_owned_approval_replays_its_settled_failure(
    monkeypatch, crash_before_session_failure: bool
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
        if crash_before_session_failure:
            update_status = store.update_status

            async def crash_on_failure(session_id, status, *args, **kwargs):
                if status is SessionStatus.FAILED:
                    raise _Crash()
                return await update_status(session_id, status, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(store, "update_status", crash_on_failure)
                with pytest.raises(_Crash):
                    await _collect(app().resolve_tool_approval(_approve(requested)))
            assert (await tasks.load_task("file-bug")).status is TaskStatus.FAILED
            assert (await store.load("bug-report")).status is SessionStatus.RUNNING
        else:
            first = await _collect(app().resolve_tool_approval(_approve(requested)))
            assert [e.type for e in first][-2:] == [
                EventType.TASK_FAILED,
                EventType.SESSION_FAILED,
            ]
        # An exact retry in a new process replays or finishes the settled failure.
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
    assert (EventType.SESSION_FAILED in [e.type for e in retried]) is crash_before_session_failure
