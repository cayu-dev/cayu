from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import pytest
from tests.core.test_before_tool_round import (
    BACKENDS,
    EMPTY,
    _assert_calls_are_answered,
    _collect,
    _request,
    _resolve,
    _results,
    _resume,
)
from tests.core.test_require_final_tool import _app, _ApprovalPolicy, _Tool
from tests.core.test_session_execution_presence import _stores

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunOutcome, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.messages import ToolCallPart
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runtime import (
    REPEATED_TOOL_CALL_REASON,
    BeforeToolRoundContext,
    RepeatedToolCallPolicy,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, Session
from cayu.tools import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.vaults import REDACTED_SECRET


def _step(*calls):
    """One model response; every call is ``(name, arguments, id)``."""
    return [
        *(ModelStreamEvent.tool_call(name=n, arguments=a, id=i) for n, a, i in calls),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _same(count, start=0, name="look", arguments=None):
    return [_step((name, arguments or {"q": 1}, f"c{start + n}")) for n in range(count)]


def _became(transcript):
    """What became of each call: ``ran``, or why it didn't."""
    return [
        ((r.structured or {}).get("reason") or "refused").removeprefix("loop_policy_")
        if r.is_error
        else "ran"
        for r in _results(transcript)
    ]


class _Deny(ToolPolicy):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:deny", behavior_version="1", implementation_version="1"
    )

    async def authorize(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason="Not now.")


class _Block(RuntimeHook):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:block", behavior_version="1", implementation_version="1"
    )

    async def before_tool_call(self, context):
        return BeforeToolCallDecision(action="block", block_reason="Not now.")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("limit", [9, 2])
def test_which_call_runs_and_which_ends_the_run(limit, backend, request, sqlite_resources):
    """The documented table, in one run and again over resumes after a step limit."""
    look, policy = _Tool("look"), RepeatedToolCallPolicy(warn_at=3, stop_at=5)
    provider = ScriptedModelProvider(_same(10, arguments={"q": "private-argument"}))

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, reopen):
            sid = uuid4().hex
            app = _app(store, provider, look)
            events = await _collect(app.run(_request(policy, session_id=sid, max_steps=limit)))
            while events[-1].payload.get("interruption_type") == "limit_reached":
                app = _app(reopen(), provider, look)
                events = await _collect(app.resume(_continue(policy, sid, limit)))
            return events, await store.load_transcript(sid)

    events, transcript = asyncio.run(scenario())
    outcome = RunOutcome.from_events(events)
    assert outcome.interruption.reason == REPEATED_TOOL_CALL_REASON
    assert events[-1].payload["policy_metadata"] == {"tool_name": "look", "count": 5, "stop_at": 5}
    assert _became(transcript) == ["ran", "ran", "answered", "ran", "stopped"]
    assert look.calls == 3 and len(provider.requests) == 5
    assert "3 times in a row" in _results(transcript)[2].content
    _assert_calls_are_answered(transcript)
    decided = [e.payload for e in events if "before_tool_round" in e.type]
    assert decided and "private-argument" not in json.dumps(decided)


def _continue(policy, sid, limit):
    return ResumeRequest(
        session_id=sid,
        messages=[Message.text("user", "Go on.")],
        loop_policies=(policy,),
        **({} if limit is None else {"max_steps": limit}),
    )


A, B = ("look", {"q": 1}), ("other", {})


@pytest.mark.parametrize(
    ("steps", "became"),
    [
        pytest.param(
            [
                [("look", {"a": 1, "b": 2})],
                [("look", {"b": 2.0, "a": 1})],
                [("look", {"a": 1, "b": 2})],
            ],
            ["ran", "answered", "ran"],
            id="key order and number spelling",
        ),
        pytest.param(
            [[A], [("look", {"q": 2})], [A], [("look", {"q": 2})], [A]],
            ["ran"] * 5,
            id="another call in between",
        ),
        pytest.param([[A], None, [A], None, [A]], ["ran"] * 3, id="text in between"),
        pytest.param(
            [[A, B], [B, A], [A, B], [B, A]],
            ["ran", "ran", "answered", "skipped", "ran", "ran", "stopped", "stopped"],
            id="the same calls in another order",
        ),
        pytest.param(
            [[A, A, B], [B, B, A]],
            ["answered", "answered", "skipped", "ran", "ran", "ran"],
            id="one warning in a row, whichever call leads",
        ),
        pytest.param([[A] * 4], ["stopped"] * 4, id="copies in one response"),
        pytest.param([[("poll", {})]] * 6, ["ran"] * 6, id="a tool left out"),
    ],
)
def test_what_counts_as_the_same_call_in_a_row(steps, became):
    follow_up = [
        ModelStreamEvent.text_delta("Still at it."),
        ModelStreamEvent.completed({"finish_reason": "stop", "end_turn": False}),
    ]
    script = [
        follow_up
        if calls is None
        else _step(*((*call, f"c{n}-{i}") for i, call in enumerate(calls)))
        for n, calls in enumerate(steps)
    ]
    policy = RepeatedToolCallPolicy(warn_at=2, stop_at=4, ignore_tools=["poll"])

    async def scenario():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider([*script, EMPTY])
        app = _app(store, provider, _Tool("look"), _Tool("other"), _Tool("poll"))
        await _collect(app.run(_request(policy)))
        return await store.load("s"), await store.load_transcript("s")

    session, transcript = asyncio.run(scenario())
    ended = became[-1] == "stopped"
    assert session.status == (SessionStatus.INTERRUPTED if ended else SessionStatus.COMPLETED)
    assert _became(transcript) == became


@pytest.mark.parametrize("why", ["failed", "denied", "blocked", "unknown"])
def test_a_call_counts_whatever_became_of_it(why):
    look = _Tool("look", failures=9 if why == "failed" else 0)
    name = "missing" if why == "unknown" else "look"
    policy = RepeatedToolCallPolicy(warn_at=3, stop_at=5)

    async def scenario():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider(_same(9, name=name))
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            runtime_hooks=[_Block()] if why == "blocked" else None,
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="support", model="scripted-model"),
            tools=[look],
            tool_policy=_Deny() if why == "denied" else None,
        )
        events = await _collect(app.run(_request(policy, max_steps=9)))
        return RunOutcome.from_events(events), await store.load_transcript("s")

    outcome, transcript = asyncio.run(scenario())
    # The transcript is read again after the third call is answered; the row goes on.
    assert outcome.interruption.reason == REPEATED_TOOL_CALL_REASON
    became = _became(transcript)
    assert len(became) == 5 and became[2] == "answered" and became[4] == "stopped"
    assert look.calls == (3 if why == "failed" else 0)
    _assert_calls_are_answered(transcript)


def test_denied_calls_that_share_an_id_are_told_apart():
    """Providers may use an id again in the next response."""
    calls = [1, 2, 1, 2, 1, 1, 1, 1, 1]

    async def scenario():
        store = InMemorySessionStore()
        script = [_step(("look", {"q": q}, "same")) for q in calls]
        app = _app(store, ScriptedModelProvider(script), _Tool("look"), tool_policy=_Deny())
        policy = RepeatedToolCallPolicy(warn_at=3, stop_at=5)
        await _collect(app.run(_request(policy, max_steps=9)))
        return _became(await store.load_transcript("s"))

    became = asyncio.run(scenario())
    assert [n for n, what in enumerate(became) if what == "answered"] == [6]
    assert became[-1] == "stopped" and len(became) == 9


def test_a_run_remembers_one_row_of_digests(monkeypatch):
    from cayu.runtime._session_run.before_tool_round import ToolRoundPolicyRun

    kept, remember = [], ToolRoundPolicyRun._remember

    def recorded(self, *args):
        remember(self, *args)
        kept.append([dict(entry) for entry in self._asked])

    monkeypatch.setattr(ToolRoundPolicyRun, "_remember", recorded)
    other = _same(2, 5, arguments={"q": "private-argument"})

    async def scenario():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider([*_same(2), *other, *_same(1, 9), EMPTY])
        app = _app(store, provider, _Tool("look"))
        await _collect(app.run(_request(RepeatedToolCallPolicy(warn_at=3, stop_at=5))))
        await _resume(app, RepeatedToolCallPolicy(warn_at=3, stop_at=5))

    asyncio.run(scenario())
    assert [len(row) for row in kept] == [1, 2, 1, 2, 1]
    assert "private-argument" not in repr(kept)


def test_a_denied_row_starts_again_in_another_run():
    policy = RepeatedToolCallPolicy(warn_at=3, stop_at=5)

    async def scenario():
        store = InMemorySessionStore()
        app = _app(store, ScriptedModelProvider(_same(9)), _Tool("look"), tool_policy=_Deny())
        await _collect(app.run(_request(policy, max_steps=2)))
        await _collect(app.resume(_continue(policy, "s", 2)))
        return _became(await store.load_transcript("s"))

    assert "answered" not in asyncio.run(scenario())


def test_an_approved_call_runs_and_an_answered_one_is_never_asked_about():
    look, policy = _Tool("look"), RepeatedToolCallPolicy(warn_at=2, stop_at=4)

    async def scenario():
        store = InMemorySessionStore()
        app = _app(store, ScriptedModelProvider(_same(9)), look, tool_policy=_ApprovalPolicy())
        events = first = await _collect(app.run(_request(policy)))
        # The second call is answered, so the next one a person sees is the third.
        second = await _resolve(app, policy, first)
        last = await _resolve(app, policy, second)
        events = [*first, *second, *last]
        return events, _became(await store.load_transcript("s"))

    events, became = asyncio.run(scenario())
    assert became == ["ran", "answered", "ran", "stopped"] and look.calls == 2
    assert len([e for e in events if e.type == "tool.call.approval_requested"]) == 2
    assert RunOutcome.from_events(events).interruption.reason == REPEATED_TOOL_CALL_REASON


def test_a_new_turn_or_a_policys_stop_starts_a_new_row():
    look, policy = _Tool("look"), RepeatedToolCallPolicy(warn_at=2, stop_at=3)

    async def scenario():
        store = InMemorySessionStore()
        steps = [*_same(1), EMPTY, *_same(1, 1), EMPTY, *_same(5, 2)]
        app = _app(store, ScriptedModelProvider(steps), look)
        await _collect(app.run(_request(policy)))
        for _ in range(2):
            await _resume(app, policy, "Look again.")
        await _collect(app.resume(_continue(policy, "s", None)))
        return _became(await store.load_transcript("s"))

    assert asyncio.run(scenario()) == [
        *("ran", "ran"),
        *("ran", "answered", "stopped"),
        *("ran", "answered"),
    ]


def test_the_shipped_policy_copies_nothing_from_a_long_turn(monkeypatch):
    from cayu.runtime import loop_policies

    def refused(*_):
        raise AssertionError("The policy reads references, back over its row only.")

    monkeypatch.setattr(loop_policies, "detach_message", refused)
    keys, key = [], loop_policies.tool_call_key
    monkeypatch.setattr(loop_policies, "tool_call_key", lambda *a: keys.append(a) or key(*a))
    steps = [step for n in range(20) for step in _same(1, n, arguments={"q": n})]

    async def scenario():
        app = _app(InMemorySessionStore(), ScriptedModelProvider([*steps, EMPTY]), _Tool("look"))
        events = await _collect(
            app.run(_request(RepeatedToolCallPolicy(warn_at=2, stop_at=3), max_steps=30))
        )
        assert events[-1].type == "session.completed"

    asyncio.run(scenario())
    # One earlier response at most is hashed per round.
    assert len(keys) <= 20


def test_arguments_that_may_hold_a_later_secret_are_not_shown(monkeypatch):
    from cayu.runtime import _loop_policy_closure

    monkeypatch.setattr(
        _loop_policy_closure, "registered_environment_secret_resolution_scope", lambda _: "dynamic"
    )

    async def scenario():
        store = InMemorySessionStore()
        app = _app(store, ScriptedModelProvider(_same(9)), _Tool("look"))
        await _collect(app.run(_request(RepeatedToolCallPolicy(warn_at=3, stop_at=5))))
        return await store.load_transcript("s")

    transcript = asyncio.run(scenario())
    shown = [p.arguments_state for m in transcript for p in m.content if p.type == "tool_call"]
    # The run itself still knows the call it answered.
    assert shown == ["finalized", "finalized", "unavailable", "finalized", "unavailable"]
    assert _became(transcript)[-1] == "stopped"


def test_redacted_arguments_are_no_evidence_of_the_same_call():
    """Two different secrets look the same in a transcript."""
    call = ToolCallPart(tool_call_id="c", tool_name="look", arguments={"q": REDACTED_SECRET})
    context = BeforeToolRoundContext(
        session=Session.model_construct(id="s"),
        tool_calls=(call,),
        step=5,
        max_steps=None,
        metadata={},
        _messages=(Message(role="assistant", content=[call]),) * 4,
    )
    policy = RepeatedToolCallPolicy(warn_at=2, stop_at=3)
    assert asyncio.run(policy.before_tool_round(context)).action == "proceed"


def test_the_numbers_are_checked_and_the_identity_follows_the_configuration():
    for warn_at, stop_at in [(1, 3), (True, 3), (2, 2), (3, 2), (2, 3.0)]:
        with pytest.raises(ValueError):
            RepeatedToolCallPolicy(warn_at=warn_at, stop_at=stop_at)
    with pytest.raises(TypeError):
        RepeatedToolCallPolicy(warn_at=2, stop_at=3, ignore_tools="poll")

    def identity(**more):
        return RepeatedToolCallPolicy(warn_at=2, stop_at=3, **more).execution_profile_identity

    assert identity(ignore_tools=["a", "b"]) == identity(ignore_tools=["b", "a"])
    assert identity() != identity(ignore_tools=["a"])
