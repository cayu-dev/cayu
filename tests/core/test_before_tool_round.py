from __future__ import annotations

import asyncio
import itertools
import json
import os
import sys
from uuid import uuid4

import pytest
from tests.core.test_require_final_tool import _app, _ApprovalPolicy, _Tool
from tests.core.test_session_execution_presence import _stores
from tests.core.test_targeted_tool_grants import _codec

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunOutcome, RunRequest, SessionStatus
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.budgets import RunLimits
from cayu.evals import ScriptedModelProvider
from cayu.observability.hooks import RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runtime import BeforeToolRoundDecision, LoopPolicy, RequireFinalTool
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, InterruptSessionRequest, run_once
from cayu.storage import PostgresSessionStore, SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tool_inventory import tool_usage_contribution
from cayu.tools import SubagentSpec, SubagentTool
from cayu.vaults import REDACTED_SECRET, SecretRedactor

EMPTY = [ModelStreamEvent.completed({"finish_reason": "stop"})]
SECRET = "workload-secret-value"
BACKENDS = ["memory", "sqlite", "postgres"]
Decision = BeforeToolRoundDecision


def _step(*names, start=0):
    return [
        *(
            ModelStreamEvent.tool_call(name=name, arguments={}, id=f"c{start}-{n}")
            for n, name in enumerate(names)
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _looks(count, start=0):
    return [_step("look", start=start + n) for n in range(count)]


class _Deciding(LoopPolicy):
    """``decide`` gets the context and how many rounds the turn already had."""

    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:deciding", behavior_version="1", implementation_version="1"
    )

    def __init__(self, decide):
        self.decide, self.seen = decide, []

    async def before_tool_round(self, context):
        rounds = sum(message.role == "tool" for message in context.messages)
        self.seen.append((rounds, [call.tool_call_id for call in context.tool_calls]))
        decision = self.decide(context, rounds)
        return await decision if asyncio.iscoroutine(decision) else decision


def _stop_at(rounds):
    return _Deciding(
        lambda _, seen: (
            Decision.interrupt("no_progress", metadata={"rounds": seen})
            if seen == rounds
            else Decision.proceed()
        )
    )


async def _collect(stream):
    return [event async for event in stream]


def _request(*policies, **more):
    return RunRequest(
        agent_name="support",
        session_id=more.pop("session_id", "s"),
        messages=[Message.text("user", "Go.")],
        loop_policies=policies,
        **more,
    )


async def _resume(app, policy, text="Continue.", session_id="s", **more):
    return await _collect(
        app.resume(
            ResumeRequest(
                session_id=session_id,
                messages=[Message.text("user", text)],
                loop_policies=(policy,),
                **more,
            )
        )
    )


async def _resolve(app, policy, events, decision=ToolApprovalDecision.APPROVE):
    pending = next(e for e in events if e.type == "tool.call.approval_requested")
    return await _collect(
        app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=pending.session_id,
                approval_id=pending.payload["approval"]["approval_id"],
                tool_round_id=pending.payload["tool_round_id"],
                tool_call_id=pending.payload["tool_call_id"],
                decision=decision,
                loop_policies=(policy,),
            )
        )
    )


def _results(transcript):
    return [part for m in transcript if m.role == "tool" for part in m.content]


def _assert_calls_are_answered(transcript):
    """Every requested call has exactly one result, right after its response."""
    waiting = []
    for message in transcript:
        if message.role == "tool":
            for part in message.content:
                waiting.remove(part.tool_call_id)
            continue
        assert not waiting
        if message.role == "assistant":
            waiting = [p.tool_call_id for p in message.content if p.type == "tool_call"]
    assert not waiting


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_policy_answers_a_round_and_later_ends_the_run(backend, request, sqlite_resources):
    look, other = _Tool("look"), _Tool("other")

    def decide(context, rounds):
        if rounds == 1:
            return Decision.answer("Wrap up.", tool_call_ids=[context.tool_calls[0].tool_call_id])
        if rounds == 3:
            return Decision.interrupt("no_progress", metadata={"rounds": rounds})
        return Decision.proceed()

    policy = _Deciding(decide)
    provider = ScriptedModelProvider([_step("look", "other", start=n) for n in range(9)])

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, _):
            sid = uuid4().hex
            events = await _collect(
                _app(store, provider, look, other).run(_request(policy, session_id=sid))
            )
            return events, await store.load(sid), await store.load_transcript(sid)

    events, session, transcript = asyncio.run(scenario())
    assert session.status == SessionStatus.INTERRUPTED
    outcome = RunOutcome.from_events(events)
    assert outcome.interruption.reason == "no_progress"
    assert events[-1].payload["policy_metadata"] == {"rounds": 3}
    assert look.calls == other.calls == 2 and len(provider.requests) == 4
    _assert_calls_are_answered(transcript)
    # Each call of a closed round says what happened to it, and only that.
    results = _results(transcript)
    assert results[2].content == "Wrap up."
    assert "did not fail" in results[3].content and "Ask for this call again" in results[3].content
    assert [r.structured["reason"] for r in (*results[2:4], *results[6:])] == [
        "loop_policy_answered",
        "loop_policy_skipped",
        "loop_policy_stopped",
        "loop_policy_stopped",
    ]
    # No message is added, and what the model saw before stays as it was.
    assert [m.role for m in transcript].count("user") == 1
    before = provider.requests[1].messages
    assert provider.requests[2].messages[: len(before)] == before
    selected = [e for e in events if e.type == "custom.loop.before_tool_round.selected"]
    assert [e.payload["action"] for e in selected] == ["answer", "interrupt"]
    # A call that never ran is neither a use nor a failure of the tool.
    closed = [e for e in events if e.type == "tool.call.blocked"]
    assert [e.payload["blocked_by"] for e in closed] == ["loop_policy"] * 4
    assert not [e for e in events if e.type == "tool.call.failed"]
    usage = [use for e in events if (use := tool_usage_contribution(e)) is not None]
    assert [use.outcome for use in usage] == ["completed"] * 4


def test_a_closed_call_runs_no_hook_and_asks_no_person():
    seen = []

    class Hook(RuntimeHook):
        async def before_tool_call(self, context):
            seen.append(("before", context.tool_call_id))

        async def after_tool_call(self, context):
            seen.append(("after", context.tool_call_id))

    look = _Tool("look")
    policy = _Deciding(
        lambda _, rounds: Decision.answer("Not now.") if rounds == 1 else Decision.proceed()
    )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False, runtime_hooks=[Hook()])
        app.register_provider(ScriptedModelProvider([*_looks(3), EMPTY]), default=True)
        app.register_agent(
            AgentSpec(name="support", model="scripted-model"),
            tools=[look],
            tool_policy=_ApprovalPolicy(),
        )
        first = await _collect(app.run(_request(policy)))
        second = await _resolve(app, policy, first)
        third = await _resolve(app, policy, second)
        return [*first, *second, *third], await store.load("s")

    events, session = asyncio.run(scenario())
    assert session.status == SessionStatus.COMPLETED and look.calls == 2
    assert len([e for e in events if e.type == "tool.call.approval_requested"]) == 2
    # A round that waited for a person isn't judged again once it is approved.
    assert policy.seen == [(0, ["c0-0"]), (1, ["c1-0"]), (2, ["c2-0"])]
    assert seen == [("before", "c0-0"), ("after", "c0-0"), ("before", "c2-0"), ("after", "c2-0")]


def test_without_such_a_policy_nothing_is_read_or_published(monkeypatch):
    from cayu.runtime._session_run.before_tool_round import ToolRoundPolicyRun

    def unused(*_, **__):
        raise AssertionError("No policy implements before_tool_round.")

    monkeypatch.setattr(ToolRoundPolicyRun, "before_tool_round", unused)

    async def scenario():
        app = _app(
            InMemorySessionStore(), ScriptedModelProvider([*_looks(3), EMPTY]), _Tool("look")
        )
        return await _collect(app.run(_request(RequireFinalTool(["look"]))))

    events = asyncio.run(scenario())
    assert events[-1].type == "session.completed"
    assert not [e for e in events if "before_tool_round" in e.type]


def test_the_turn_is_read_once_and_policies_share_its_messages(monkeypatch):
    from cayu.runtime._session_run.before_tool_round import ToolRoundPolicyRun

    reads, held = [], []
    stored_turn = ToolRoundPolicyRun._stored_turn

    async def counted(self, *args):
        reads.append(args)
        return await stored_turn(self, *args)

    monkeypatch.setattr(ToolRoundPolicyRun, "_stored_turn", counted)

    class Keeps(LoopPolicy):
        async def before_tool_round(self, context):
            held.append(context._messages)
            return Decision.proceed()

    async def scenario():
        app = _app(
            InMemorySessionStore(), ScriptedModelProvider([*_looks(6), EMPTY]), _Tool("look")
        )
        await _collect(app.run(_request(Keeps())))

    asyncio.run(scenario())
    assert len(reads) == 1 and [len(turn) for turn in held] == [1, 3, 5, 7, 9, 11]
    for shorter, longer in itertools.pairwise(held):
        assert all(a is b for a, b in zip(shorter, longer, strict=False))


@pytest.mark.parametrize("end", ["completed", "completion tool", "limit", "policy", "fork"])
def test_what_belongs_to_the_turn(end):
    from cayu.runtime import ToolCompletionPolicy
    from cayu.sessions import ForkSessionRequest
    from cayu.tools import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

    class Done(Tool):
        spec = ToolSpec(name="done", description="End the turn.", effect=ToolEffect.NONE)

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return ToolResult(content="done")

    steps = {
        "completed": [*_looks(2), EMPTY],
        "completion tool": [*_looks(2), _step("done", start=8)],
    }.get(end, _looks(3))
    more = {
        "completion tool": {"tool_completion": ToolCompletionPolicy(tool_names=["done"])},
        "limit": {"max_steps": 2},
        "fork": {"max_steps": 2},
    }.get(end, {})
    if end in {"limit", "fork"}:
        steps = steps[:2]
    policy = _stop_at(2 if end == "policy" else 9)

    async def scenario():
        store = InMemorySessionStore()
        provider = ScriptedModelProvider([*steps, *_looks(1, 20), EMPTY])
        app = _app(store, provider, _Tool("look"), Done())
        await _collect(app.run(_request(policy, **more)))
        policy.seen.clear()
        sid = "s"
        if end == "fork":
            sid = "forked"
            await _collect(
                app.fork_session(ForkSessionRequest(source_session_id="s", session_id=sid))
            )
        more.pop("max_steps", None)
        await _resume(app, policy, session_id=sid, **more)

    asyncio.run(scenario())
    # Only a turn that something else cut off goes on.
    assert policy.seen[0] == (2 if end == "limit" else 0, ["c20-0"])


def _secret_app(store, provider, tool):
    app = CayuApp(session_store=store, secret_redactor=SecretRedactor(SECRET), enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="support", model="scripted-model"), tools=[tool])
    return app


def _raise(*_):
    raise RuntimeError(f"broken by {SECRET}")


@pytest.mark.parametrize(
    "decide",
    [_raise, lambda *_: None, lambda *_: Decision.answer("No.", tool_call_ids=["another"])],
)
def test_a_policy_that_fails_ends_the_run_with_its_round_closed(decide):
    look = _Tool("look")

    async def scenario():
        store = InMemorySessionStore(public_authority_alias_codec=_codec())
        app = _secret_app(store, ScriptedModelProvider([_step("look", "look"), EMPTY]), look)
        events = await _collect(app.run(_request(_Deciding(decide))))
        failed = await store.load("s"), await store.load_checkpoint("s")
        closed = await store.load_transcript("s")
        await _resume(app, _Deciding(decide))
        return events, failed, closed, await store.load("s")

    events, (session, checkpoint), closed, resumed = asyncio.run(scenario())
    assert session.status == SessionStatus.FAILED
    assert "pending_tool_round" not in checkpoint
    _assert_calls_are_answered(closed)
    [failure] = [e for e in events if e.type == "custom.loop.before_tool_round.failed"]
    assert SECRET not in failure.model_dump_json()
    # The next message goes straight to the model: no approval is asked for the lost calls.
    assert resumed.status == SessionStatus.COMPLETED and look.calls == 0


def test_a_secret_in_a_decision_is_redacted_everywhere():
    held = {"held": SECRET, "counts": {SECRET: 2}}

    def decide(_, rounds):
        if not rounds:
            return Decision.answer(f"Say {SECRET}", reason=f"saw {SECRET}", metadata=held)
        return Decision.interrupt(f"saw {SECRET}", metadata=held)

    async def scenario():
        store = InMemorySessionStore(public_authority_alias_codec=_codec())
        app = _secret_app(store, ScriptedModelProvider(_looks(2)), _Tool("look"))
        events = await _collect(app.run(_request(_Deciding(decide))))
        return events, await store.load_checkpoint("s"), await store.load_transcript("s")

    events, checkpoint, transcript = asyncio.run(scenario())
    assert RunOutcome.from_events(events).interruption.reason == f"saw {REDACTED_SECRET}"
    assert events[-1].payload["policy_metadata"]["held"] == REDACTED_SECRET
    assert _results(transcript)[0].content == f"Say {REDACTED_SECRET}"
    stored = json.dumps(checkpoint) + "".join(
        item.model_dump_json() for item in [*transcript, *events]
    )
    assert SECRET not in stored


def test_the_first_policy_to_end_the_run_wins_over_an_answer():
    asked = []

    def policy(name, decision):
        return _Deciding(lambda *_: asked.append(name) or decision)

    async def scenario(*policies):
        store = InMemorySessionStore()
        app = _app(store, ScriptedModelProvider([*_looks(1), EMPTY]), _Tool("look"))
        events = await _collect(app.run(_request(*policies)))
        return RunOutcome.from_events(events), _results(await store.load_transcript("s"))

    answers = policy("one", Decision.answer("One.")), policy("two", Decision.answer("Two."))
    _, [result] = asyncio.run(scenario(*answers))
    assert result.content == "One." and asked == ["one", "two"]
    asked.clear()
    ends = policy("end", Decision.interrupt("enough"))
    outcome, _ = asyncio.run(scenario(answers[0], ends, answers[1]))
    assert outcome.interruption.reason == "enough" and asked == ["one", "end"]


def test_a_run_limit_reached_in_the_same_round_ends_the_run_first():
    policy = _stop_at(2)

    async def scenario():
        app = _app(InMemorySessionStore(), ScriptedModelProvider(_looks(4)), _Tool("look"))
        return await _collect(app.run(_request(policy, limits=RunLimits(max_tool_calls=2))))

    events = asyncio.run(scenario())
    assert events[-1].payload["interruption_type"] == "limit_reached"
    assert len(policy.seen) == 2


@pytest.mark.parametrize("end", ["cancel", "stop"])
def test_a_cancelled_caller_or_a_stop_wins_over_a_policy_still_deciding(end):
    look = _Tool("look")

    async def scenario():
        store = InMemorySessionStore()
        app = _app(store, ScriptedModelProvider(_looks(3)), look)
        entered = asyncio.Event()

        async def wait():
            entered.set()
            await asyncio.Event().wait()

        policy = _Deciding(lambda _, rounds: wait() if rounds == 2 else Decision.proceed())
        run = asyncio.create_task(_collect(app.run(_request(policy))))
        await asyncio.wait_for(entered.wait(), 30)
        if end == "cancel":
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            await _collect(app.interrupt_session(InterruptSessionRequest(session_id="s")))
            await run
        checkpoint = await store.load_checkpoint("s")
        return await store.load("s"), checkpoint, await store.load_transcript("s")

    session, checkpoint, transcript = asyncio.run(scenario())
    assert session.status == SessionStatus.INTERRUPTED
    assert look.calls == 2 and "pending_tool_round" not in checkpoint
    _assert_calls_are_answered(transcript)


def test_run_once_returns_the_ending_and_a_parent_goes_on():
    look = _Tool("look")

    def spawn(call_id):
        arguments = {"agent": "child", "task": "Look."}
        return [
            ModelStreamEvent.tool_call(name="subagent", arguments=arguments, id=call_id),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    async def scenario():
        app = _app(InMemorySessionStore(), ScriptedModelProvider(_looks(1)), look)
        first = await run_once(app, _request(_stop_at(0)))
        again = await run_once(app, _request(_stop_at(0)))
        # The child's own policy ends the child. The parent's answers its second request.
        store = InMemorySessionStore()
        family = _app(
            store, ScriptedModelProvider([spawn("p1"), _step("look"), spawn("p2"), EMPTY])
        )
        family.register_agent(
            AgentSpec(name="child", model="scripted-model"),
            tools=[look],
            loop_policies=[_stop_at(0)],
        )
        answer = _Deciding(
            lambda _, rounds: Decision.answer("Go on alone.") if rounds else Decision.proceed()
        )
        family.register_agent(
            AgentSpec(name="parent", model="scripted-model"),
            tools=[SubagentTool(family, agents={"child": SubagentSpec(agent_name="child")})],
            loop_policies=[answer],
        )
        message = Message.text("user", "Go.")
        await _collect(
            family.run(RunRequest(agent_name="parent", session_id="p", messages=[message]))
        )
        children = [s for s in (await store.list_sessions()).sessions if s.agent_name == "child"]
        return first, again, await store.load("p"), await store.load_transcript("p"), children

    first, again, parent, transcript, children = asyncio.run(scenario())
    assert first.interruption.reason == again.interruption.reason == "no_progress"
    assert look.calls == 0
    ended, answered = _results(transcript)
    assert "no_progress" in ended.model_dump_json() and answered.content == "Go on alone."
    assert parent.status == SessionStatus.COMPLETED and len(children) == 1


# The worker process dies as a round is closed, for a policy or for a run limit.
def _run_child():
    cause, point = os.environ["CAYU_TEST_CAUSE"], os.environ["CAYU_TEST_POINT"]

    async def scenario():
        target = os.environ["CAYU_TEST_STORE"]
        store = (
            SQLiteSessionStore(target)
            if os.environ["CAYU_TEST_BACKEND"] == "sqlite"
            else PostgresSessionStore(target, min_size=1, max_size=2, schema_mode=SchemaMode.CREATE)
        )
        app = _app(store, ScriptedModelProvider(_looks(4)), _Tool("look"))
        finalization = app._session_engine._session_finalization
        close = finalization._close_limited_tool_round

        async def dying(*args, **kwargs):
            if point == "closed":
                async for _ in close(*args, **kwargs):
                    pass
            os._exit(137)
            yield

        finalization._close_limited_tool_round = dying
        policy = _stop_at(2 if cause == "policy" else 9)
        limits = {"limits": RunLimits(max_tool_calls=2)} if cause == "limit" else {}
        await _collect(
            app.run(_request(policy, session_id=os.environ["CAYU_TEST_SESSION"], **limits))
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("point", ["open", "closed"])
def test_a_crash_leaves_what_a_run_limit_leaves(point, backend, request, sqlite_resources):
    async def crash(cause, store, reopen):
        sid = uuid4().hex
        child = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "from tests.core.test_before_tool_round import _run_child; _run_child()",
            env={
                **os.environ,
                "CAYU_TEST_CAUSE": cause,
                "CAYU_TEST_POINT": point,
                "CAYU_TEST_BACKEND": backend,
                "CAYU_TEST_SESSION": sid,
                "CAYU_TEST_STORE": str(store.path)
                if backend == "sqlite"
                else request.getfixturevalue("postgres_dsn"),
            },
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await child.communicate()
        assert child.returncode == 137, stderr.decode()

        look, policy, store = _Tool("look"), _stop_at(9), reopen()
        app = _app(store, ScriptedModelProvider([*_looks(1, 20), EMPTY]), look)
        await app.recover_abandoned_sessions(inactive_for_seconds=0)
        ended = [e for e in await store.load_events(sid) if e.type == "session.interrupted"][-1]
        waits = "pending_tool_approval" in await store.load_checkpoint(sid)
        if waits:
            events = await store.load_events(sid)
            await _resolve(app, policy, events, ToolApprovalDecision.DENY)
        else:
            await _resume(app, policy, session_id=sid)
        transcript = await store.load_transcript(sid)
        _assert_calls_are_answered(transcript)
        # A denied round goes on in the same run, whose limit is still reached.
        assert look.calls == (0 if waits and cause == "limit" else 1)
        left = {k: ended.payload.get(k) for k in ("reason", "interruption_type")}
        return (waits, left), policy.seen

    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, reopen):
            return [await crash(cause, store, reopen) for cause in ("limit", "policy")]

    (limit, _), (policy, seen) = asyncio.run(scenario())
    assert policy == limit
    # An open round waits for a person, and no call runs on its own.
    assert policy[0] is (point == "open")
    # A closed round shows that a policy ended the turn, although the ending was lost.
    assert seen[0] == (0 if point == "closed" else 3, ["c20-0"])
