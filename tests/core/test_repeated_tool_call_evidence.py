"""What ``RepeatedToolCallPolicy`` may conclude from a transcript: a count is never too high."""

from __future__ import annotations

import asyncio
import json

import pytest
from tests.core.test_before_tool_round import _collect, _request
from tests.core.test_repeated_tool_call_policy import _became, _continue, _Deny, _step
from tests.core.test_require_final_tool import _app, _ApprovalPolicy, _Tool
from tests.core.test_targeted_tool_grants import _codec

from cayu import AgentSpec, CayuApp, ToolContext, ToolResult, ToolSpec
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.context import (
    CheckpointCompactionContextPolicy,
    CompactionResult,
    ContextCompactor,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.observability.hooks import BeforeToolCallDecision, RuntimeHook
from cayu.providers import ModelProviderError, ModelStreamEvent, RetryPolicy
from cayu.runtime import RepeatedToolCallPolicy, RequireFinalTool
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, ModelFailoverPolicy, ModelTarget
from cayu.storage import SQLiteSessionStore
from cayu.tools import StaticToolExposurePolicy, TargetedToolGrant, Tool, ToolEffect
from cayu.vaults import SecretRef, StaticVault

EMPTY = [ModelStreamEvent.completed({"finish_reason": "stop"})]
FOLLOW_UP = [ModelStreamEvent.completed({"finish_reason": "stop", "end_turn": False})]


def _policy():
    return RepeatedToolCallPolicy(warn_at=3, stop_at=5)


def _identity(name):
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:{name}", behavior_version="1", implementation_version="1"
    )


def _asks(values, name="look"):
    return [_step((name, {"q": value}, f"c{n}")) for n, value in enumerate(values)]


class _Resolves(Tool):
    """Resolves both secrets, so a transcript shows either of them as the same marker."""

    spec = ToolSpec(
        name="look",
        description="Look.",
        input_schema={"type": "object"},
        effect=ToolEffect.NONE,
        execution_profile_identity=_identity("resolves"),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        for name in ("one", "two"):
            await ctx.vault.resolve(SecretRef(name=name))
        return ToolResult(content="done")


class _Private(_Tool):
    _publish_arguments = False


class _Compactor(ContextCompactor):
    def provider_budget_identity(self, session):
        return None

    async def compact(self, request):
        return CompactionResult(
            summary="Looked before.", covered_message_count=len(request.messages)
        )


class _Targeted(Tool):
    def __init__(self, name):
        super().__init__(
            ToolSpec(
                name=name,
                description=f"Tool {name}.",
                input_schema={"type": "object", "additionalProperties": False},
                effect=ToolEffect.NONE,
                execution_profile_identity=_identity(name),
            )
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="done")


class _Gateway(ScriptedModelProvider):
    """Asks for tools behind the gateway by the references of its request."""

    def __init__(self, names):
        super().__init__([])
        self.names = list(names)

    async def stream(self, request):
        prefix = "Cayu runtime targeted-tool context"
        context = next(
            m.content[0].text
            for m in reversed(request.messages)
            if m.role == "user" and m.content[0].text.startswith(prefix)
        )
        tools = json.loads(context.rsplit("\n", 1)[1])["tools"]
        references = {tool["name"]: tool["tool_ref"] for tool in tools}
        if not self.names:
            step = EMPTY
        else:
            arguments = {"tool_ref": references[self.names.pop(0)], "arguments": {}}
            step = _step(("call_tool", arguments, f"c{len(self.names)}"))
        for event in step:
            yield event


GRANTS = tuple(
    TargetedToolGrant(request_id=name, tool_id=f"cayu:{name}", max_calls=9, lifetime_seconds=600)
    for name in ("one", "two", "three")
)


def _changed_app(store, how, same):
    """An app whose transcript doesn't show the calls' arguments as the model wrote them."""

    app = CayuApp(session_store=store, enable_logging=False)
    calls = ["alpha-secret"] * 6 if same else ["alpha-secret", "beta-secret"] * 3
    agent, tool = {}, _Tool("look")
    if how == "gateway":
        names = ["one"] * 6 if same else ["one", "two", "three"] * 2
        app.register_provider(_Gateway(names), default=True)
        app.register_agent(
            AgentSpec(name="support", model="scripted-model"),
            targeted_tool_mode="call_tool",
            tools=[_Targeted(name) for name in ("one", "two", "three")],
            tool_exposure_policy=StaticToolExposurePolicy(profile_id="none", tools=()),
        )
        return app, {"tool_grants": GRANTS}
    if how in {"secret", "cut"}:
        secrets = {"one": "alpha-secret", "two": "beta-secret"}
        if how == "cut":
            # Every "ab" becomes a longer marker, past what one event may hold.
            secrets["one"] = "ab"
            large = "x" * 1_800_000 + "ab" * 20_000
            calls = [large + ("" if same else str(n % 2)) for n in range(6)]
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), vault=StaticVault(secrets)), default=True
        )
        tool = _Resolves()
    if how == "unpublished":
        tool = _Private("look")
    if how == "denied":
        agent["tool_policy"] = _Deny()
    app.register_provider(ScriptedModelProvider([*_asks(calls), EMPTY]), default=True)
    app.register_agent(AgentSpec(name="support", model="scripted-model"), tools=[tool], **agent)
    return app, {}


async def _run_to_the_end(app, store, max_steps, policies=None, calls=99, **more):
    policies = policies or (_policy(),)
    events = await _collect(app.run(_request(*policies, max_steps=max_steps, **more)))
    while events[-1].payload.get("interruption_type") == "limit_reached":
        if len(_became(await store.load_transcript("s"))) >= calls:
            break
        again = _continue(policies[0], "s", max_steps)
        again = again.model_copy(update={"loop_policies": policies, **more})
        events = await _collect(app.resume(again))
    return events[-1], await store.load_transcript("s")


@pytest.mark.parametrize("how", ["gateway", "secret", "cut", "unpublished", "denied"])
@pytest.mark.parametrize("max_steps", [9, 2], ids=["one run", "over resumes"])
def test_changed_arguments_never_make_different_calls_the_same(how, max_steps):
    async def scenario(same):
        store = InMemorySessionStore(public_authority_alias_codec=_codec())
        app, more = _changed_app(store, how, same)
        return await _run_to_the_end(app, store, max_steps, **more)

    last, transcript = asyncio.run(scenario(same=False))
    assert last.type == "session.completed", last.payload
    became = _became(transcript)
    assert len(became) == 6
    assert "answered" not in became and "stopped" not in became
    calls = [p for m in transcript if m.role == "assistant" for p in m.content]
    shown = {(call.tool_name, json.dumps(call.arguments)) for call in calls}
    assert len(shown) == 1, "The transcript alone can't tell these calls apart."

    last, transcript = asyncio.run(scenario(same=True))
    became = _became(transcript)
    if max_steps == 9:
        # The run itself saw what the model wrote.
        assert last.payload["reason"] == "repeated_tool_call"
        assert became[2] == "answered" and became[4:] == ["stopped"]
    else:
        assert last.type == "session.completed" and "answered" not in became


@pytest.mark.parametrize("who", ["person", "hook"])
def test_a_call_is_what_the_model_asked_for_and_not_what_ran(who):
    """The first call runs with the arguments that the later ones ask for."""

    class Edits(RuntimeHook):
        execution_profile_identity = _identity("edits")

        async def before_tool_call(self, context):
            return BeforeToolCallDecision(
                action="proceed_modified", modified_arguments={"q": "changed"}
            )

    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(
            session_store=store,
            enable_logging=False,
            runtime_hooks=[Edits()] if who == "hook" else None,
        )
        steps = _asks(["first", "changed", "changed", "changed"])
        app.register_provider(ScriptedModelProvider([*steps, EMPTY]), default=True)
        app.register_agent(
            AgentSpec(name="support", model="scripted-model"),
            tools=[_Tool("look")],
            tool_policy=_ApprovalPolicy() if who == "person" else None,
        )
        events = await _collect(app.run(_request(_policy())))
        while events[-1].type == "session.interrupted":
            asked = next(e for e in events if e.type == "tool.call.approval_requested").payload
            request = ToolApprovalRequest(
                session_id="s",
                approval_id=asked["approval"]["approval_id"],
                tool_round_id=asked["tool_round_id"],
                tool_call_id=asked["tool_call_id"],
                decision=ToolApprovalDecision.APPROVE,
                arguments={"q": "changed"},
                loop_policies=(_policy(),),
            )
            events = await _collect(app.resolve_tool_approval(request))
        return _became(await store.load_transcript("s"))

    # The last three are the same call; with the first one it would be four.
    assert asyncio.run(scenario()) == ["ran", "ran", "ran", "answered"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("max_steps", [9, 3, 2], ids=["one run", "after it", "right at it"])
@pytest.mark.parametrize("between", ["reminder", "follow-up"])
def test_a_response_that_left_no_message_ends_the_row(between, max_steps, backend, tmp_path):
    look = _Tool("look")
    nothing = EMPTY if between == "reminder" else FOLLOW_UP
    first, second, third, fourth = _asks(["same"] * 4)
    steps = [first, second, nothing, third, fourth, _step(("done", {}, "end")), EMPTY]

    async def scenario():
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "s.sqlite")
        )
        app = _app(store, ScriptedModelProvider(steps), look, _Tool("done"))
        policies = (_policy(), RequireFinalTool(["done"], max_reminders=3))
        _, transcript = await _run_to_the_end(app, store, max_steps, policies, calls=4)
        return _became(transcript)

    became = asyncio.run(scenario())
    assert became[:4] == ["ran"] * 4 and look.calls == 4


@pytest.mark.parametrize("max_steps", [9, 2], ids=["one run", "over resumes"])
@pytest.mark.parametrize("between", ["failover", "compaction"])
def test_a_row_goes_on_over_a_failover_and_a_compaction(between, max_steps):
    async def scenario():
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        steps, agent, more = _asks(["same" * 1_000] * 5), {}, {}
        if between == "failover":

            def primary(request):
                if any(message.role == "tool" for message in request.messages):
                    raise ModelProviderError(
                        "unavailable", provider="primary", status_code=503, retryable=True
                    )
                return steps[0]

            first = ScriptedModelProvider(response_factory=primary, name="primary")
            app.register_provider(first, default=True)
            app.register_provider(ScriptedModelProvider(steps[1:], name="backup"))
            more["retry_policy"] = RetryPolicy(max_attempts=1)
            more["failover"] = ModelFailoverPolicy(
                fallbacks=(ModelTarget(provider_name="backup", model="scripted-model"),)
            )
        else:
            app.register_provider(ScriptedModelProvider(steps), default=True)
            agent["context_policy"] = CheckpointCompactionContextPolicy(
                compactor=_Compactor(),
                max_user_turns=1,
                compact_after_messages=2,
                max_recent_context_tokens=1_200,
                compact_after_estimated_context_tokens=2_400,
                enforce_recent_context_target=False,
            )
        app.register_agent(
            AgentSpec(name="support", model="scripted-model"), tools=[_Tool("look")], **agent
        )
        last, transcript = await _run_to_the_end(app, store, max_steps, **more)
        events = [event.type for event in await store.load_events("s")]
        return last, _became(transcript), events

    last, became, events = asyncio.run(scenario())
    assert became == ["ran", "ran", "answered", "ran", "stopped"], last.payload
    happened = (
        "model.failover.selected" if between == "failover" else "context.compaction.completed"
    )
    assert happened in events
