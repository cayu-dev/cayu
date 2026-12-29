from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from tests.core.test_tool_policies import _request
from tests.core.test_user_input import _ScriptedProvider

from cayu import AgentSpec, CayuApp, Message, RunRequest, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.events import EventType
from cayu.runtime import check_manifest
from cayu.tools import (
    AllowAllToolPolicy,
    AlwaysRequireApprovalToolPolicy,
    DenyPatternRule,
    EveryCallRule,
    ParameterConstrainedToolPolicy,
    PlannedToolRun,
    RequiredAllowlistRule,
    RequiredFieldRule,
    SettingToolPolicy,
    TaintAwareToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRouter,
    UserInputTool,
)
from cayu.tools.gateway import tool_argument_validation_error, tool_input_schema_supported


@pytest.mark.parametrize("arguments", [{}, {"question": ""}, {"question": "  "}])
def test_validity_precedes_earlier_approval_rule(arguments):
    policy = ParameterConstrainedToolPolicy(
        {"ask_user": [DenyPatternRule("action", patterns=[".*"]), RequiredFieldRule("question")]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )
    result = asyncio.run(
        policy.authorize(
            _request(
                tool_name="ask_user",
                arguments={
                    "action": "send",
                    **arguments,
                },
            )
        )
    )
    assert result.decision == ToolPolicyDecision.DENY
    assert "question" in result.reason
    assert "Correct the call" in result.reason


@pytest.mark.parametrize("value", [None, [], {}, 42, "  ", "outside"])
def test_required_allowlist_distinguishes_authority_from_validity(value):
    policy = ParameterConstrainedToolPolicy(
        {"send_email": [RequiredAllowlistRule("to", values=["allowed"])]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )
    result = asyncio.run(policy.authorize(_request(arguments={"to": value})))
    assert result.decision == (
        ToolPolicyDecision.REQUIRE_APPROVAL if value == "outside" else ToolPolicyDecision.DENY
    )


@pytest.mark.parametrize(
    "arguments,field",
    [
        ({}, "question"),
        ({"question": 42}, "question"),
        ({"question": "   "}, "question"),
        ({"question": "private-value", "unexpected": "private-value"}, "unexpected"),
    ],
)
def test_schema_invalid_call_never_reaches_policy_or_approval(arguments, field):
    class Policy(AlwaysRequireApprovalToolPolicy):
        async def authorize(self, request):
            raise AssertionError("Malformed arguments reached application policy")

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(_ScriptedProvider([("invalid", "ask_user", arguments)]), default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[UserInputTool()],
            tool_policy=Policy(),
        )
        events = [
            e
            async for e in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="invalid",
                    messages=[Message.text("user", "go")],
                )
            )
        ]
        assert events[-1].type == EventType.SESSION_COMPLETED
        assert not {
            EventType.TOOL_CALL_STARTED,
            EventType.TOOL_CALL_APPROVAL_REQUESTED,
            EventType.SESSION_AWAITING_USER_INPUT,
        } & {e.type for e in events}
        blocked = next(e for e in events if e.type == EventType.TOOL_CALL_BLOCKED)
        assert field in json.dumps(blocked.payload)
        diagnostic = blocked.payload["argument_presence"]
        assert diagnostic["keys"] == sorted(set(arguments) & {"question", "options"})
        assert diagnostic["key_count"] == len(arguments)
        assert "private-value" not in json.dumps(diagnostic)

    asyncio.run(scenario())


def test_schema_diagnostic_never_contains_argument_or_schema_values():
    error = tool_argument_validation_error(
        {"question": "private-argument"},
        {"properties": {"question": {"enum": ["private-schema"]}}},
    )
    assert "question" in error
    assert "private-" not in error


def test_schema_denial_never_names_model_authored_keys():
    from cayu import Tool, ToolSpec

    secret = "sk-live-SECRETVALUE"
    schema = {
        "type": "object",
        "properties": {
            "headers": {"type": "object", "additionalProperties": {"type": "string"}},
            "items": {"type": "array", "items": {"type": "string"}},
        },
    }
    arguments = {"headers": {f"Authorization: Bearer {secret}": 5}}
    error = tool_argument_validation_error(arguments, schema)
    assert error.startswith("Invalid arguments: headers.<key> fails type.")
    assert tool_argument_validation_error({"items": ["ok", 5]}, schema).startswith(
        "Invalid arguments: items.1 fails type."
    )

    class HeadersTool(Tool):
        spec = ToolSpec(name="send_headers", description="Send headers", input_schema=schema)

        @property
        def _publish_arguments(self) -> bool:
            return False

        async def run(self, ctx, arguments):
            raise AssertionError("Schema-invalid arguments reached the tool")

    async def scenario():
        app = CayuApp(enable_logging=False)
        provider = _ScriptedProvider([("invalid", "send_headers", arguments)])
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[HeadersTool()])
        events = [
            event
            async for event in app.run(
                RunRequest(agent_name="assistant", messages=[Message.text("user", "go")])
            )
        ]
        blocked = next(e for e in events if e.type == EventType.TOOL_CALL_BLOCKED)
        assert "headers.<key>" in blocked.payload["reason"]
        assert secret not in json.dumps([event.model_dump(mode="json") for event in events])

    asyncio.run(scenario())


def test_checker_describes_validity_rule_under_approval():
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[UserInputTool()],
        tool_policy=ParameterConstrainedToolPolicy(
            {"ask_user": [RequiredFieldRule("context")]},
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
        ),
    )
    diagnostic = next(
        d
        for d in check_manifest(app.describe()).diagnostics
        if d.code == "TOOL_APPROVAL_VALIDITY_RULE"
    )
    assert "ask_user" in diagnostic.message
    assert "RequiredFieldRule(context)" in diagnostic.message
    assert diagnostic.documentation_anchor.endswith("#tool-approval-validity-rule")


class _Changes(Tool):
    spec = ToolSpec(name="change", input_schema={"type": "object"}, max_terminal_payload_bytes=64)

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _ChangesAnywhere(_Changes):
    runs_in_any_session = True


@pytest.mark.parametrize("hold", (True, False))
@pytest.mark.parametrize("taint", (True, False))
def test_checker_names_a_tool_whose_calls_the_policy_cannot_hold(hold, taint):
    decision = ToolPolicyDecision.HOLD if hold else ToolPolicyDecision.REQUIRE_APPROVAL
    policy = (
        TaintAwareToolPolicy(
            taint_sources={"read": ["web"]}, protected_tools={"change": ["*"]}, decision=decision
        )
        if taint
        else ParameterConstrainedToolPolicy(
            {"change": [RequiredFieldRule("to"), EveryCallRule()]}, decision=decision
        )
    )

    def findings(tool: Tool) -> dict[str, str]:
        app = CayuApp(enable_logging=False)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"), tools=[tool], tool_policy=policy
        )
        return {d.code: d.message for d in check_manifest(app.describe()).diagnostics}

    found = findings(_Changes())
    assert ("TOOL_HOLD_ASKS_IN_CONVERSATION" in found) is hold
    if hold:
        assert "runs_in_any_session" in found["TOOL_HOLD_ASKS_IN_CONVERSATION"]
    if not taint:
        # An invalid call is denied under either decision.
        assert "RequiredFieldRule(to)" in found["TOOL_APPROVAL_VALIDITY_RULE"]
    assert "TOOL_HOLD_ASKS_IN_CONVERSATION" not in findings(_ChangesAnywhere())


class _Plans(_Changes):
    spec = _Changes.spec.model_copy(update={"name": "change_all"})

    def __init__(self, anywhere: bool) -> None:
        inner = _Changes()
        inner.runs_in_place = True
        self.runs_tools = (inner,)
        self.runs_in_any_session = anywhere

    async def planned_runs(self, args):
        return [PlannedToolRun("change", {}, "home")]


class _RunsUnplanned(_Plans):
    planned_runs = Tool.planned_runs


@pytest.mark.parametrize(
    ("tool", "outer", "named"),
    (
        (_Plans(False), None, True),
        (_Plans(True), None, False),
        # The run is refused, not asked about.
        (_RunsUnplanned(False), None, False),
        # It never plans, or it waits for a person whatever it plans.
        (_Plans(False), ToolPolicyDecision.DENY, False),
        (_Plans(False), ToolPolicyDecision.REQUIRE_APPROVAL, False),
    ),
    ids=("asks", "held", "unplanned", "denied", "asks_anyway"),
)
def test_checker_names_a_tool_whose_planned_run_the_policy_holds(tool, outer, named):
    def rules(name: str, decision: ToolPolicyDecision) -> ParameterConstrainedToolPolicy:
        return ParameterConstrainedToolPolicy({name: [EveryCallRule()]}, decision=decision)

    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool],
        tool_policy=ToolPolicyRouter(
            {
                "change": rules("change", ToolPolicyDecision.HOLD),
                **({} if outer is None else {"change_all": rules("change_all", outer)}),
            },
            default=AllowAllToolPolicy(),
        ),
    )
    found = {d.code: d.message for d in check_manifest(app.describe()).diagnostics}
    assert ("TOOL_HOLD_ASKS_IN_CONVERSATION" in found) is named
    if named:
        message = found["TOOL_HOLD_ASKS_IN_CONVERSATION"]
        assert "holds runs of 'change' that 'change_all' plans" in message
        assert "runs_in_any_session" in message


def test_checker_names_a_tool_that_a_setting_would_hold():
    reader = SimpleNamespace(managed_settings=dict, read_managed_setting=lambda key: None)
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[_Changes()],
        tool_policy=SettingToolPolicy(
            reader, "app.mode", {"allow": ToolPolicyDecision.ALLOW, "hold": ToolPolicyDecision.HOLD}
        ),
    )
    codes = {d.code for d in check_manifest(app.describe()).diagnostics}
    assert "TOOL_HOLD_ASKS_IN_CONVERSATION" in codes


def test_checker_finds_nothing_held_by_a_policy_that_only_denies():
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[_Changes()],
        tool_policy=ParameterConstrainedToolPolicy(
            {"change": [RequiredFieldRule("to")]}, decision=ToolPolicyDecision.HOLD
        ),
    )
    codes = {d.code for d in check_manifest(app.describe()).diagnostics}
    assert "TOOL_HOLD_ASKS_IN_CONVERSATION" not in codes


def test_profile_changes_only_for_approval_configurations():
    deny = ParameterConstrainedToolPolicy({"ask_user": [RequiredFieldRule("question")]})
    approve = ParameterConstrainedToolPolicy(
        {"ask_user": [RequiredFieldRule("question")]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )
    assert "validity_denials_version" not in deny._execution_profile_material()
    assert approve._execution_profile_material()["validity_denials_version"] == 1


def test_hook_rewrite_cannot_dispatch_schema_invalid_arguments():
    from tests.runtime.runtime_tool_hook_support import _RewriteTextHook, _run_reauth_case

    tool, events, _transcript = _run_reauth_case(
        "invalid_hook_rewrite", AllowAllToolPolicy(), [_RewriteTextHook(42)]
    )
    assert tool.calls == []
    blocked = next(event for event in events if event.type == EventType.TOOL_CALL_BLOCKED)
    assert blocked.payload["blocked_by"] == "tool_policy_reauthorization"
    assert blocked.payload["decision"] == "deny"
    assert blocked.payload["metadata"]["reason"] == "invalid_arguments"
    assert "text" in blocked.payload["reason"]
    assert EventType.TOOL_CALL_APPROVAL_REQUESTED not in {event.type for event in events}


def test_direct_user_input_fallback_identifies_missing_question():
    result = asyncio.run(UserInputTool().run(None, {}))
    assert result.is_error
    assert "question" in result.content
    assert "approval first" not in result.content


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"n": {"type": "number", "minimum": 0, "exclusiveMinimum": True}}},
        {"properties": {"n": {"type": "array", "items": [{"type": "string"}]}}},
        {"$ref": "https://invalid.example/schema.json"},
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "properties": {"n": {"type": "number"}},
        },
    ],
)
def test_unsupported_schema_warns_but_preserves_tool_owned_validation(schema):
    from cayu import Tool, ToolResult, ToolSpec

    class LegacyTool(Tool):
        spec = ToolSpec(name="legacy", description="Legacy schema", input_schema=schema)

        async def run(self, ctx, arguments):
            return ToolResult(content="legacy ran")

    async def scenario():
        app = CayuApp(enable_logging=False)
        provider = _ScriptedProvider([("legacy-call", "legacy", {"n": "5"})])
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[LegacyTool()])
        assert "TOOL_INPUT_SCHEMA_RUNTIME_UNSUPPORTED" in {
            d.code for d in check_manifest(app.describe()).diagnostics
        }
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    messages=[Message.text("user", "go")],
                )
            )
        ]
        assert any(event.type == EventType.TOOL_CALL_COMPLETED for event in events)

    asyncio.run(scenario())


def test_declared_draft_2020_12_schema_keeps_runtime_validation():
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "properties": {"n": {"type": "number"}},
    }
    assert tool_input_schema_supported(schema)
    assert not tool_input_schema_supported(
        {**schema, "$schema": "http://json-schema.org/draft-07/schema#"}
    )
    assert "n fails type" in tool_argument_validation_error({"n": "5"}, schema)


def test_blocked_static_arguments_remain_in_model_history():
    async def scenario():
        app = CayuApp(enable_logging=False)
        provider = _ScriptedProvider([("invalid", "ask_user", {"question": 42})])
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[UserInputTool()])
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    messages=[Message.text("user", "go")],
                )
            )
        ]
        blocked = next(e for e in events if e.type == EventType.TOOL_CALL_BLOCKED)
        assert blocked.payload["arguments_state"] == "finalized"
        assert blocked.payload["arguments"] == {"question": 42}
        call = next(
            part
            for message in provider.requests[-1].messages
            for part in message.content
            if part.type == "tool_call"
        )
        assert call.arguments == {"question": 42}

    asyncio.run(scenario())


def test_argument_presence_is_captured_before_policy_and_bounded():
    from cayu.runtime._runtime_records import ToolCallRequest

    arguments = {"k" * 1000 + str(index): "private-value" for index in range(100)}
    call = ToolCallRequest(id="call", name="tool", arguments=arguments)
    arguments.clear()
    assert call.argument_presence["argument_presence"]["key_count"] == 100
    keys = call.argument_presence["argument_presence"]["keys"]
    assert len(keys) == 64 and all(len(key) == 64 for key in keys)
    assert "private-value" not in json.dumps(call.argument_presence)


def test_required_field_subclass_does_not_inherit_validity_authority():
    class AuthorityRule(RequiredFieldRule):
        def check(self, arguments):
            return "Needs permission"

    policy = ParameterConstrainedToolPolicy(
        {"send_email": [AuthorityRule("to")]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )
    result = asyncio.run(policy.authorize(_request(arguments={"to": "outside"})))
    assert result.decision == ToolPolicyDecision.REQUIRE_APPROVAL


def test_checker_omits_redundant_ask_user_validity_note():
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[UserInputTool()],
        tool_policy=ParameterConstrainedToolPolicy(
            {"ask_user": [RequiredFieldRule("question")]},
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
        ),
    )
    assert "TOOL_APPROVAL_VALIDITY_RULE" not in {
        d.code for d in check_manifest(app.describe()).diagnostics
    }


@pytest.mark.parametrize(
    ("bad_arguments", "max_attempts"),
    [
        ('{"reason": "raw-bad-canary"', 1),
        ('{"reason": "raw-bad-canary"', 3),
        ('["raw-bad-canary"]', 1),
    ],
    ids=["invalid_json_1", "invalid_json_retry_3", "json_array_1"],
)
def test_malformed_tool_arguments_return_blocked_result_and_repair(
    bad_arguments: str,
    max_attempts: int,
) -> None:
    from cayu import Tool, ToolEffect, ToolResult, ToolSpec, run_to_completion
    from cayu.observability.hooks import RuntimeHook
    from cayu.providers import ChatCompletionsProvider, RetryPolicy
    from cayu.sessions import InMemorySessionStore

    class Save(Tool):
        spec = ToolSpec(
            name="save",
            description="save",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={
                "type": "object",
                "required": ["reason"],
                "properties": {"reason": {"type": "string"}},
            },
            max_terminal_payload_bytes=1024,
        )

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def run(self, ctx, args):
            self.calls.append(dict(args))
            return ToolResult(content="Saved.")

    class RecordingPolicy(AlwaysRequireApprovalToolPolicy):
        def __init__(self) -> None:
            self.seen: list[str] = []

        async def authorize(self, request):
            self.seen.append(request.tool_call_id)
            return await AllowAllToolPolicy().authorize(request)

    class RecordingHook(RuntimeHook):
        def __init__(self) -> None:
            self.before: list[str] = []
            self.after: list[str] = []

        async def before_tool_call(self, context):
            self.before.append(context.tool_call_id)
            return None

        async def after_tool_call(self, context):
            self.after.append(context.tool_call_id)
            return None

    class FakeEndpoint:
        def __init__(self, bad: str) -> None:
            self.bad = bad
            self.payloads: list[dict[str, object]] = []

        async def stream_chat_completions(self, *, payload, **_):
            self.payloads.append(payload)
            n = len(self.payloads)
            if n <= 2:
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call_{n}",
                            "type": "function",
                            "function": {
                                "name": "save",
                                "arguments": self.bad if n == 1 else '{"reason": "ok"}',
                            },
                        }
                    ]
                }
                finish = "tool_calls"
            else:
                delta, finish = {"content": "All saved."}, "stop"
            yield {
                "id": f"r{n}",
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            yield {
                "id": f"r{n}",
                "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            }

        async def aclose(self) -> None:
            pass

    async def scenario() -> None:
        endpoint = FakeEndpoint(bad_arguments)
        store = InMemorySessionStore()
        tool = Save()
        policy = RecordingPolicy()
        hook = RecordingHook()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ChatCompletionsProvider(api_key="test", transport=endpoint),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="a", model="m"),
            tools=[tool],
            tool_policy=policy,
            runtime_hooks=[hook],
        )
        try:
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="a",
                    session_id="s",
                    messages=[Message.text("user", "Save it.")],
                    retry_policy=RetryPolicy(max_attempts=max_attempts),
                ),
            )
            assert outcome.status == "completed"
            assert len(endpoint.payloads) == 3
            assert tool.calls == [{"reason": "ok"}]
            assert policy.seen == ["call_2"]
            assert hook.before == ["call_2"]
            assert hook.after == ["call_2"]

            events = await store.load_events("s")
            blocked = [event for event in events if event.type == EventType.TOOL_CALL_BLOCKED]
            assert len(blocked) == 1
            assert blocked[0].payload["tool_call_id"] == "call_1"
            assert blocked[0].payload["metadata"] == {"reason": "invalid_arguments"}
            assert blocked[0].payload["arguments_state"] == "unavailable"
            assert "arguments" not in blocked[0].payload
            assert "not a valid JSON object" in blocked[0].payload["reason"]
            assert not any(
                event.type == EventType.TOOL_CALL_STARTED
                and event.payload.get("tool_call_id") == "call_1"
                for event in events
            )
            assert not any(event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED for event in events)
            assert "raw-bad-canary" not in json.dumps(
                [event.model_dump(mode="json") for event in events]
            )

            second_messages = endpoint.payloads[1]["messages"]
            assert isinstance(second_messages, list)
            assistant_turn = next(msg for msg in second_messages if msg.get("role") == "assistant")
            sent_args = json.loads(assistant_turn["tool_calls"][0]["function"]["arguments"])
            assert "__cayu_arguments_unavailable__" in sent_args
            tool_turn = next(msg for msg in second_messages if msg.get("role") == "tool")
            assert tool_turn["tool_call_id"] == "call_1"
            assert (
                "Invalid arguments: the arguments were not a valid JSON object."
                in tool_turn["content"]
            )
            assert "raw-bad-canary" not in json.dumps(endpoint.payloads[1])
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_malformed_tool_call_does_not_block_sibling_call() -> None:
    from cayu import Tool, ToolEffect, ToolResult, ToolSpec, run_to_completion
    from cayu.providers import ChatCompletionsProvider
    from cayu.sessions import InMemorySessionStore

    class Ping(Tool):
        spec = ToolSpec(
            name="ping",
            description="ping",
            effect=ToolEffect.NONE,
            input_schema={"type": "object", "properties": {}},
            max_terminal_payload_bytes=1024,
        )

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def run(self, ctx, args):
            self.calls.append(dict(args))
            return ToolResult(content="pong")

    class SiblingEndpoint:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        async def stream_chat_completions(self, *, payload, **_):
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "ping", "arguments": '{"broken'},
                        },
                        {
                            "index": 1,
                            "id": "call_good",
                            "type": "function",
                            "function": {"name": "ping", "arguments": "{}"},
                        },
                    ]
                }
                finish = "tool_calls"
            else:
                delta, finish = {"content": "done"}, "stop"
            yield {
                "id": f"r{len(self.payloads)}",
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            yield {
                "id": f"r{len(self.payloads)}",
                "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            }

        async def aclose(self) -> None:
            pass

    async def scenario() -> None:
        store = InMemorySessionStore()
        tool = Ping()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ChatCompletionsProvider(api_key="test", transport=SiblingEndpoint()),
            default=True,
        )
        app.register_agent(AgentSpec(name="a", model="m"), tools=[tool])
        try:
            outcome = await run_to_completion(
                app,
                RunRequest(agent_name="a", session_id="s", messages=[Message.text("user", "go")]),
            )
            assert outcome.status == "completed"
            # Only the valid sibling ran; the malformed call was blocked even though ping has no required args.
            assert tool.calls == [{}]
            events = await store.load_events("s")
            blocked = [event for event in events if event.type == EventType.TOOL_CALL_BLOCKED]
            completed = [event for event in events if event.type == EventType.TOOL_CALL_COMPLETED]
            assert [event.payload["tool_call_id"] for event in blocked] == ["call_bad"]
            assert blocked[0].payload["metadata"] == {"reason": "invalid_arguments"}
            assert [event.payload["tool_call_id"] for event in completed] == ["call_good"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("effect", [ToolEffect.IDEMPOTENT, ToolEffect.EXTERNAL])
@pytest.mark.parametrize("planned_before_crash", [False, True], ids=["unplanned", "planned"])
def test_crash_recovery_after_model_answer_blocks_unavailable_arguments_without_required_fields(
    effect,
    planned_before_crash: bool,
) -> None:
    from tests.runtime.runtime_provider_support import VersionedFakeProvider
    from tests.runtime.runtime_recovery_support import FailingAfterPendingToolRoundCheckpointStore
    from tests.runtime.runtime_session_support import (
        collect_events,
        collect_resume_events,
        transition_runtime_session_to_running,
    )

    from cayu import Tool, ToolResult, ToolSpec
    from cayu.providers.base import ModelStreamEvent
    from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
    from cayu.sessions.recovery import (
        IncompleteSessionRecoveryAction,
        IncompleteSessionRecoveryRequest,
    )
    from cayu.sessions.requests import ResumeRequest

    class NoRequiredArgsTool(Tool):
        spec = ToolSpec(
            name="ping",
            description="ping without required arguments",
            effect=effect,
            input_schema={"type": "object", "properties": {}},
            max_terminal_payload_bytes=1024,
        )
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name=f"test.no_required_args.{effect.value}",
            behavior_version="1",
            implementation_version="1",
        )

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def run(self, ctx, args):
            self.calls.append(dict(args))
            return ToolResult(content="pong")

    async def scenario() -> None:
        session_id = f"sess_crash_unavailable_{effect.value}_{int(planned_before_crash)}"
        store = FailingAfterPendingToolRoundCheckpointStore()
        tool_before = NoRequiredArgsTool()
        provider_before = VersionedFakeProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_bad",
                        name="ping",
                        arguments={},
                        arguments_state="unavailable",
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            ]
        )
        first_app = CayuApp(session_store=store, enable_logging=False)
        first_app.register_provider(provider_before, default=True)
        first_app.register_agent(
            AgentSpec(name="assistant", model="fake-model"), tools=[tool_before]
        )

        await collect_events(
            first_app,
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "ping")],
            ),
        )
        assert tool_before.calls == []
        checkpoint = await store.load_checkpoint(session_id)
        assert checkpoint is not None
        assert "pending_tool_round" in checkpoint
        assert checkpoint["pending_tool_round"]["tool_calls"][0]["arguments_state"] == "unavailable"
        if planned_before_crash:
            updated = dict(checkpoint)
            planned_round = dict(updated["pending_tool_round"])
            planned_round["policy_state"] = "planned"
            planned_round["policy_context_version"] = 1
            planned_round["tool_calls"] = [
                {
                    **planned_round["tool_calls"][0],
                    "policy_evidence": "authoritative",
                    "policy_decision": ToolPolicyDecision.DENY.value,
                    "reason": (
                        "Invalid arguments: the arguments were not a valid JSON object. "
                        "Correct the call; approval cannot repair invalid arguments."
                    ),
                    "metadata": {"reason": "invalid_arguments"},
                }
            ]
            updated["pending_tool_round"] = planned_round
            await store.checkpoint(session_id, updated)

        # Simulate a killed worker: leave the session RUNNING and start a fresh app instance.
        await transition_runtime_session_to_running(store, session_id)
        tool_after = NoRequiredArgsTool()
        provider_after = VersionedFakeProvider(
            [
                [
                    ModelStreamEvent.tool_call(id="call_fixed", name="ping", arguments={}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        recovered_app = CayuApp(session_store=store, enable_logging=False)
        recovered_app.register_provider(provider_after, default=True)
        recovered_app.register_agent(
            AgentSpec(name="assistant", model="fake-model"), tools=[tool_after]
        )

        recovered = await recovered_app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )
        assert recovered.actions == (
            IncompleteSessionRecoveryAction.REPAIRED_TOOL_ROUND,
            IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED,
        )
        assert tool_after.calls == []

        events_after_recovery = await store.load_events(session_id)
        blocked = [
            event for event in events_after_recovery if event.type == EventType.TOOL_CALL_BLOCKED
        ]
        assert len(blocked) == 1
        assert blocked[0].payload["tool_call_id"] == "call_bad"
        assert blocked[0].payload["metadata"] == {"reason": "invalid_arguments"}
        assert blocked[0].payload["arguments_state"] == "unavailable"
        assert "not a valid JSON object" in blocked[0].payload["reason"]
        assert not any(
            event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED for event in events_after_recovery
        )

        resumed_events = await collect_resume_events(
            recovered_app,
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "continue")]),
        )
        assert resumed_events[-1].type == EventType.SESSION_COMPLETED
        assert tool_after.calls == [{}]
        assert any(
            part.type == "tool_result"
            and part.tool_call_id == "call_bad"
            and "not a valid JSON object" in part.content
            for message in provider_after.requests[0].messages
            for part in message.content
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("bad_arguments", ['{"status": "ok"', '["ok"]'])
def test_undecodable_structured_output_submission_repairs_within_max_retries(
    bad_arguments: str,
) -> None:
    from cayu import run_to_completion
    from cayu.context import StructuredOutputSpec, StructuredOutputStrategy
    from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
    from cayu.providers import ChatCompletionsProvider
    from cayu.sessions import InMemorySessionStore

    class FakeStructuredEndpoint:
        def __init__(self, bad: str) -> None:
            self.bad = bad
            self.payloads: list[dict[str, object]] = []

        async def stream_chat_completions(self, *, payload, **_):
            self.payloads.append(payload)
            n = len(self.payloads)
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"call_so_{n}",
                        "type": "function",
                        "function": {
                            "name": STRUCTURED_OUTPUT_TOOL_NAME,
                            "arguments": self.bad if n == 1 else '{"output": {"status": "ok"}}',
                        },
                    }
                ]
            }
            yield {
                "id": f"r{n}",
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            yield {
                "id": f"r{n}",
                "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        async def aclose(self) -> None:
            pass

    async def scenario() -> None:
        # Schema has no required fields: empty {} would wrongly pass if unavailable were ignored.
        spec = StructuredOutputSpec(
            name="status_report",
            json_schema={
                "type": "object",
                "properties": {"status": {"type": "string"}},
                "additionalProperties": False,
            },
            strategy=StructuredOutputStrategy.TOOL,
            max_retries=1,
        )
        endpoint = FakeStructuredEndpoint(bad_arguments)
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ChatCompletionsProvider(api_key="test", transport=endpoint),
            default=True,
        )
        app.register_agent(AgentSpec(name="a", model="m"))
        try:
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="a",
                    session_id="s_so",
                    messages=[Message.text("user", "report")],
                    structured_output=spec,
                ),
            )
            assert outcome.status == "completed"
            assert outcome.structured_output is not None
            assert outcome.structured_output.output == {"status": "ok"}
            assert outcome.structured_output.attempt == 2
            assert len(endpoint.payloads) == 2
            events = await store.load_events("s_so")
            retries = [event for event in events if event.type == EventType.STRUCTURED_OUTPUT_RETRY]
            assert len(retries) == 1
            assert any(
                "not a valid JSON object" in err["message"] for err in retries[0].payload["errors"]
            )
            assert any(event.type == EventType.STRUCTURED_OUTPUT_VALIDATED for event in events)
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_undecodable_structured_output_exhausts_zero_retries() -> None:
    from cayu import run_to_completion
    from cayu.context import StructuredOutputSpec, StructuredOutputStrategy
    from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
    from cayu.providers import ChatCompletionsProvider
    from cayu.sessions import InMemorySessionStore

    class AlwaysBadStructuredEndpoint:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        async def stream_chat_completions(self, *, payload, **_):
            self.payloads.append(payload)
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_so_bad",
                        "type": "function",
                        "function": {
                            "name": STRUCTURED_OUTPUT_TOOL_NAME,
                            "arguments": '{"output": {"status": "ok"',
                        },
                    }
                ]
            }
            yield {
                "id": "r1",
                "model": "m",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            yield {
                "id": "r1",
                "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            }

        async def aclose(self) -> None:
            pass

    async def scenario() -> None:
        spec = StructuredOutputSpec(
            name="status_report",
            json_schema={"type": "object", "properties": {"status": {"type": "string"}}},
            strategy=StructuredOutputStrategy.TOOL,
            max_retries=0,
        )
        endpoint = AlwaysBadStructuredEndpoint()
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ChatCompletionsProvider(api_key="test", transport=endpoint),
            default=True,
        )
        app.register_agent(AgentSpec(name="a", model="m"))
        try:
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="a",
                    session_id="s_so_zero",
                    messages=[Message.text("user", "report")],
                    structured_output=spec,
                ),
            )
            assert outcome.status == "failed"
            assert len(endpoint.payloads) == 1
            events = await store.load_events("s_so_zero")
            assert any(event.type == EventType.STRUCTURED_OUTPUT_FAILED for event in events)
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "pause_kind",
    ["user_input", "approval_approve", "approval_deny"],
)
def test_paused_round_sibling_with_unavailable_arguments_skips_after_tool_hooks(
    pause_kind: str,
) -> None:
    from cayu import Tool, ToolResult, ToolSpec
    from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
    from cayu.approvals.user_input import UserInputResponse
    from cayu.evals import ScriptedModelProvider
    from cayu.observability import RuntimeHook
    from cayu.providers.base import ModelStreamEvent
    from cayu.sessions import InMemorySessionStore
    from cayu.tools import ToolPolicy, ToolPolicyResult

    class PingTool(Tool):
        spec = ToolSpec(
            name="ping",
            description="idempotent ping",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={"type": "object", "properties": {"note": {"type": "string"}}},
        )

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def run(self, ctx, args):
            self.calls.append(dict(args))
            return ToolResult(content="pong")

    class GuardedTool(Tool):
        spec = ToolSpec(
            name="guarded",
            description="idempotent tool requiring approval",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={"type": "object", "properties": {"note": {"type": "string"}}},
        )

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def run(self, ctx, args):
            self.calls.append(dict(args))
            return ToolResult(content="ran")

    class GuardPolicy(ToolPolicy):
        async def authorize(self, request):
            if request.tool_name == "guarded":
                return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    class RecordingHook(RuntimeHook):
        def __init__(self) -> None:
            self.before: list[str] = []
            self.after: list[str] = []

        async def before_tool_call(self, context):
            self.before.append(context.tool_call_id)
            return None

        async def after_tool_call(self, context):
            self.after.append(context.tool_call_id)
            return None

    async def scenario() -> None:
        store = InMemorySessionStore()
        ping = PingTool()
        guarded = GuardedTool()
        hook = RecordingHook()
        pause_call = (
            ModelStreamEvent.tool_call(
                id="call_pause", name="ask_user", arguments={"question": "Proceed?"}
            )
            if pause_kind == "user_input"
            else ModelStreamEvent.tool_call(
                id="call_pause", name="guarded", arguments={"note": "ok"}
            )
        )
        first_turn = [
            pause_call,
            ModelStreamEvent.tool_call(
                id="call_bad_registered",
                name="ping",
                arguments={},
                arguments_state="unavailable",
            ),
            ModelStreamEvent.tool_call(
                id="call_bad_unknown",
                name="missing_tool",
                arguments={},
                arguments_state="unavailable",
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        provider = ScriptedModelProvider(
            [
                first_turn,
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="a", model="scripted"),
            tools=[UserInputTool(), ping, guarded],
            tool_policy=GuardPolicy(),
            runtime_hooks=[hook],
        )
        session_id = f"sess_paused_{pause_kind}"
        try:
            initial_events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="a",
                        session_id=session_id,
                        messages=[Message.text("user", "go")],
                    )
                )
            ]
            if pause_kind == "user_input":
                awaiting = next(
                    event
                    for event in initial_events
                    if event.type is EventType.SESSION_AWAITING_USER_INPUT
                )
                continued = [
                    event
                    async for event in app.resolve_user_input(
                        UserInputResponse(
                            session_id=session_id,
                            input_id=awaiting.payload["input_id"],
                            answer="yes",
                        )
                    )
                ]
            else:
                requested = next(
                    event
                    for event in initial_events
                    if event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
                )
                decision = (
                    ToolApprovalDecision.APPROVE
                    if pause_kind == "approval_approve"
                    else ToolApprovalDecision.DENY
                )
                continued = [
                    event
                    async for event in app.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id=session_id,
                            approval_id=requested.payload["approval_id"],
                            tool_round_id=requested.payload["tool_round_id"],
                            tool_call_id=requested.payload["tool_call_id"],
                            decision=decision,
                        )
                    )
                ]

            assert continued[-1].type is EventType.SESSION_COMPLETED
            assert ping.calls == []
            assert "call_bad_registered" not in hook.before
            assert "call_bad_registered" not in hook.after
            assert "call_bad_unknown" not in hook.before
            assert "call_bad_unknown" not in hook.after
            assert "call_pause" in hook.after

            events = await store.load_events(session_id)
            blocked = [
                event
                for event in events
                if event.type is EventType.TOOL_CALL_BLOCKED
                and event.payload.get("tool_call_id") == "call_bad_registered"
            ]
            assert len(blocked) == 1
            assert blocked[0].payload["metadata"] == {"reason": "invalid_arguments"}
            assert blocked[0].payload["arguments_state"] == "unavailable"
            assert not any(
                event.type is EventType.TOOL_CALL_STARTED
                and event.payload.get("tool_call_id") in {"call_bad_registered", "call_bad_unknown"}
                for event in events
            )
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_unregistered_tool_with_unavailable_arguments_skips_started_and_hooks() -> None:
    from tests.runtime.runtime_provider_support import VersionedFakeProvider
    from tests.runtime.runtime_recovery_support import FailingAfterPendingToolRoundCheckpointStore
    from tests.runtime.runtime_session_support import (
        collect_events,
        collect_resume_events,
        transition_runtime_session_to_running,
    )

    from cayu import run_to_completion
    from cayu.evals import ScriptedModelProvider
    from cayu.observability import RuntimeHook
    from cayu.providers.base import ModelStreamEvent
    from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
    from cayu.sessions import InMemorySessionStore
    from cayu.sessions.recovery import (
        IncompleteSessionRecoveryRequest,
    )
    from cayu.sessions.requests import ResumeRequest

    class RecordingHook(RuntimeHook):
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name="test.unregistered_unavailable_hook",
            behavior_version="1",
            implementation_version="1",
        )

        def __init__(self) -> None:
            self.before: list[str] = []
            self.after: list[str] = []

        async def before_tool_call(self, context):
            self.before.append(context.tool_call_id)
            return None

        async def after_tool_call(self, context):
            self.after.append(context.tool_call_id)
            return None

    async def scenario() -> None:
        # Live execution path
        store = InMemorySessionStore()
        live_hook = RecordingHook()
        live_provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_missing_live",
                        name="missing_tool",
                        arguments={},
                        arguments_state="unavailable",
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        live_app = CayuApp(session_store=store, enable_logging=False)
        live_app.register_provider(live_provider, default=True)
        live_app.register_agent(
            AgentSpec(name="a", model="scripted"),
            runtime_hooks=[live_hook],
        )
        try:
            outcome = await run_to_completion(
                live_app,
                RunRequest(
                    agent_name="a",
                    session_id="sess_missing_live",
                    messages=[Message.text("user", "go")],
                ),
            )
            assert outcome.status == "completed"
            assert live_hook.before == []
            assert live_hook.after == []
            events = await store.load_events("sess_missing_live")
            assert not any(event.type is EventType.TOOL_CALL_STARTED for event in events)
            failed = [event for event in events if event.type is EventType.TOOL_CALL_FAILED]
            assert len(failed) == 1
            assert failed[0].payload["arguments_state"] == "unavailable"
            assert "arguments" not in failed[0].payload
        finally:
            await live_app.aclose()

        # Crash recovery path
        crash_store = FailingAfterPendingToolRoundCheckpointStore()
        crash_provider = VersionedFakeProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_missing_recovered",
                        name="missing_tool",
                        arguments={},
                        arguments_state="unavailable",
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            ]
        )
        first_hook = RecordingHook()
        first_app = CayuApp(session_store=crash_store, enable_logging=False)
        first_app.register_provider(crash_provider, default=True)
        first_app.register_agent(
            AgentSpec(name="a", model="fake-model"),
            runtime_hooks=[first_hook],
        )
        try:
            await collect_events(
                first_app,
                RunRequest(
                    agent_name="a",
                    session_id="sess_missing_crash",
                    messages=[Message.text("user", "go")],
                ),
            )
            checkpoint = await crash_store.load_checkpoint("sess_missing_crash")
            assert checkpoint is not None
            assert "pending_tool_round" in checkpoint
            assert (
                checkpoint["pending_tool_round"]["tool_calls"][0]["arguments_state"]
                == "unavailable"
            )
        finally:
            await first_app.aclose()

        recovery_hook = RecordingHook()
        recovery_provider = VersionedFakeProvider(
            [
                [
                    ModelStreamEvent.text_delta("recovered"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        recovered_app = CayuApp(session_store=crash_store, enable_logging=False)
        recovered_app.register_provider(recovery_provider, default=True)
        recovered_app.register_agent(
            AgentSpec(name="a", model="fake-model"),
            runtime_hooks=[recovery_hook],
        )
        try:
            await transition_runtime_session_to_running(crash_store, "sess_missing_crash")
            await recovered_app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="sess_missing_crash")
            )
            resumed = await collect_resume_events(
                recovered_app,
                ResumeRequest(
                    session_id="sess_missing_crash",
                    messages=[Message.text("user", "continue")],
                ),
            )
            assert resumed[-1].type is EventType.SESSION_COMPLETED
            assert recovery_hook.before == []
            assert recovery_hook.after == []
        finally:
            await recovered_app.aclose()

    asyncio.run(scenario())


def test_multi_call_deferred_failed_terminal_preserves_unavailable_arguments_state() -> None:
    from tests.core.test_mcp import FakeMcpSession, _fake_tool_definitions, _fake_toolset

    from cayu import Tool, ToolResult, ToolSpec
    from cayu.observability import RuntimeHook
    from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
    from cayu.sessions import InMemorySessionStore

    class ExternalPingTool(Tool):
        spec = ToolSpec(
            name="external_ping",
            description="external sibling forcing deferred multi-call publication",
            effect=ToolEffect.EXTERNAL,
            input_schema={"type": "object", "properties": {}},
            max_terminal_payload_bytes=1024,
        )

        async def run(self, ctx, args):
            return ToolResult(content="pong")

    class BlockingMultiCallProvider(ModelProvider):
        name = "blocking-multi-call"

        def __init__(self, mcp_tool_name: str) -> None:
            self.mcp_tool_name = mcp_tool_name
            self.first_request_started = asyncio.Event()
            self.release_first_response = asyncio.Event()
            self.requests: list[ModelRequest] = []

        async def stream(self, request: ModelRequest):
            self.requests.append(request)
            if len(self.requests) == 1:
                self.first_request_started.set()
                await self.release_first_response.wait()
                yield ModelStreamEvent.tool_call(
                    id="call_ext",
                    name="external_ping",
                    arguments={},
                )
                yield ModelStreamEvent.tool_call(
                    id="call_mcp_bad",
                    name=self.mcp_tool_name,
                    arguments={},
                    arguments_state="unavailable",
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
                return
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})

    class RecordingHook(RuntimeHook):
        def __init__(self) -> None:
            self.after: list[str] = []

        async def after_tool_call(self, context):
            self.after.append(context.tool_name)
            return None

    async def scenario() -> None:
        store = InMemorySessionStore()
        toolset = _fake_toolset()
        session = toolset.session
        assert isinstance(session, FakeMcpSession)
        mcp_tool_name = toolset.tools[0].name
        provider = BlockingMultiCallProvider(mcp_tool_name)
        hook = RecordingHook()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[ExternalPingTool()],
            mcp_toolsets=(toolset,),
            tool_policy=AllowAllToolPolicy(),
            runtime_hooks=[hook],
        )

        async def collect():
            return [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="sess_deferred_failed_unavailable",
                        messages=[Message.text("user", "go")],
                    )
                )
            ]

        try:
            task = asyncio.create_task(collect())
            await asyncio.wait_for(provider.first_request_started.wait(), timeout=5.0)
            session.definitions = _fake_tool_definitions(
                "echo",
                description="Changed after provider dispatch.",
            )
            refresh = await app.refresh_mcp_toolset(toolset)
            assert refresh.status == "accepted"
            provider.release_first_response.set()
            events = await task

            assert events[-1].type is EventType.SESSION_COMPLETED
            failed = [
                event
                for event in events
                if event.type is EventType.TOOL_CALL_FAILED and event.tool_name == mcp_tool_name
            ]
            assert len(failed) == 1
            assert failed[0].payload["blocked_by"] == "mcp_catalogue_authority"
            assert failed[0].payload["arguments_state"] == "unavailable"
            assert "arguments" not in failed[0].payload
            assert failed[0].payload["arguments_exact"] is False
            assert mcp_tool_name not in hook.after
            assert "external_ping" in hook.after
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_interrupted_tool_round_with_unavailable_arguments_skips_after_tool_hooks() -> None:
    from cayu import Tool, ToolResult, ToolSpec
    from cayu.configuration import CayuConfig, ToolExecutionConfig
    from cayu.evals import ScriptedModelProvider
    from cayu.observability import RuntimeHook
    from cayu.providers.base import ModelStreamEvent
    from cayu.sessions import InMemorySessionStore

    started = asyncio.Event()

    class SlowTool(Tool):
        spec = ToolSpec(
            name="slow",
            description="waits until cancelled",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={"type": "object", "properties": {}},
        )

        async def run(self, ctx, args):
            started.set()
            await asyncio.Event().wait()
            return ToolResult(content="never")

    class PingTool(Tool):
        spec = ToolSpec(
            name="ping",
            description="ping tool",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={"type": "object", "properties": {}},
        )

        async def run(self, ctx, args):
            return ToolResult(content="pong")

    class RecordingHook(RuntimeHook):
        def __init__(self) -> None:
            self.after: list[str] = []

        async def after_tool_call(self, context):
            self.after.append(context.tool_name)
            return None

    async def scenario() -> None:
        store = InMemorySessionStore()
        hook = RecordingHook()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(id="call_slow", name="slow", arguments={}),
                    ModelStreamEvent.tool_call(
                        id="call_bad_unsettled",
                        name="ping",
                        arguments={},
                        arguments_state="unavailable",
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            ]
        )
        app = CayuApp(
            session_store=store,
            config=CayuConfig(tool_execution=ToolExecutionConfig(max_parallel_tool_calls=1)),
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="a", model="scripted"),
            tools=[SlowTool(), PingTool()],
            runtime_hooks=[hook],
        )

        async def consume() -> None:
            async for _ in app.run(
                RunRequest(
                    agent_name="a",
                    session_id="sess_interrupted_unavailable",
                    messages=[Message.text("user", "go")],
                )
            ):
                pass

        try:
            task = asyncio.create_task(consume())
            await asyncio.wait_for(started.wait(), timeout=5.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert "ping" not in hook.after
            events = await store.load_events("sess_interrupted_unavailable")
            bad_terminals = [
                event
                for event in events
                if event.type in {EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED}
                and event.payload.get("tool_call_id") == "call_bad_unsettled"
            ]
            assert len(bad_terminals) == 1
            assert bad_terminals[0].payload["arguments_state"] == "unavailable"
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_workspace_mutation_without_keyring_blocks_unavailable_arguments_before_keyring_check(
    tmp_path,
) -> None:
    from cayu.environments import Environment, EnvironmentSpec
    from cayu.evals import ScriptedModelProvider
    from cayu.observability import RuntimeHook
    from cayu.providers.base import ModelStreamEvent
    from cayu.runners import LocalRunner
    from cayu.storage import SQLiteSessionStore
    from cayu.tools import WriteFileTool
    from cayu.vaults import StaticVault
    from cayu.workspaces import LocalWorkspace

    class RecordingHook(RuntimeHook):
        def __init__(self) -> None:
            self.before: list[str] = []
            self.after: list[str] = []

        async def before_tool_call(self, context):
            self.before.append(context.tool_call_id)
            return None

        async def after_tool_call(self, context):
            self.after.append(context.tool_call_id)
            return None

    root = tmp_path / "workspace"
    root.mkdir()

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "s.db")
        hook = RecordingHook()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_bad_write",
                        name="write_file",
                        arguments={},
                        arguments_state="unavailable",
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = CayuApp(enable_logging=False, session_store=store)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="writer", model="scripted"),
            tools=[WriteFileTool()],
            tool_policy=AllowAllToolPolicy(),
            runtime_hooks=[hook],
        )
        # Bypass registration pairing check to reach the runtime keyring guard.
        app._environment_registry._agent_registrations = None
        app.register_environment(
            Environment(
                EnvironmentSpec(name="ws"),
                workspace=LocalWorkspace(root, workspace_id="ws"),
                runner=LocalRunner(root),
                vault=StaticVault({"token": "value"}),
            )
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="writer",
                        session_id="sess_keyring_unavailable",
                        environment_name="ws",
                        messages=[Message.text("user", "write a file")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
            assert hook.before == []
            assert hook.after == []
            assert not any(event.type is EventType.TOOL_CALL_STARTED for event in events)
            assert not any(event.type is EventType.TOOL_CALL_FAILED for event in events)
            blocked = [event for event in events if event.type is EventType.TOOL_CALL_BLOCKED]
            assert len(blocked) == 1
            assert blocked[0].payload["metadata"] == {"reason": "invalid_arguments"}
            assert blocked[0].payload["arguments_state"] == "unavailable"
            assert "arguments" not in blocked[0].payload
        finally:
            await store.close()

    asyncio.run(scenario())


def test_private_argument_continuity_never_caches_unavailable_arguments_as_finalized(
    tmp_path,
) -> None:
    from cayu import Tool, ToolResult, ToolSpec
    from cayu.messages import ToolCallPart
    from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
    from cayu.storage import SQLiteSessionStore

    class RetainedPrivateTool(Tool):
        publish_arguments = False
        spec = ToolSpec(
            name="private_cmd",
            description="private tool that retains arguments for the model",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
            max_terminal_payload_bytes=1024,
        )

        @property
        def retain_arguments_for_model(self) -> bool:
            return True

        async def run(self, ctx, args):
            return ToolResult(content=f"ran:{args['cmd']}")

    class RecordingProvider(ModelProvider):
        name = "recording-private-continuity"

        def __init__(self) -> None:
            self.requests: list[ModelRequest] = []

        async def stream(self, request: ModelRequest):
            self.requests.append(request)
            if len(self.requests) == 1:
                yield ModelStreamEvent.tool_call(
                    id="call_bad_private",
                    name="private_cmd",
                    arguments={},
                    arguments_state="unavailable",
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
                return
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "private_continuity.db")
        provider = RecordingProvider()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="a", model="m"),
            tools=[RetainedPrivateTool()],
            tool_policy=AllowAllToolPolicy(),
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="a",
                        session_id="sess_private_continuity_unavailable",
                        messages=[Message.text("user", "go")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert len(provider.requests) == 2
            call_parts = [
                part
                for message in provider.requests[1].messages
                for part in message.content
                if isinstance(part, ToolCallPart) and part.tool_call_id == "call_bad_private"
            ]
            assert len(call_parts) == 1
            assert call_parts[0].arguments_state == "unavailable"
            assert "__cayu_arguments_unavailable__" in call_parts[0].continuation_arguments()
        finally:
            await store.close()

    asyncio.run(scenario())


def test_repeated_tool_call_policy_does_not_count_repaired_empty_object_as_repeat() -> None:
    from cayu import Tool, ToolResult, ToolSpec
    from cayu.evals import ScriptedModelProvider
    from cayu.providers.base import ModelStreamEvent
    from cayu.runtime.loop_policies import RepeatedToolCallPolicy
    from cayu.sessions import InMemorySessionStore

    class PingTool(Tool):
        spec = ToolSpec(
            name="ping",
            description="ping with no required arguments",
            effect=ToolEffect.IDEMPOTENT,
            input_schema={"type": "object", "properties": {}},
        )

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def run(self, ctx, args):
            self.calls.append(dict(args))
            return ToolResult(content="pong")

    async def scenario() -> None:
        store = InMemorySessionStore()
        tool = PingTool()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_bad",
                        name="ping",
                        arguments={},
                        arguments_state="unavailable",
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.tool_call(id="call_fixed", name="ping", arguments={}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="a", model="scripted"),
            tools=[tool],
            tool_policy=AllowAllToolPolicy(),
            loop_policies=[RepeatedToolCallPolicy(warn_at=2, stop_at=3)],
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="a",
                        session_id="sess_repeat_unavailable",
                        messages=[Message.text("user", "ping")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert tool.calls == [{}]
            completed = [event for event in events if event.type is EventType.TOOL_CALL_COMPLETED]
            assert len(completed) == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_before_tool_call_invalidating_arguments_still_runs_after_tool_call_hook() -> None:
    from cayu import Tool, ToolResult, ToolSpec
    from cayu.evals import ScriptedModelProvider
    from cayu.observability import BeforeToolCallDecision, RuntimeHook
    from cayu.providers.base import ModelStreamEvent
    from cayu.sessions import InMemorySessionStore

    class ExternalEchoTool(Tool):
        spec = ToolSpec(
            name="echo",
            description="external echo requiring text",
            effect=ToolEffect.EXTERNAL,
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            max_terminal_payload_bytes=1024,
        )

        async def run(self, ctx, args):
            return ToolResult(content=args["text"])

    class MutatingAndObservingHook(RuntimeHook):
        def __init__(self) -> None:
            self.before: list[str] = []
            self.after: list[str] = []

        async def before_tool_call(self, context):
            self.before.append(context.tool_call_id)
            return BeforeToolCallDecision(action="proceed_modified", modified_arguments={})

        async def after_tool_call(self, context):
            self.after.append(context.tool_call_id)
            return None

    async def scenario() -> None:
        store = InMemorySessionStore()
        hook = MutatingAndObservingHook()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_valid_then_mutated",
                        name="echo",
                        arguments={"text": "hello"},
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="a", model="scripted"),
            tools=[ExternalEchoTool()],
            tool_policy=AllowAllToolPolicy(),
            runtime_hooks=[hook],
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="a",
                        session_id="sess_reauth_after_hook",
                        messages=[Message.text("user", "go")],
                    )
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert hook.before == ["call_valid_then_mutated"]
            assert hook.after == ["call_valid_then_mutated"]
            blocked = [event for event in events if event.type is EventType.TOOL_CALL_BLOCKED]
            assert len(blocked) == 1
            assert blocked[0].payload["metadata"] == {"reason": "invalid_arguments"}
        finally:
            await app.aclose()

    asyncio.run(scenario())
