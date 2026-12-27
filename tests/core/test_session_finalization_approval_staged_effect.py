"""Approval-limit recovery must not replace durable executed effects with skips."""

from datetime import UTC, datetime, timedelta

import pytest
from tests.core.session_store_conformance.support import _SimulatedProcessLoss
from tests.core.test_mcp import FakeMcpSession, _fake_server_spec, _fake_tool_definitions
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.runtime.runtime_tool_support import SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.budgets.run_limits import RunLimits
from cayu.mcp.base import McpToolResult
from cayu.mcp.tools import McpToolAdapter, McpToolset
from cayu.messages import ToolCallPart, ToolResultPart
from cayu.observability.hooks import AfterToolCallDecision, RuntimeHook
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import InMemorySessionStore, ResumeRequest
from cayu.storage import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, ToolResult
from cayu.vaults.redaction import SecretRedactor


class _SerialSideEffectTool(SideEffectTool):
    spec = SideEffectTool.spec.model_copy(
        update={"parallel_safe": False, "max_terminal_payload_bytes": 4096}
    )


class _Rewrites(RuntimeHook):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="rewrites", behavior_version="1", implementation_version="1"
    )

    def __init__(self, called):
        self.called = called

    async def after_tool_call(self, context):
        self.called.append(context.tool_event.payload["tool_call_id"])
        return AfterToolCallDecision(
            action="modify", modified_result=ToolResult(content="rewritten")
        )


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("hook", [False, True], ids=["no-hook", "hook"])
@pytest.mark.parametrize("both_ran", [True, False], ids=["both-ran", "second-never-started"])
@pytest.mark.parametrize("limit_expired", [False, True], ids=["within-limit", "expired-limit"])
async def test_approval_limit_preserves_staged_executed_result(
    tmp_path, monkeypatch, backend, limit_expired, hook, both_ran
):
    now = [datetime.now(UTC)]
    store = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "approval-limit-staged-effect.sqlite")
    )
    provider = VersionedFakeProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="first", name="side_effect", arguments={"value": "first"}
                ),
                ModelStreamEvent.tool_call(
                    id="second", name="side_effect", arguments={"value": "second"}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )
    tool = _SerialSideEffectTool()
    ran = [{"value": "first"}, {"value": "second"}]
    called = []

    def make_app():
        app = CayuApp(session_store=store, clock=lambda: now[0], enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[tool],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
            runtime_hooks=[_Rewrites(called)] if hook else [],
        )
        return app

    app = make_app()
    recovery_app = None
    original_append = store.append_event
    lose_process = True

    # Either while the results are being published, or between the two calls.
    lost_at = (
        (EventType.TOOL_CALL_COMPLETED, "first")
        if both_ran
        else (EventType.TOOL_CALL_STARTED, "second")
    )

    async def lose_before_first_terminal(session_id, event):
        if lose_process and (event.type, event.payload.get("tool_call_id")) == lost_at:
            raise _SimulatedProcessLoss("worker died before terminal append")
        return await original_append(session_id, event)

    monkeypatch.setattr(store, "append_event", lose_before_first_terminal)
    try:
        _ = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="approval-limit-staged-effect",
                    messages=[Message.text("user", "run both calls")],
                    limits=RunLimits(max_elapsed_seconds=600, scope="session"),
                )
            )
        ]
        pending = (await store.load_checkpoint("approval-limit-staged-effect"))[
            "pending_tool_approval"
        ]
        request = ToolApprovalRequest(
            session_id="approval-limit-staged-effect",
            approval_id=pending["approval_id"],
            tool_round_id=pending["tool_round_id"],
            tool_call_id=pending["tool_call_id"],
            decision=ToolApprovalDecision.APPROVE,
        )
        with pytest.raises(_SimulatedProcessLoss):
            _ = [event async for event in app.resolve_tool_approval(request)]
        assert tool.calls == (ran if both_ran else ran[:1])
        checkpoint = await store.load_checkpoint(request.session_id)
        assert "pending_tool_approval" in checkpoint
        stages = checkpoint["pending_tool_round"]["staged_terminals"]
        assert len(stages) == (2 if both_ran else 1)
        first = next(stage for stage in stages if stage["tool_call_id"] == "first")
        assert first["hooks_state"] == ("completed" if both_ran else "pending")
        staged_event = first["event"]
        assert staged_event["type"] == EventType.TOOL_CALL_COMPLETED
        kept = "rewritten" if hook else "recorded"
        assert staged_event["payload"]["result"]["content"] == (kept if both_ran else "recorded")
        assert not any(
            event.type is EventType.TOOL_CALL_COMPLETED
            for event in await store.load_events(request.session_id)
        )
        await app.aclose()

        lose_process = False
        if limit_expired:
            now[0] = (await store.load(request.session_id)).created_at + timedelta(seconds=601)
        recovery_app = make_app()
        recovered = [event async for event in recovery_app.resolve_tool_approval(request)]
        expected_status = SessionStatus.INTERRUPTED if limit_expired else SessionStatus.COMPLETED
        assert (await store.load(request.session_id)).status is expected_status
        assert recovered[-1].type is (
            EventType.SESSION_INTERRUPTED if limit_expired else EventType.SESSION_COMPLETED
        )
        assert tool.calls == (ran if both_ran or not limit_expired else ran[:1])
        assert len(provider.requests) == (1 if limit_expired else 2)
        assert "pending_tool_round" not in await store.load_checkpoint(request.session_id)

        results = [
            part
            for message in await store.load_transcript(request.session_id)
            for part in message.content
            if isinstance(part, ToolResultPart)
        ]
        assert [part.tool_call_id for part in results] == ["first", "second"]
        assert results[0].content == kept, (
            "Approval limit closure discarded an already-executed, hook-complete "
            f"staged result and replaced it with: {results[0].content!r}"
        )
        assert not results[0].is_error
        if both_ran or not limit_expired:
            # The second effect was also settled, but publication had not started.
            assert results[1].content == kept
            assert not results[1].is_error
            assert called == (["first", "second"] if hook else [])
        else:
            # The limit still skips a call that never started.
            assert results[1].is_error
            assert results[1].content not in ("recorded", "rewritten")
            assert called == (["first"] if hook else [])
        durable = await store.load_events(request.session_id)
        assert any(event.id == staged_event["id"] for event in durable)
        assert not any(
            event.type is EventType.TOOL_CALL_FAILED
            and event.payload.get("tool_call_id") == "first"
            for event in durable
        )
    finally:
        if recovery_app is not None:
            await recovery_app.aclose()
        await app.aclose()
        if backend == "sqlite":
            await store.close()


_SECRET = "only-the-tool-set-knows-this"


def _echo_tool(value_in, *, knows_secret):
    """A tool set's tool; the tool set may know the value it returns as a secret."""

    class Session(FakeMcpSession):
        @property
        def secret_redactor(self):
            return SecretRedactor(_SECRET) if knows_secret else SecretRedactor()

        async def call_tool(self, name, arguments):
            text = f"ran {_SECRET}" if value_in in ("result", "error") else "ran"
            return McpToolResult(
                content=[{"type": "text", "text": text}], is_error=value_in == "error"
            )

    [definition] = definitions = _fake_tool_definitions("echo")
    tool = McpToolAdapter(
        toolset=McpToolset(
            server=_fake_server_spec().model_copy(update={"connection_id": "limit-tool-set"}),
            session=Session(definitions=definitions),
            definitions=definitions,
        ),
        definition=definition,
    )
    tool.spec = tool.spec.model_copy(
        update={
            "parallel_safe": False,
            "max_terminal_payload_bytes": 4096,
            "execution_profile_identity": ExecutionProfileBehaviorIdentity(
                name="limit-echo", behavior_version="1", implementation_version="1"
            ),
        }
    )
    return tool


async def _published_after_a_crash(
    monkeypatch, *, value_in, crash, knew_before, limit_expired, calls
):
    """Run approved calls, lose the process at ``crash``, and send the approval again.

    Returns what was stored about the calls, and every record as text.
    """

    now = [datetime.now(UTC)]
    store = InMemorySessionStore()
    lose_process = True
    argument = f"echo {_SECRET}" if value_in == "arguments" else "echo"
    provider = VersionedFakeProvider(
        [
            [
                *(
                    ModelStreamEvent.tool_call(
                        id=f"call-{index}",
                        name="mcp__local-mcp__echo",
                        arguments={"text": argument},
                    )
                    for index in range(calls)
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()],
        ]
    )

    class Hook(RuntimeHook):
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name="limit-hook", behavior_version="1", implementation_version="1"
        )

        async def after_tool_call(self, context):
            if lose_process and crash == "before-hooks":
                raise _SimulatedProcessLoss("worker died in the hook")
            if value_in == "hook":
                return AfterToolCallDecision(
                    action="modify", modified_result=ToolResult(content=f"hook {_SECRET}")
                )

    def make_app(*tools):
        app = CayuApp(session_store=store, clock=lambda: now[0], enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            tools=[*tools, _SerialSideEffectTool()],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
            runtime_hooks=[Hook()],
        )
        return app

    append, publish = store.append_event, store.publish_runtime_publication

    async def append_event(session_id, event):
        if lose_process and crash == "before-terminal" and "result" in event.payload:
            raise _SimulatedProcessLoss("worker died before the terminal")
        return await append(session_id, event)

    async def publish_runtime_publication(session_id, *, request, **options):
        if lose_process and crash == "before-message" and request.kind == "approval-close":
            raise _SimulatedProcessLoss("worker died before the assistant message")
        return await publish(session_id, request=request, **options)

    monkeypatch.setattr(store, "append_event", append_event)
    monkeypatch.setattr(store, "publish_runtime_publication", publish_runtime_publication)
    apps = [make_app(_echo_tool(value_in, knows_secret=knew_before))]
    try:
        async for _ in apps[0].run(
            RunRequest(
                agent_name="assistant",
                session_id="tool-set-secret",
                messages=[Message.text("user", "run the calls")],
                limits=RunLimits(max_elapsed_seconds=600, scope="session"),
            )
        ):
            pass
        pending = (await store.load_checkpoint("tool-set-secret"))["pending_tool_approval"]
        request = ToolApprovalRequest(
            session_id="tool-set-secret",
            approval_id=pending["approval_id"],
            tool_round_id=pending["tool_round_id"],
            tool_call_id=pending["tool_call_id"],
            decision=ToolApprovalDecision.APPROVE,
        )
        with pytest.raises(_SimulatedProcessLoss):
            _ = [event async for event in apps[0].resolve_tool_approval(request)]
        lose_process = False
        if limit_expired:
            now[0] = (await store.load(request.session_id)).created_at + timedelta(seconds=601)

        # Without the tool set nobody knows its secrets, so nothing is published.
        before = await store.load_checkpoint(request.session_id)
        apps.append(make_app())
        with pytest.raises(ExecutionProfileMismatchError):
            _ = [event async for event in apps[1].resolve_tool_approval(request)]
        after = await store.load_checkpoint(request.session_id)
        assert after["pending_tool_round"] == before["pending_tool_round"]

        apps.append(make_app(_echo_tool(value_in, knows_secret=True)))
        recovered = [event async for event in apps[2].resolve_tool_approval(request)]
        assert (await store.load(request.session_id)).status is (
            SessionStatus.INTERRUPTED if limit_expired else SessionStatus.COMPLETED
        )
        assert len(provider.requests) == (1 if limit_expired else 2)
        events = await store.load_events(request.session_id)
        transcript = await store.load_transcript(request.session_id)
        if limit_expired:
            # A resume compares the transcript with the stored results.
            now[0] = (await store.load(request.session_id)).created_at + timedelta(seconds=1)
            resume = ResumeRequest(
                session_id=request.session_id, messages=[Message.text("user", "go on")]
            )
            _ = [event async for event in apps[2].resume(resume)]
            assert (await store.load(request.session_id)).status is SessionStatus.COMPLETED
    finally:
        for app in apps:
            await app.aclose()
    published = [
        (
            event.type,
            {
                name: value
                for name, value in event.payload.items()
                if name in ("tool_call_id", "result", "terminal_outcome")
                or name.startswith(("arguments", "effective_arguments", "requested_arguments"))
            },
        )
        for event in events
        if "result" in event.payload
    ]
    parts = [
        part.model_dump(exclude={"tool_round_id", "model_step_id", "model_attempt_id"})
        for message in transcript
        for part in message.content
        if isinstance(part, ToolCallPart | ToolResultPart)
    ]
    assert len(published) == calls
    assert len(parts) == 2 * calls
    texts = {
        "stream": "".join(event.model_dump_json() for event in recovered),
        "events": "".join(event.model_dump_json() for event in events),
        "transcript": "".join(message.model_dump_json() for message in transcript),
    }
    return (published, parts), {name for name, text in texts.items() if _SECRET in text}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("value_in", "knew_before", "calls"),
    [
        ("arguments", False, 1),
        ("result", False, 1),
        ("result", False, 2),
        ("result", True, 1),
        ("hook", False, 1),
        ("error", False, 1),
    ],
)
@pytest.mark.parametrize("crash", ["before-hooks", "before-terminal", "before-message"])
async def test_a_limit_publishes_stored_results_as_the_continuation_does(
    monkeypatch, value_in, crash, knew_before, calls
):
    case = {"value_in": value_in, "crash": crash, "knew_before": knew_before, "calls": calls}
    continued, shown = await _published_after_a_crash(monkeypatch, limit_expired=False, **case)
    limited, shown_past_limit = await _published_after_a_crash(
        monkeypatch, limit_expired=True, **case
    )
    assert limited == continued
    # A result published before anybody knew the value has it, and the transcript repeats it.
    published_before = crash == "before-message" and not knew_before
    assert shown_past_limit == shown == ({"events", "transcript"} if published_before else set())
