"""GatewayProvider keeps one execution-profile identity across processes."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import cayu.runtime._session_engine as session_engine_module
import cayu.runtime._session_preparation as session_preparation_module
from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.providers import GatewayProvider, HttpxGatewayTransport
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.runtime import _execution_profile_admission as admission
from cayu.runtime import _execution_profile_continuation as execution_profile_continuation
from cayu.runtime import _session_execution_profile
from cayu.runtime._runtime_records import RegisteredProvider
from cayu.runtime.build_provenance import (
    RuntimeBuildArtifactKind,
    RuntimeBuildProvenance,
    RuntimeBuildProvenanceOrigin,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import (
    EXECUTION_PROFILE_METADATA_KEY,
    ExecutionProfileComponentClass,
    ExecutionProfileDecisionKind,
    ExecutionProfileIdentityStrength,
    ExecutionProfileMismatchError,
    ExecutionProfilePolicy,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyRequest,
    ExecutionProfilePolicyResult,
)
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyRequest, ToolPolicyResult
from cayu.vaults.redaction import SecretRedactor

_BASE_URL = "https://gateway.example/v1"
_PROVIDER_ADAPTER = ExecutionProfileComponentClass.PROVIDER_ADAPTER


_TOOL_CALL = {
    "index": 0,
    "id": "call-1",
    "type": "function",
    "function": {"name": "file_bug", "arguments": json.dumps({"title": "Crash on save"})},
}


def _completion_stream(request: httpx.Request) -> httpx.Response:
    messages = json.loads(request.content)["messages"]
    tools_offered = bool(json.loads(request.content).get("tools"))
    answered = any(message["role"] == "tool" for message in messages)
    steps = (
        (({"tool_calls": [_TOOL_CALL]}, None), ({}, "tool_calls"))
        if tools_offered and not answered
        else (({"content": "done"}, None), ({}, "stop"))
    )
    chunks = [
        {
            "id": "req_example",
            "object": "chat.completion.chunk",
            "model": "example/model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        for delta, finish in steps
    ]
    body = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=httpx.ByteStream(body + b"data: [DONE]\n\n"),
    )


class _Gateway:
    """A GatewayProvider on its default transport type, answered locally."""

    def __init__(self, **kwargs) -> None:
        self.requests: list[httpx.Request] = []
        transport = HttpxGatewayTransport()

        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return _completion_stream(request)

        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        self.provider = GatewayProvider(
            base_url=_BASE_URL, api_key="test-gateway-key", transport=transport, **kwargs
        )


class _OpaqueChatProvider(ChatCompletionsProvider):
    """A provider subclass Cayu has no portable identity for."""


class _EchoTool(Tool):
    spec = ToolSpec(
        name="echo",
        description="Return a fixed answer.",
        effect=ToolEffect.NONE,
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    )

    async def run(self, ctx, args):
        return ToolResult(content="echo")


class _RejectingPolicy(ExecutionProfilePolicy):
    def __init__(self) -> None:
        self.requests: list[ExecutionProfilePolicyRequest] = []

    @property
    def identity(self) -> str:
        return "test:strict-profile-policy:v1"

    async def decide(self, request: ExecutionProfilePolicyRequest) -> ExecutionProfilePolicyResult:
        self.requests.append(request)
        return ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.REJECT, reason="Sessions keep their profile."
        )


def _adapter(provider, process_identity: str):
    return admission.resolve_provider_adapter_component(
        registered_provider=RegisteredProvider("cayu_gateway", provider),
        runtime_version="0.4.0",
        process_identity=process_identity,
        redactor=SecretRedactor(),
    )


def test_gateway_provider_adapter_identity_is_the_same_in_every_process() -> None:
    first = _adapter(GatewayProvider(base_url=_BASE_URL, api_key="key-a"), "process-a")
    second = _adapter(GatewayProvider(base_url=_BASE_URL, api_key="key-b"), "process-b")

    assert first == second
    assert first.strength is ExecutionProfileIdentityStrength.STRUCTURAL

    material = admission._cayu_provider_material(
        GatewayProvider(base_url=_BASE_URL, api_key="key-value-not-in-material")
    )
    assert material is not None
    assert material["adapter"] == "cayu-gateway-chat-completions"
    assert "key-value-not-in-material" not in json.dumps(material)


def test_gateway_provider_identity_follows_its_configuration() -> None:
    base = _adapter(GatewayProvider(base_url=_BASE_URL, api_key="k"), "process-a")
    other_url = _adapter(
        GatewayProvider(base_url="https://other.example/v1", api_key="k"), "process-a"
    )
    other_timeout = _adapter(
        GatewayProvider(base_url=_BASE_URL, api_key="k", timeout_s=5.0), "process-a"
    )
    # Where the Gateway is reached and how long a call may take are operational.
    assert base == other_url and base == other_timeout
    cache_key = _adapter(
        GatewayProvider(base_url=_BASE_URL, api_key="k", prompt_cache_key=True), "process-a"
    )
    # So is whether a prompt cache key is sent.
    assert base == cache_key
    # The Gateway adds behaviour of its own, so it never shares the plain adapter's identity.
    plain = _adapter(
        ChatCompletionsProvider(name="cayu_gateway", base_url=_BASE_URL, api_key="k"), "process-a"
    )
    assert plain.strength is ExecutionProfileIdentityStrength.STRUCTURAL
    assert base != plain


def test_gateway_provider_with_a_custom_transport_stays_process_local() -> None:
    class CustomTransport(HttpxGatewayTransport):
        pass

    provider = GatewayProvider(base_url=_BASE_URL, api_key="k", transport=CustomTransport())
    assert admission._cayu_provider_material(provider) is None
    first = _adapter(provider, "process-a")
    second = _adapter(provider, "process-b")
    assert first.strength is ExecutionProfileIdentityStrength.PROCESS_LOCAL
    assert first != second


def _use_runtime_build(monkeypatch, version: str, marker: str) -> RuntimeBuildProvenance:
    build = RuntimeBuildProvenance.from_artifact_digest(
        origin=RuntimeBuildProvenanceOrigin.EXPLICIT_MANIFEST,
        artifact_kind=RuntimeBuildArtifactKind.OTHER,
        artifact_digest=marker * 64,
        source_revision=f"revision-{marker}",
    )
    monkeypatch.setattr(execution_profile_continuation, "_runtime_version", lambda: version)
    for owner in (session_engine_module, session_preparation_module, _session_execution_profile):
        monkeypatch.setattr(owner, "current_runtime_build_provenance", lambda: build)
    return build


def _use_extractors_without_gateway(monkeypatch) -> None:
    """Reproduce an earlier build, which identified GatewayProvider only per process."""
    current = admission._cayu_provider_material_extractors()
    legacy = {kind: entry for kind, entry in current.items() if kind is not GatewayProvider}
    monkeypatch.setattr(admission, "_cayu_provider_material_extractors", lambda: legacy)


def _app(store, provider, *, policy=None, tools=()) -> CayuApp:
    app = CayuApp(session_store=store, execution_profile_policy=policy, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="example/model"), tools=list(tools))
    return app


async def _collect(stream) -> list:
    return [event async for event in stream]


def _resume(app: CayuApp, session_id: str, text: str):
    return app.resume(ResumeRequest(session_id=session_id, messages=[Message.text("user", text)]))


def _run(app: CayuApp, session_id: str):
    return app.run(
        RunRequest(
            agent_name="assistant",
            session_id=session_id,
            messages=[Message.text("user", "first")],
        )
    )


def test_gateway_session_resumes_in_a_new_process_without_adoption(tmp_path) -> None:
    async def exercise() -> None:
        store = SQLiteSessionStore(tmp_path / "gateway-restart.sqlite")
        first, second = _Gateway(), _Gateway()
        try:
            await _collect(_run(_app(store, first.provider), "gateway-restart"))
            # A new CayuApp is a new process identity, as after a worker restart.
            events = await _collect(
                _resume(_app(store, second.provider), "gateway-restart", "again")
            )
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert all(
                event.payload.get("decision") != ExecutionProfileDecisionKind.ADOPTED
                for event in events
                if event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            )
            assert len(first.requests) == 1 and len(second.requests) == 1
        finally:
            await store.close()
            await first.provider.aclose()
            await second.provider.aclose()

    asyncio.run(exercise())


def test_gateway_session_saved_with_process_local_identity_resumes_after_upgrade(
    monkeypatch, tmp_path
) -> None:
    async def exercise() -> None:
        _use_runtime_build(monkeypatch, "0.4.0", "a")
        _use_extractors_without_gateway(monkeypatch)
        store = SQLiteSessionStore(tmp_path / "gateway-upgrade.sqlite")
        old, restarted, upgraded, later = _Gateway(), _Gateway(), _Gateway(), _Gateway()
        try:
            await _collect(_run(_app(store, old.provider), "gateway-upgrade"))
            # The earlier build's restart failure: a new process cannot match the old identity.
            with pytest.raises(ExecutionProfileMismatchError) as restart:
                await _collect(_resume(_app(store, restarted.provider), "gateway-upgrade", "x"))
            assert restart.value.changed_component_classes == (_PROVIDER_ADAPTER,)
            assert "has no portable identity" in str(restart.value)

            monkeypatch.undo()
            build_b = _use_runtime_build(monkeypatch, "0.4.1", "b")
            events = await _collect(
                _resume(_app(store, upgraded.provider), "gateway-upgrade", "second")
            )
            decision = next(
                event
                for event in events
                if event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            )
            assert decision.payload["decision"] == ExecutionProfileDecisionKind.ADOPTED
            assert sorted(decision.payload["changed_component_classes"]) == [
                "provider_adapter",
                "runtime",
            ]
            assert (
                decision.payload["policy_identity"] == "cayu:provider-identity-upgrade-adoption:v1"
            )
            assert decision.payload["actor"]["subject"] == "cayu:provider-identity-upgrade-adoption"
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert len(upgraded.requests) == 1
            after = await store.load("gateway-upgrade")
            assert after is not None
            assert after.runtime_build_provenance == build_b
            assert (
                after.metadata[EXECUTION_PROFILE_METADATA_KEY]["expected"]
                == decision.payload["candidate_profile"]
            )

            # The adopted identity is portable: the next process resumes by exact reuse.
            events = await _collect(
                _resume(_app(store, later.provider), "gateway-upgrade", "third")
            )
            assert events[-1].type is EventType.SESSION_COMPLETED
            assert len(later.requests) == 1
        finally:
            await store.close()
            for gateway in (old, restarted, upgraded, later):
                await gateway.provider.aclose()

    asyncio.run(exercise())


@pytest.mark.parametrize("change", ["policy", "tools", "opaque_provider", "no_runtime_change"])
def test_provider_identity_upgrade_is_not_adopted_beyond_its_shape(
    monkeypatch, tmp_path, change: str
) -> None:
    async def exercise() -> None:
        _use_runtime_build(monkeypatch, "0.4.0", "a")
        _use_extractors_without_gateway(monkeypatch)
        store = SQLiteSessionStore(tmp_path / f"gateway-{change}.sqlite")
        old, upgraded = _Gateway(), _Gateway()
        opaque = _OpaqueChatProvider(name="cayu_gateway", base_url=_BASE_URL, api_key="k")
        try:
            first = opaque if change == "opaque_provider" else old.provider
            await _collect(_run(_app(store, first), "gateway-change"))

            monkeypatch.undo()
            if change == "no_runtime_change":
                _use_runtime_build(monkeypatch, "0.4.0", "a")
            else:
                _use_runtime_build(monkeypatch, "0.4.1", "b")
            policy = _RejectingPolicy() if change == "policy" else None
            app = _app(
                store,
                opaque if change == "opaque_provider" else upgraded.provider,
                policy=policy,
                tools=[_EchoTool()] if change == "tools" else (),
            )
            with pytest.raises(ExecutionProfileMismatchError):
                await _collect(_resume(app, "gateway-change", "second"))
            assert upgraded.requests == []
            if policy is not None:
                assert len(policy.requests) == 1
        finally:
            await store.close()
            await old.provider.aclose()
            await upgraded.provider.aclose()
            await opaque.aclose()

    asyncio.run(exercise())


class _FileBug(Tool):
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.spec = ToolSpec(
            name="file_bug",
            description="File a bug in the tracker.",
            input_schema={"type": "object", "properties": {"title": {"type": "string"}}},
            effect=ToolEffect.EXTERNAL,
            max_terminal_payload_bytes=1024,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:file-bug", behavior_version="1", implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx, args):
        self.calls.append(args)
        return ToolResult(content="filed")


class _AskFirst(ToolPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:ask-first", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL)


def test_pending_approval_saved_with_process_local_gateway_identity_settles_after_upgrade(
    monkeypatch, tmp_path
) -> None:
    def app(store, gateway: _Gateway, tool: _FileBug) -> CayuApp:
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(gateway.provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="example/model"),
            tools=[tool],
            tool_policy=_AskFirst(),
        )
        return app

    async def exercise() -> None:
        _use_runtime_build(monkeypatch, "0.4.0", "a")
        _use_extractors_without_gateway(monkeypatch)
        store = SQLiteSessionStore(tmp_path / "gateway-approval.sqlite")
        old, upgraded = _Gateway(), _Gateway()
        tool = _FileBug()
        try:
            events = await _collect(_run(app(store, old, _FileBug()), "gateway-approval"))
            requested = next(
                e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
            ).payload

            monkeypatch.undo()
            _use_runtime_build(monkeypatch, "0.4.1", "b")
            events = await _collect(
                app(store, upgraded, tool).resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id="gateway-approval",
                        approval_id=requested["approval_id"],
                        tool_round_id=requested["tool_round_id"],
                        tool_call_id=requested["tool_call_id"],
                        decision=ToolApprovalDecision.APPROVE,
                    )
                )
            )
            [decided] = [e for e in events if e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED]
            assert decided.payload["decision"] == ExecutionProfileDecisionKind.ADOPTED
            assert (
                decided.payload["policy_identity"] == "cayu:provider-identity-upgrade-adoption:v1"
            )
            assert tool.calls == [{"title": "Crash on save"}]
            assert events[-1].type is EventType.SESSION_COMPLETED
        finally:
            await store.close()
            await old.provider.aclose()
            await upgraded.provider.aclose()

    asyncio.run(exercise())
