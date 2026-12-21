"""A runtime-only upgrade must not add a model turn after a final tool."""

import pytest
from tests.core.test_require_final_tool import _ApprovalPolicy
from tests.core.test_tool_approval_profile_adoption import _collect, _use_cayu
from tests.core.test_tool_completion import FinalTool, _TwoCallProvider, app_for, call

from cayu import EventType, Message, RunRequest
from cayu.approvals import ToolApprovalRequest
from cayu.providers import ModelStreamEvent
from cayu.storage import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("upgrade", [False, True])
async def test_approval_preserves_final_tool_after_runtime_upgrade(tmp_path, monkeypatch, upgrade):
    path = tmp_path / "sessions.sqlite"
    _use_cayu(monkeypatch, "0.15.0")
    store = SQLiteSessionStore(path)
    app = app_for(store, _TwoCallProvider([call()]), FinalTool(), tool_policy=_ApprovalPolicy())
    try:
        events = await _collect(
            app.run(
                RunRequest(
                    agent_name="support",
                    session_id="question",
                    messages=[Message.text("user", "Help")],
                    tool_completion={"tool_names": ["ask_customer"]},
                )
            )
        )
        gate = next(e.payload for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
    finally:
        await app.aclose()
        await store.close()

    if upgrade:
        _use_cayu(monkeypatch, "0.16.0")
    store = SQLiteSessionStore(path)
    provider = _TwoCallProvider(
        [[ModelStreamEvent.text_delta("extra"), ModelStreamEvent.completed()]]
    )
    tool = FinalTool()
    fresh = app_for(store, provider, tool, tool_policy=_ApprovalPolicy())
    try:
        resolved = await _collect(
            fresh.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="question",
                    approval_id=gate["approval_id"],
                    tool_round_id=gate["tool_round_id"],
                    tool_call_id=gate["tool_call_id"],
                    decision="approve",
                )
            )
        )
        if upgrade:
            [decision] = [
                e for e in resolved if e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            ]
            assert decision.payload["decision"] == "adopted"
            assert decision.payload["changed_component_classes"] == ["runtime"]
        assert tool.calls == 1
        assert any(e.type is EventType.TOOL_CALL_COMPLETED for e in resolved)
        assert len(provider.requests) == 0, [e.type for e in resolved]
        assert resolved[-1].type is EventType.SESSION_COMPLETED
        assert resolved[-1].payload["reason"] == "host_rendered_tool"
    finally:
        await fresh.aclose()
        await store.close()
