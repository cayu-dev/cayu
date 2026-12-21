"""A recoverable continuation failure must not strand an adopted approval."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_model_completion_recovery import _FailApprovalCloseBeforeCommitStore
from tests.core.test_require_final_tool import _ApprovalPolicy
from tests.core.test_tool_approval_profile_adoption import (
    _app,
    _approve,
    _collect,
    _FileBug,
    _pause,
    _StopBeforeDispatch,
    _use_cayu,
)
from tests.core.test_tool_completion import FinalTool, _TwoCallProvider, app_for, call, request

from cayu import Message, ResumeRequest
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.sqlite import SQLiteSessionStore


class _StopOnceBeforeDispatch:
    """Lose one event append before it commits, so no tool was dispatched."""

    invocation_lifecycle_command_version = 1
    stop_before_dispatch = False
    injected = False

    async def append_events(self, session_id, events):
        if self.stop_before_dispatch and any(
            event.type is EventType.TOOL_CALL_STARTED for event in events
        ):
            self.stop_before_dispatch = False
            self.injected = True
            raise ConnectionError("temporary event append failure before dispatch")
        return await super().append_events(session_id, events)


class _MemoryStore(_StopOnceBeforeDispatch, InMemorySessionStore):
    invocation_lifecycle_command_version = 1


class _SQLiteStore(_StopOnceBeforeDispatch, SQLiteSessionStore):
    invocation_lifecycle_command_version = 1


@pytest.mark.parametrize("upgrade", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_interrupted_approval_remains_retryable_after_runtime_adoption(
    upgrade, backend, tmp_path, monkeypatch
):
    async def scenario():
        store = _MemoryStore() if backend == "memory" else _SQLiteStore(tmp_path / "s.db")
        _use_cayu(monkeypatch, "0.15.0")
        original = _app(store)
        resumed = None
        try:
            requested = await _pause(original)
            await original.aclose()
            if upgrade:
                _use_cayu(monkeypatch, "0.16.0")
            tool = _FileBug()
            resumed = _app(store, tool=tool)
            resolution = _approve(requested)
            store.stop_before_dispatch = True
            first = await _collect(resumed.resolve_tool_approval(resolution))
            assert store.injected
            assert first[-1].type is EventType.SESSION_INTERRUPTED
            assert tool.calls == []
            if upgrade:
                assert any(
                    event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    and event.payload["decision"] == "adopted"
                    for event in first
                )
            # The one-shot storage error is gone. The same accepted approval
            # should now run exactly once under the already-adopted runtime.
            retried = await _collect(resumed.resolve_tool_approval(resolution))
            assert retried[-1].type is EventType.SESSION_COMPLETED
            assert tool.calls == [{"title": "Crash on save"}]
        finally:
            if resumed is not None:
                await resumed.aclose()
            await original.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("store_type", "calls_before_retry"),
    [
        (InMemorySessionStore, None),
        (_StopBeforeDispatch, 0),
        (_FailApprovalCloseBeforeCommitStore, 1),
    ],
)
async def test_adopted_final_tool_settings_survive_retry_and_resume(
    monkeypatch, store_type, calls_before_retry
):
    store = store_type()
    _use_cayu(monkeypatch, "0.15.0")
    invocation = request(
        session_id="bug-report", max_steps=8, tool_completion={"tool_names": ["ask_customer"]}
    )
    original = app_for(
        store, _TwoCallProvider([call()]), FinalTool(), tool_policy=_ApprovalPolicy()
    )
    try:
        events = await _collect(original.run(invocation))
        gate = next(e.payload for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)
        resolution = _approve(gate)
    finally:
        await original.aclose()

    _use_cayu(monkeypatch, "0.16.0")
    tool = FinalTool()
    provider = _TwoCallProvider([[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]])
    upgraded = app_for(store, provider, tool, tool_policy=_ApprovalPolicy())
    try:
        resolved = await _collect(upgraded.resolve_tool_approval(resolution))
        assert any(
            e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
            and e.payload["decision"] == "adopted"
            for e in resolved
        )
    finally:
        await upgraded.aclose()

    restarted = app_for(store, provider, tool, tool_policy=_ApprovalPolicy())
    try:
        if calls_before_retry is not None:
            assert resolved[-1].type is EventType.SESSION_INTERRUPTED
            assert tool.calls == calls_before_retry
            resolved = await _collect(restarted.resolve_tool_approval(resolution))
            assert not any(e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED for e in resolved)
        assert resolved[-1].type is EventType.SESSION_COMPLETED
        assert resolved[-1].payload["reason"] == "host_rendered_tool"
        assert tool.calls == 1
        assert provider.requests == []

        # A new turn supplies its own final-tool policy but inherits the adopted step limit.
        resumed = await _collect(
            restarted.resume(
                ResumeRequest(
                    session_id=resolution.session_id,
                    messages=[Message.text("user", "Another question")],
                    tool_completion=invocation.tool_completion,
                )
            )
        )
        assert resumed[-1].type is EventType.SESSION_COMPLETED
        assert len(provider.requests) == 1
    finally:
        await restarted.aclose()
