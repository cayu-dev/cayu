"""Function tools use native admission, execution and result publication."""

import asyncio
import json
import threading
from contextvars import ContextVar

import pytest
from pydantic import BaseModel, field_serializer
from tests.core.test_host_owned_tool_execution import _Deny, _drain, _Provider

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals import ToolApprovalRequest
from cayu.tools import AlwaysRequireApprovalToolPolicy, ToolContext, tool


class Count(BaseModel):
    total: int

    @field_serializer("total")
    def render(self, value):
        if value == -1:
            raise RuntimeError("private renderer details")
        return value


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case", ["success", "denied", "malformed", "invalid", "renderer", "approval"]
)
async def test_function_in_round(case):
    calls = []

    @tool(effect="none")
    async def host_action(ctx: ToolContext, value: int, *, extra: int = 2) -> Count:
        """Add to the supplied value."""
        calls.append((ctx.session_id, value, extra))
        if case == "invalid":
            return "private failure"
        if case == "renderer":
            return Count(total=-1)
        return Count(total=value + extra)

    assert host_action.schema["required"] == ["value"]
    assert set(host_action.schema["properties"]) == {"value", "extra"}
    app = CayuApp(enable_logging=False)
    provider = _Provider({"value": "7"} if case == "malformed" else None)
    app.register_provider(provider, default=True)
    policy = None
    if case == "denied":
        policy = _Deny()
    if case == "approval":
        policy = AlwaysRequireApprovalToolPolicy(tools=["host_action"])
    app.register_agent(
        AgentSpec(name="assistant", model="scripted"), tools=[host_action], tool_policy=policy
    )
    try:
        events = await _drain(app)
        if case == "approval":
            assert not calls
            gate = next(
                e.payload for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
            )
            request = ToolApprovalRequest(
                session_id="host-session",
                approval_id=gate["approval_id"],
                tool_call_id=gate["tool_call_id"],
                tool_round_id=gate["tool_round_id"],
                decision="approve",
            )
            events = [e async for e in app.resolve_tool_approval(request)]
        assert calls == ([] if case in {"denied", "malformed"} else [("host-session", 7, 2)])
        if case in {"success", "approval"}:
            terminal = next(e for e in events if e.type is EventType.TOOL_CALL_COMPLETED)
            result = terminal.payload["result"]
            assert json.loads(result["content"]) == result["structured"] == {"total": 9}
        else:
            assert not any(e.type is EventType.TOOL_CALL_COMPLETED for e in events)
            assert any(
                e.type in {EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED} for e in events
            )
            assert "private" not in str(
                [e.payload for e in events if e.type is EventType.TOOL_CALL_FAILED]
            )
    finally:
        await app.aclose()


@pytest.mark.anyio
async def test_sync_context_and_cancel():
    tag = ContextVar("tag")
    tag.set("worker")
    running = asyncio.Event()
    loop = asyncio.get_running_loop()
    release = threading.Event()
    done = asyncio.Event()
    calls = []

    @tool(effect="external")
    def slow(count: Count) -> int:
        calls.append((tag.get(), threading.get_ident(), count.total))
        loop.call_soon_threadsafe(running.set)
        release.wait(10)
        loop.call_soon_threadsafe(done.set)
        return count.total

    worker = asyncio.create_task(slow.run(None, {"count": {"total": 2}}))
    try:
        await asyncio.wait_for(running.wait(), 5)
        worker.cancel()
        await asyncio.sleep(0)
        assert not worker.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await worker
    finally:
        release.set()
    await asyncio.wait_for(done.wait(), 5)
    [(seen, thread, total)] = calls
    assert (seen, total) == ("worker", 2)
    assert thread != threading.get_ident()


@pytest.mark.anyio
async def test_typed_value_in_a_thread():
    @tool(effect="none")
    def check(count: Count) -> int:
        return count.total

    result = await check.run(None, {"count": {"total": 5}})
    assert result.content == "5" and result.structured == {"value": 5}


@pytest.mark.parametrize("fn", [lambda unknown: unknown, lambda *args: 1])
def test_ambiguous_signatures_rejected(fn):
    with pytest.raises(TypeError):
        tool(effect="none")(fn)


@pytest.mark.anyio
async def test_async_cancellation_does_not_restart_the_call():
    started = asyncio.Event()
    calls = []

    @tool(effect="external")
    async def wait_for_reply() -> str:
        calls.append(1)
        started.set()
        await asyncio.Event().wait()
        return "unexpected"

    task = asyncio.create_task(wait_for_reply.run(None, {}))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == [1]


def test_nested_lazy_validation_refused_before_registration():
    from collections.abc import Iterable
    from uuid import UUID

    class Rows(BaseModel):
        ids: Iterable[UUID]

    with pytest.raises(TypeError, match="eagerly"):

        @tool(effect="external")
        def send(rows: Rows) -> int:
            raise AssertionError("Never entered")


@pytest.mark.anyio
async def test_invalid_model_instance_cannot_escape_in_a_collection():
    from pydantic import Field

    class Total(BaseModel):
        total: int = Field(ge=0)

    @tool(effect="none")
    async def totals() -> list[Total]:
        return [Total(total=1).model_copy(update={"total": -1})]

    with pytest.raises(ValueError, match="validate or render"):
        await totals.run(None, {})


@pytest.mark.anyio
async def test_sync_lookup_terminates_on_missing_value():
    @tool(effect="none")
    def lookup() -> int:
        return next(iter([]))

    with pytest.raises(RuntimeError):
        await asyncio.wait_for(lookup.run(None, {}), 5)


@pytest.mark.parametrize("field_name", ["metadata", "default", "serialization"])
def test_lazy_field_named_like_a_schema_property(field_name):
    from collections.abc import Iterable
    from uuid import UUID

    from pydantic import create_model

    rows_type = create_model("Rows", **{field_name: (Iterable[UUID], ...)})
    with pytest.raises(TypeError, match="eagerly"):

        @tool(effect="external")
        def send(rows: rows_type) -> int:
            raise AssertionError("Never entered")
