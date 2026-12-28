"""What becomes of a native tool call when the CLI that made it over MCP stops waiting."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from tests.core.test_external_agents import ScriptedAdapter, request

from cayu import CayuApp
from cayu.approvals import PendingToolApprovalEventView
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.deadlines import ExecutionDeadline
from cayu.events import Event, EventType
from cayu.external_agents.base import ExternalAgentContext, ExternalAgentEvent
from cayu.external_agents.recording import run_external_agent
from cayu.external_agents.server import ExternalAgentGateway, ExternalModelRoute
from cayu.external_agents.tools import CayuToolBridge, ToolCaller, external_tool_scope
from cayu.server import OpenAccess, ServerConfig, create_server
from cayu.sessions import SessionClosedConflict, SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.tasks import InMemoryTaskStore
from cayu.tools import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AllowAllToolPolicy, AlwaysRequireApprovalToolPolicy

_CANCELLED = "The external agent stopped waiting for this call."
_CLOSED = "The connection over which the external agent waited for this call was closed."


class _Request:
    """One HTTP request to the gateway, whose client can close the connection."""

    def __init__(self, surface: FastAPI, url: str, token: str, body: Any, session: str) -> None:
        self.status, self.headers, self.content = 0, {}, b""
        self._arrives: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._arrives.put_nowait({"type": "http.request", "body": json.dumps(body).encode()})
        headers = [(b"authorization", f"Bearer {token}".encode())]
        if session:
            headers.append((b"mcp-session-id", session.encode()))
        path = httpx.URL(url).path
        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
        }
        self.task = asyncio.create_task(surface(scope, self._arrives.get, self._send))

    async def _send(self, message: Any) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.headers = {name.decode(): value.decode() for name, value in message["headers"]}
        else:
            self.content += message.get("body", b"")

    def close(self) -> None:
        self._arrives.put_nowait({"type": "http.disconnect"})

    async def answered(self) -> Any:
        await asyncio.wait_for(self.task, 10)
        return json.loads(self.content) if self.content else None


class _Act(Tool):
    """Ends when the test lets it, with its own number as its result."""

    def __init__(self, effect: ToolEffect) -> None:
        super().__init__(
            ToolSpec(name="act", description="Act.", input_schema={"type": "object"}, effect=effect)
        )
        self.entered: list[asyncio.Event] = []
        self.stopped = 0

    async def run(self, ctx: Any, args: dict[str, Any]) -> ToolResult:
        number, may_end = len(self.entered) + 1, asyncio.Event()
        self.entered.append(may_end)
        try:
            await may_end.wait()
        except asyncio.CancelledError:
            self.stopped += 1
            raise
        return ToolResult(content=f"result {number}")


class _Run:
    """The CLI's side of one external run."""

    def __init__(self, app, bridge, tool, surface, context, grant) -> None:
        self.app, self.bridge, self.tool = app, bridge, tool
        self.surface, self.context, self.grant = surface, context, grant

    def post(self, method: str, params: Any = None, *, id: Any = None, session: str = ""):
        body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if id is not None:
            body["id"] = id
        return _Request(self.surface, self.grant.mcp_url, self.grant.token, body, session)

    def call(self, id: Any = 1, session: str = "") -> _Request:
        return self.post("tools/call", {"name": "act", "arguments": {}}, id=id, session=session)

    async def leave(self, call: _Request, way: str, id: Any = 1, session: str = "") -> None:
        if way == "closed":
            call.close()
        else:
            told = self.post("notifications/cancelled", {"requestId": id}, session=session)
            assert await told.answered() is None and told.status == 202
        assert await call.answered() is None
        assert call.status == 202

    async def model_answers(self) -> None:
        """A model call goes through, so nothing holds the run's lock."""

        url = self.grant.model_base_url + "/responses"
        answer = _Request(self.surface, url, self.grant.token, {"model": "test"}, "")
        await answer.answered()
        assert answer.status == 200

    async def sessions(self) -> list[Any]:
        listed = await self.app.session_store.list_sessions(
            SessionQuery(parent_session_id=self.context.session_id)
        )
        return sorted(listed.sessions, key=lambda session: session.created_at)

    async def events(self, session_id: str, *kinds: EventType) -> list[Event]:
        events = await self.app.session_store.load_events(session_id)
        return [event for event in events if event.type in kinds]

    async def asked(self, count: int = 1) -> list[ToolApprovalRequest]:
        """A yes for each approval that is open, once there are ``count``."""

        while True:
            pending = [
                (session.id, PendingToolApprovalEventView.from_event(event))
                for session in await self.sessions()
                for event in await self.events(session.id, EventType.TOOL_CALL_APPROVAL_REQUESTED)
                if session.status is SessionStatus.INTERRUPTED
            ]
            if len(pending) >= count:
                return [
                    ToolApprovalRequest(
                        session_id=session_id,
                        approval_id=approval.approval_id,
                        tool_round_id=approval.tool_round_id,
                        tool_call_id=approval.tool_call_id,
                        decision=ToolApprovalDecision.APPROVE,
                    )
                    for session_id, approval in pending
                ]
            await asyncio.sleep(0.01)

    async def decide(self, approval: ToolApprovalRequest) -> None:
        async for _ in self.app.resolve_tool_approval(approval):
            pass

    async def ended(self, session_id: str, status: SessionStatus) -> None:
        while (await self.app.session_store.load(session_id)).status is not status:
            await asyncio.sleep(0.01)

    async def reason(self, session_id: str) -> str:
        failed = await self.recorded(session_id, EventType.SESSION_FAILED)
        return failed.payload["metadata"]["reason"]

    async def recorded(self, session_id: str, kind: EventType) -> Event:
        """The one event of its kind, which may come just after the session's status."""

        while not (found := await self.events(session_id, kind)):
            await asyncio.sleep(0.01)
        [event] = found
        return event


async def _until(true: Callable[[], bool]) -> None:
    while not true():
        await asyncio.sleep(0.01)


def _play(
    script: Callable[[_Run], Awaitable[None]],
    *,
    effect: ToolEffect = ToolEffect.EXTERNAL,
    approval: bool = False,
    seconds: float = 20,
    after: Callable[[_Run], Awaitable[None]] | None = None,
    own_reason: str | None = None,
) -> None:
    async def scenario() -> None:
        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        tool, played = _Act(effect), []
        tool.approval_reason = own_reason
        policy = AlwaysRequireApprovalToolPolicy() if approval else AllowAllToolPolicy()
        bridge = CayuToolBridge(app, name="native", tools=[tool], policy=policy)
        usage = {"usage": {"input_tokens": 1, "output_tokens": 1}}
        upstream = httpx.MockTransport(lambda _request: httpx.Response(200, json=usage))
        async with httpx.AsyncClient(transport=upstream) as client:
            gateway = ExternalAgentGateway(
                client=client,
                public_base_url="http://gateway",
                routes={"model": ExternalModelRoute("https://model.test", {}, ("/responses",))},
            )
            surface = FastAPI()
            surface.include_router(gateway.router)

            class Adapter(ScriptedAdapter):
                async def stream(self, context: ExternalAgentContext):
                    async with (
                        external_tool_scope(
                            bridge,
                            session_id=context.session_id,
                            execution_deadline=context.execution_deadline,
                        ) as endpoint,
                        gateway.grant(
                            context, route="model", models=frozenset({"test"}), tools=endpoint
                        ) as grant,
                    ):
                        run = _Run(app, bridge, tool, surface, context, grant)
                        played.append(run)
                        await script(run)
                    assert not gateway.grants and not endpoint.tasks
                    yield ExternalAgentEvent("result", {"output": "done"}, "final")

            result = await run_external_agent(
                app,
                request().model_copy(
                    update={"execution_deadline": ExecutionDeadline.after(seconds)}
                ),
                Adapter([]),
                prompt="go",
            )
            assert result.output == "done"
            assert not bridge.active and not bridge.started and not bridge.invocations
            assert not bridge.unwaited
            if after is not None:
                await after(played[0])
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 3 * seconds))


@pytest.mark.parametrize(("way", "reason"), [("cancelled", _CANCELLED), ("closed", _CLOSED)])
def test_an_approval_that_nobody_waits_for_is_closed(way: str, reason: str) -> None:
    async def script(run: _Run) -> None:
        call = run.call()
        [approval] = await run.asked()
        await run.leave(call, way)
        await run.model_answers()
        await run.ended(approval.session_id, SessionStatus.FAILED)
        assert await run.reason(approval.session_id) == reason
        with pytest.raises(SessionClosedConflict):
            await run.decide(approval)
        assert not run.tool.entered
        # The run goes on, and its next call is a call like any other.
        again = run.call(2)
        [approval] = await run.asked()
        deciding = asyncio.create_task(run.decide(approval))
        await _until(lambda: bool(run.tool.entered))
        run.tool.entered[0].set()
        await deciding
        assert (await again.answered())["result"]["content"][0]["text"] == "result 1"

    _play(script, approval=True)


@pytest.mark.parametrize("approval", [False, True], ids=["allowed", "approved"])
@pytest.mark.parametrize("way", ["cancelled", "closed", "closed, then cancelled"])
@pytest.mark.parametrize("effect", list(ToolEffect))
def test_a_tool_that_started_is_broken_off_only_if_nothing_is_left_to_settle(
    effect: ToolEffect, way: str, approval: bool
) -> None:
    # An approved tool runs in the decision of whoever approved it, which goes on.
    stops = way != "closed" and effect is not ToolEffect.EXTERNAL and not approval

    async def script(run: _Run) -> None:
        call = run.call()
        deciding = None
        if approval:
            [yes] = await run.asked()
            deciding = asyncio.create_task(run.decide(yes))
        await _until(lambda: bool(run.tool.entered))
        [session] = await run.sessions()
        for step in way.split(", then "):
            await run.leave(call, step)
        await run.model_answers()  # While the tool still runs, if it does.
        if stops:
            await _until(lambda: run.tool.stopped == 1)
            failed = await run.recorded(session.id, EventType.TOOL_CALL_FAILED)
            assert failed.payload["result"]["structured"]["interrupted"] is True
        else:
            assert run.tool.stopped == 0
            # Another call meanwhile gets its own result.
            if not approval:
                other = run.call(1)
                await _until(lambda: len(run.tool.entered) == 2)
                run.tool.entered[0].set()
                await run.ended(session.id, SessionStatus.COMPLETED)
                assert not other.task.done()
                run.tool.entered[1].set()
                answer = await other.answered()
                assert answer["result"]["content"][0]["text"] == "result 2"
            run.tool.entered[0].set()
            await run.ended(session.id, SessionStatus.COMPLETED)
            [completed] = await run.events(session.id, EventType.TOOL_CALL_COMPLETED)
            assert completed.payload["result"]["content"] == "result 1"
        assert call.content == b""
        if deciding is not None:
            await deciding

    _play(script, effect=effect, approval=approval)


def test_a_run_that_ends_still_stops_a_tool_that_goes_on() -> None:
    """The case that leaves a call with an unknown outcome for a person."""

    async def script(run: _Run) -> None:
        call = run.call()
        await _until(lambda: bool(run.tool.entered))
        await run.leave(call, "cancelled")

    async def after(run: _Run) -> None:
        assert run.tool.stopped == 1
        [session] = await run.sessions()
        assert session.status is SessionStatus.INTERRUPTED
        assert not await run.events(
            session.id, EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED
        )

    _play(script, after=after)


def test_a_run_that_ends_closes_the_approval_of_a_call() -> None:
    async def script(run: _Run) -> None:
        run.call()
        await run.asked()

    async def after(run: _Run) -> None:
        [session] = await run.sessions()
        assert session.status is SessionStatus.FAILED
        assert await run.reason(session.id) == "The external agent no longer waits for this call."

    _play(script, approval=True, after=after)


def test_only_the_named_call_is_cancelled() -> None:
    async def script(run: _Run) -> None:
        clients = []
        for _ in range(2):
            begun = run.post("initialize", {}, id=0)
            await begun.answered()
            clients.append(begun.headers["mcp-session-id"])
        assert clients[0] != clients[1]
        first = run.call(7, clients[0])
        [approval] = await run.asked()
        # The second waits for the lock that the first one holds.
        second = run.call(7, clients[1])
        await run.post("notifications/cancelled", {"requestId": 8}, session=clients[0]).answered()
        await run.post("notifications/cancelled", {"requestId": "7"}, session=clients[0]).answered()
        await run.post("notifications/cancelled", {"requestId": 7}).answered()
        await run.post("notifications/cancelled", {"requestId": [7]}).answered()
        await run.leave(second, "cancelled", 7, clients[1])
        assert not first.task.done()
        deciding = asyncio.create_task(run.decide(approval))
        await _until(lambda: bool(run.tool.entered))
        run.tool.entered[0].set()
        await deciding
        assert (await first.answered())["result"]["content"][0]["text"] == "result 1"
        # One that never came to its turn has left nothing.
        assert [session.id for session in await run.sessions()] == [approval.session_id]
        # Nor does a cancellation that comes after the answer do anything.
        await run.post("notifications/cancelled", {"requestId": 7}, session=clients[0]).answered()
        await run.model_answers()

    _play(script, approval=True)


@pytest.mark.parametrize("way", ["cancelled", "closed"])
@pytest.mark.parametrize("effect", [ToolEffect.NONE, ToolEffect.EXTERNAL])
def test_a_yes_and_a_caller_that_leaves_at_any_turn(effect: ToolEffect, way: str) -> None:
    """Either the tool never starts, or it is a tool that had started."""

    started = never = 0

    async def script(run: _Run) -> None:
        nonlocal started, never
        turn = 0
        while True:
            known, entered = {session.id for session in await run.sessions()}, len(run.tool.entered)
            call = run.call(turn)
            approval = next(
                approval for approval in await run.asked() if approval.session_id not in known
            )
            deciding = asyncio.create_task(run.decide(approval))
            for _ in range(turn):
                await asyncio.sleep(0)
            ran = len(run.tool.entered) > entered
            await run.leave(call, way, turn)
            await run.model_answers()
            await asyncio.wait({deciding}, timeout=0.05)
            for may_end in run.tool.entered[entered:]:
                may_end.set()
            await asyncio.wait({deciding}, timeout=10)
            assert deciding.done() and not deciding.cancelled()
            await _until(lambda: not run.bridge.active)
            session = await run.app.session_store.load(approval.session_id)
            recorded = await run.events(
                session.id, EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED
            )
            if len(run.tool.entered) == entered:
                never += 1
                assert not recorded and session.status is not SessionStatus.INTERRUPTED
            else:
                started += 1
                assert len(recorded) == 1  # Nothing for a person to find out.
            if ran:
                return
            turn += 1

    # One run for all turns, each of them a call of its own.
    _play(script, effect=effect, approval=True, seconds=200)
    assert started and never > 5


def test_a_permission_request_that_is_taken_back_closes_its_approval() -> None:
    async def script(run: _Run) -> None:
        asking = asyncio.create_task(
            run.bridge.authorize(
                "act",
                {},
                "call",
                parent_session_id=run.context.session_id,
                execution_deadline=run.context.execution_deadline,
            )
        )
        [approval] = await run.asked()
        asking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asking
        assert (await run.app.session_store.load(approval.session_id)).status is (
            SessionStatus.FAILED
        )
        with pytest.raises(SessionClosedConflict):
            await run.decide(approval)

    _play(script, approval=True)


@pytest.mark.parametrize("own_reason", [None, "It writes."], ids=["by policy", "by the tool"])
@pytest.mark.parametrize("way", ["cancelled", "closed"])
def test_the_approval_of_a_second_call_names_the_first_that_still_runs(
    way: str, own_reason: str | None
) -> None:
    asked_for = own_reason or "Tool requires caller approval by policy: act"

    async def script(run: _Run) -> None:
        transport = httpx.ASGITransport(
            app=create_server(run.app, config=ServerConfig(access=OpenAccess()))
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            async def item() -> tuple[ToolApprovalRequest, str]:
                [yes] = await run.asked()
                answer = (await client.get("/api/inbox")).json()
                [shown] = [i for i in answer["items"] if i["session_id"] == yes.session_id]
                return yes, shown["detail"]

            first = run.call(1)
            yes, detail = await item()
            assert "still running" not in detail
            deciding = [asyncio.create_task(run.decide(yes))]
            await _until(lambda: len(run.tool.entered) == 1)

            await run.leave(first, way, 1)
            second = run.call(2)
            no, detail = await item()
            assert detail.startswith(asked_for)
            assert "still running" in detail and yes.session_id in detail
            await run.decide(no.model_copy(update={"decision": ToolApprovalDecision.DENY}))
            assert (await second.answered())["result"]["isError"] is True

            # Once it has ended there is nothing to say.
            run.tool.entered[0].set()
            await run.ended(yes.session_id, SessionStatus.COMPLETED)
            await _until(lambda: not run.bridge.unwaited)
            third = run.call(3)
            yes, detail = await item()
            assert "still running" not in detail
            deciding.append(asyncio.create_task(run.decide(yes)))
            await _until(lambda: len(run.tool.entered) == 2)
            run.tool.entered[1].set()
            assert (await third.answered())["result"]["content"][0]["text"] == "result 2"
            await asyncio.gather(*deciding)

    _play(script, approval=own_reason is None, seconds=60, own_reason=own_reason)


def test_only_calls_of_the_same_tool_and_run_are_named() -> None:
    app = CayuApp(enable_logging=False)
    tool = _Act(ToolEffect.EXTERNAL)
    bridge = CayuToolBridge(app, name="native", tools=[tool], policy=AllowAllToolPolicy())
    for session_id, parent, leaves in [
        ("one", "run", True),
        ("two", "run", False),
        ("three", "other run", True),
    ]:
        bridge.active.add(session_id)
        bridge.started[session_id] = True
        if leaves:
            caller = ToolCaller(session_id=session_id, parent_session_id=parent)
            assert not bridge.caller_left("act", caller, cancelled=True)
    assert bridge.running_unwaited("act", "run") == ["one"]
    assert bridge.running_unwaited("other tool", "run") == []
    assert bridge.running_unwaited("act", None) == []
