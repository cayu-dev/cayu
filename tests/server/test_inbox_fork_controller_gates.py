"""A fork controller's fork that stops at a gate is not a person's to decide.

A controller may let its forks use a host tool that needs approval. When the
fork proposes that tool it stops at the gate, and only its controller reads it
there. The gate is not listed or counted in the host's inbox, no inbox or
resolution route can approve, deny or dismiss it, and nothing continues the fork
behind the controller's back: no tool runs and no model is called.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_session_fork_overlays import (
    USAGE,
    durable_budget_ledger,
    fork_budget_limit,
)
from tests.runtime.runtime_provider_support import FakeProvider
from tests.runtime.runtime_tool_support import RequireApprovalPolicy, SideEffectTool
from tests.server.test_server_inbox import _as, _authenticate

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.review import HumanReviewDenied
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.fork_controllers import ForkController
from cayu.messages import Message
from cayu.providers.base import ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.sessions import ForkOverlay, ForkSessionRequest, ResumeRequest
from cayu.sessions._inbox_item_ids import inbox_session_item_id
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.records import PendingActionKind, SessionStatus
from cayu.sessions.requests import RunRequest

__all__ = ["conformance_postgres_dsn", "session_store_case"]

AGENT = "assistant"
CONTROLLER = "observer"
SUBJECT = "svc:observer"
TRUNK = "trunk"
PERSON_GATE = "person-gate"
FORK = "observer-fork"


def _turn(*events: ModelStreamEvent, finish: str) -> list[ModelStreamEvent]:
    return [*events, ModelStreamEvent.completed({"finish_reason": finish, "usage": USAGE})]


def _provider() -> FakeProvider:
    call = ModelStreamEvent.tool_call(id="call_1", name="side_effect", arguments={})
    return FakeProvider(
        [
            _turn(ModelStreamEvent.text_delta("done"), finish="stop"),  # the trunk
            _turn(call, finish="tool_calls"),  # a host session at an ordinary gate
            _turn(call, finish="tool_calls"),  # the fork at its gate
            # Only a continuation of the fork would read this.
            _turn(ModelStreamEvent.text_delta("continued"), finish="stop"),
        ]
    )


def _app(store, provider: FakeProvider, tool: SideEffectTool) -> CayuApp:
    app = CayuApp(
        session_store=store, enable_logging=False, budget_ledger=durable_budget_ledger(store)
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=AGENT, model="fake-model"),
        tools=[tool],
        tool_policy=RequireApprovalPolicy(),
    )
    app.enroll_fork_controller(
        ForkController(
            name=CONTROLLER,
            subjects=(SUBJECT,),
            agents=(AGENT,),
            host_tools=("side_effect",),
            allow_model_runs=True,
            fork_budget_limit=fork_budget_limit(),
        )
    )
    return app


async def _drain(stream) -> list:
    return [event async for event in stream]


async def _run(app: CayuApp, session_id: str) -> None:
    await _drain(
        app.run(
            RunRequest(
                agent_name=AGENT, session_id=session_id, messages=[Message.text("user", "go")]
            )
        )
    )


async def _fork_to_its_gate(app: CayuApp) -> None:
    controller = app.fork_controller_access(SUBJECT)
    await _drain(
        controller.fork(
            ForkSessionRequest(
                source_session_id=TRUNK,
                session_id=FORK,
                overlay=ForkOverlay(controller=CONTROLLER, instructions="Try the tool."),
            )
        )
    )
    await _drain(
        controller.resume(ResumeRequest(session_id=FORK, messages=[Message.text("user", "try")]))
    )


def test_a_controller_forks_gate_stays_out_of_the_inbox_and_cannot_be_settled(
    session_store_case,
) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        try:
            provider, tool = _provider(), SideEffectTool()
            app = _app(store, provider, tool)
            await _run(app, TRUNK)
            await _run(app, PERSON_GATE)
            await _fork_to_its_gate(app)
            fork = await store.load(FORK)
            assert fork is not None and fork.status is SessionStatus.INTERRUPTED
            # The store still knows the gate; it is the inbox that leaves it out.
            [pending] = (
                await store.query_pending_actions(PendingActionQuery(session_id=FORK))
            ).actions
            assert pending.kind is PendingActionKind.TOOL_APPROVAL
            item_id = inbox_session_item_id(
                "approval", FORK, pending.event.sequence, pending.attention_id
            )

            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                listed = (await client.get("/api/inbox", headers=_as("signer"))).json()
                counts = (await client.get("/api/inbox/counts", headers=_as("signer"))).json()
                read = await client.get(f"/api/inbox/{item_id}", headers=_as("signer"))
                settled = {
                    decision: await client.post(
                        f"/api/inbox/{item_id}/settle",
                        json={"decision": decision, "reason": "Not ours to decide."},
                        headers=_as("signer"),
                    )
                    for decision in ("approve", "deny", "dismiss")
                }
                resolved = await client.post(
                    "/api/tool-approvals/resolve",
                    json={
                        "session_id": FORK,
                        "approval_id": pending.approval_id,
                        "tool_round_id": pending.round_id,
                        "tool_call_id": pending.tool_call_id,
                        "decision": "approve",
                    },
                    headers=_as("signer"),
                )
            denied_in_process: BaseException | None = None
            try:
                await _drain(
                    app.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id=FORK,
                            approval_id=pending.approval_id,
                            tool_round_id=pending.round_id,
                            tool_call_id=pending.tool_call_id,
                            decision=ToolApprovalDecision.DENY,
                        )
                    )
                )
            except HumanReviewDenied as exc:
                denied_in_process = exc
            # Give anything a refused decision might have started time to run.
            await asyncio.sleep(0.2)
            # The controller can't talk past the gate either: the fork keeps waiting.
            resumed: BaseException | None = None
            try:
                await _drain(
                    app.fork_controller_access(SUBJECT).resume(
                        ResumeRequest(session_id=FORK, messages=[Message.text("user", "again")])
                    )
                )
            except RuntimeError as exc:
                resumed = exc
            return (
                listed,
                counts,
                read,
                settled,
                resolved,
                denied_in_process,
                resumed,
                await store.load(FORK),
                len(provider.requests),
                tool.calls,
            )
        finally:
            await _close_store(store)

    (
        listed,
        counts,
        read,
        settled,
        resolved,
        denied_in_process,
        resumed,
        fork,
        model_calls,
        tool_calls,
    ) = asyncio.run(scenario())

    # Only the host session's gate is a person's.
    assert [item["session_id"] for item in listed["items"]] == [PERSON_GATE]
    assert counts["counts"]["approval"] == 1
    if counts["complete"]:
        assert counts["total_count"] == 1
    assert read.status_code == 404, read.text
    for decision, response in settled.items():
        assert response.status_code == 404, (decision, response.text)
    assert resolved.status_code == 403, resolved.text
    assert denied_in_process is not None
    assert resumed is not None
    # The fork still waits at its gate, for its controller: no tool, no model call.
    assert fork is not None and fork.status is SessionStatus.INTERRUPTED
    assert model_calls == 3
    assert tool_calls == []


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_the_host_still_decides_its_own_gate(decision) -> None:
    """The same deployment's ordinary gate still settles through the inbox."""

    async def scenario():
        from cayu.sessions.memory import InMemorySessionStore

        store = InMemorySessionStore()
        provider, tool = _provider(), SideEffectTool()
        app = _app(store, provider, tool)
        await _run(app, TRUNK)
        await _run(app, PERSON_GATE)
        transport = httpx.ASGITransport(
            app=create_server(app, config=ServerConfig.protected(_authenticate))
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            [item] = (await client.get("/api/inbox", headers=_as("signer"))).json()["items"]
            response = await client.post(
                f"/api/inbox/{item['id']}/settle",
                json={"decision": decision},
                headers=_as("signer"),
            )
        return response

    response = asyncio.run(scenario())
    assert response.status_code == 200, response.text
    assert response.json()["item"]["settlement"]["decision"] == decision
