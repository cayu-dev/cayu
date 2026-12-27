"""Settling an external sibling must preserve an already accepted answer."""

import asyncio

import pytest
from tests.core.test_approval_adoption_prior_effect import _LostAcknowledgement, _TrackerLookup
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.core.test_user_input import _ScriptedProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.messages import ToolResultPart
from cayu.runtime.tool_effects import (
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.tools.user_input import UserInputTool


@pytest.mark.parametrize("ask_first", [False, True])
def test_receipt_continuation_preserves_the_answer_in_either_model_order(ask_first):
    async def scenario():
        sid = "input-and-effect"
        store = InMemorySessionStore()
        calls = [
            ("ask", "ask_user", {"question": "Which build failed?"}),
            ("file", "file_bug", {"title": "Crash"}),
        ]
        provider = _ScriptedProvider(calls if ask_first else list(reversed(calls)))
        tool = _LostAcknowledgement()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="reporter", model="test"),
            tools=[tool, UserInputTool()],
            tool_effect_reconcilers={
                "file_bug": ToolEffectReconciliationRegistration(
                    reconciler=_TrackerLookup(), spec=_spec(supports_lookup=True)
                )
            },
        )
        try:
            initial = [
                e
                async for e in app.run(
                    RunRequest(
                        session_id=sid,
                        agent_name="reporter",
                        messages=[Message.text("user", "report this")],
                    )
                )
            ]
            pause = next(e for e in initial if e.type is EventType.SESSION_AWAITING_USER_INPUT)
            response = UserInputResponse(
                session_id=sid, input_id=pause.payload["input_id"], answer="Build 245"
            )
            interrupted = [e async for e in app.resolve_user_input(response)]
            assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
            started = next(
                e
                for e in interrupted
                if e.type is EventType.TOOL_CALL_STARTED and e.tool_name == "file_bug"
            )
            pending = (await store.load_checkpoint(sid))["pending_user_input"]
            assert pending["assistant_publication"]["secret_resolution_scope"] == "static"
            if ask_first:
                [stage] = pending["staged_terminals"]
                assert stage["tool_call_id"] == "ask"
                assert stage["event"]["payload"]["result"]["content"] == response.answer
                assert stage.get("publication_started_at") is None
            target = await app.inspect_tool_effect(
                sid,
                tool_round_id=started.payload["tool_round_id"],
                tool_call_id=started.payload["tool_call_id"],
            )
            request = ToolEffectReconciliationRequest(
                **target.model_dump(), lookup=True, user_input_response=response
            )
            events = [e async for e in app.reconcile_tool_effect(request)]
            assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
            assert len(tool.calls) == 1 and len(provider.requests) == 2
            results = {
                p.tool_name: p
                for m in provider.requests[-1].messages
                for p in m.content
                if isinstance(p, ToolResultPart)
            }
            assert results["file_bug"].content == "Filed once"
            assert results["ask_user"].content == response.answer
            assert not results["ask_user"].is_error
        finally:
            await app.aclose()

    asyncio.run(scenario())
