"""A session on an external wait compacts its context like any other session."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from tests.core.test_external_wait_hosting import RENDERER, WORKER, _delivery, _drain, _reserve
from tests.core.test_external_waits_in_tasks import _session_id
from tests.core.test_external_waits_in_tasks_recovery import _Lookup, hosted

from cayu import AgentSpec, Message, RunRequest
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.sessions._session_continuation_store import ROOT_KEY
from cayu.sessions.requests import CompactSessionRequest
from cayu.tools.base import ToolResult


class _LongLookup(_Lookup):
    async def run(self, ctx, args):
        return ToolResult(content="x" * 4000)


def _says(text):
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _looks_up(call_id):
    return [
        ModelStreamEvent.tool_call(name="lookup", arguments={}, id=call_id),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("by_hand", [False, True], ids=["in_its_turns", "by_hand_too"])
def test_a_session_parks_compacts_and_resumes(backend, by_hand, tmp_path, request):
    # The PostgreSQL cases share one database, so each has a session of its own.
    key = "job-by-hand" if by_hand else "job-in-turns"
    session_id = _session_id(key)

    async def scenario():
        provider = ScriptedModelProvider(
            [_looks_up("call-1"), _says("Waiting."), _looks_up("call-2"), _says("Done.")]
        )
        summarizer = ScriptedModelProvider([_says("The render is queued.") for _ in range(6)])
        async with hosted(backend, tmp_path, request, provider=provider) as (
            clock,
            app,
            hosting,
            scope,
            _,
        ):
            app.register_agent(
                AgentSpec(name="compacting", model="model"),
                tools=[_LongLookup()],
                context_policy=CheckpointCompactionContextPolicy(
                    compactor=ModelCompactor(provider=summarizer, model="summary"),
                    compact_after_estimated_context_tokens=1_600,
                    max_recent_context_tokens=1_000,
                    reserved_output_tokens=100,
                ),
            )

            async def compacted():
                events = await app.session_store.load_events(session_id)
                assert EventType.CONTEXT_COMPACTION_FAILED not in {event.type for event in events}
                return sum(event.type is EventType.CONTEXT_COMPACTION_COMPLETED for event in events)

            async def index():
                return (await app.session_store.load_checkpoint(session_id))[ROOT_KEY]

            correlation, registration = await _reserve(
                hosting, scope, key=key, deadline=clock() + timedelta(days=30)
            )
            await hosting.register(registration, context=WORKER)
            await hosting.run_to_wait(
                RunRequest(
                    agent_name="compacting",
                    session_id=session_id,
                    messages=[Message.text("user", "Answer.")],
                ),
                registration,
                context=WORKER,
            )
            first = await compacted()
            assert first >= 1
            waiting = await index()
            assert [entry["state"] for entry in waiting["entries"]] == ["WAITING"]

            if by_hand:
                session = await app.session_store.load(session_id)
                request_by_hand = CompactSessionRequest(
                    session_id=session_id,
                    idempotency_key="by-hand",
                    expected_run_epoch=session.run_epoch,
                    expected_transcript_cursor=await app.session_store.load_transcript_cursor(
                        session_id
                    ),
                )
                async for _ in app.compact_session(request_by_hand):
                    pass
                assert await index() == waiting

            await hosting.deliver(_delivery(correlation), context=RENDERER)
            # PostgreSQL stamps the delivery with its own time, which the test's clock is behind.
            clock.advance(3600)
            await _drain(app)
            assert await compacted() > first
            wait = await hosting.waits.inspect(correlation, context=WORKER)
            assert wait.outcome.kind == "event" and wait.handoff == "settled"
            assert (await app.session_store.load(session_id)).status.value == "completed"
            assert len(provider.requests) == 4

    asyncio.run(asyncio.wait_for(scenario(), 120))
