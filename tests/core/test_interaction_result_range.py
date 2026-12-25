"""Answers in a session's first input are never reported as its interaction's result."""

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.providers import ModelStreamEvent

ANSWER = [ModelStreamEvent.text_delta("own answer"), ModelStreamEvent.completed()]
HISTORY = [Message.text("user", "earlier question"), Message.text("assistant", "earlier answer")]


def result_range(event):
    return tuple(event.payload[f"result_transcript_{edge}"] for edge in ("start", "end"))


def application(system_prompt, batches):
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider(batches), default=True)
    app.register_agent(AgentSpec(name="agent", model="model", system_prompt=system_prompt))
    return app


@pytest.mark.parametrize("system_prompt", [None, "Be brief."])
@pytest.mark.parametrize(
    "messages",
    [
        [Message.text("user", "question")],
        [*HISTORY, Message.text("user", "question")],
        # A fork can start without any new input, so its history ends in an answer.
        HISTORY,
        HISTORY[1:],
    ],
)
def test_result_starts_after_the_whole_first_input(system_prompt, messages):
    async def scenario():
        app = application(system_prompt, [ANSWER])
        request = RunRequest(agent_name="agent", session_id="s", messages=messages)
        events = [event async for event in app.run(request)]
        (completed,) = [e for e in events if e.type is EventType.INTERACTION_COMPLETED]
        own = len(messages) + (system_prompt is not None)
        assert result_range(completed) == (own, own)

    asyncio.run(scenario())


def test_a_later_interaction_keeps_its_own_range():
    async def scenario():
        from cayu.sessions.requests import ResumeRequest

        app = application(None, [ANSWER, ANSWER])
        request = RunRequest(agent_name="agent", session_id="s", messages=HISTORY)
        async for _ in app.run(request):
            pass
        resumed = ResumeRequest(session_id="s", messages=[Message.text("user", "and now?")])
        events = [event async for event in app.resume(resumed)]
        (completed,) = [e for e in events if e.type is EventType.INTERACTION_COMPLETED]
        assert result_range(completed) == (4, 4)

    asyncio.run(scenario())


def test_closing_before_the_session_starts_reports_no_result():
    async def scenario():
        app = application(None, [ANSWER])
        request = RunRequest(agent_name="agent", session_id="s", messages=HISTORY)
        stream = app.run(request)
        async for event in stream:
            if event.type is EventType.INTERACTION_STARTED:
                break
        await stream.aclose()
        (interrupted,) = [
            event
            for event in await app.session_store.load_events("s")
            if event.type is EventType.INTERACTION_INTERRUPTED
        ]
        assert result_range(interrupted) == (None, None)

    asyncio.run(scenario())
