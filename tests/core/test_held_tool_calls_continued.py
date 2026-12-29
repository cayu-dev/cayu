"""A session that goes on from a conversation is told once how the calls that one held ended."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

import pytest
from tests.core.session_store_conformance.support import (
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_held_tool_call_outcomes import HOLD, NOTE, Mail, untold
from tests.core.test_held_tool_calls import (
    MAIL,
    PerTool,
    ScriptedModelProvider,
    _approve,
    calls,
    make_app,
    proposals,
    say,
    turn,
)
from tests.core.test_session_rollover import _SummaryCompactor

from cayu import CayuApp, Message, RunRequest
from cayu.agents import AgentSpec
from cayu.context import CheckpointCompactionContextPolicy
from cayu.messages import MessageRole
from cayu.resource_access import ResourceAccessPolicy, admit_access
from cayu.sessions import ForkSessionRequest, ResumeRequest
from cayu.sessions._access_rules import (
    SessionAccessRule,
    SessionAccessScope,
    SessionAccessSelector,
)

__all__ = ["conformance_postgres_dsn", "session_store_case"]


def _app(store=None):
    """One held call in "talk", and an answer to every turn after it."""

    return make_app(
        [calls(MAIL), *(say() for _ in range(9))],
        [Mail()],
        store=store,
        context_policy=CheckpointCompactionContextPolicy(
            compactor=_SummaryCompactor(), max_user_turns=1, compact_after_messages=3
        ),
    )


async def _fork(app: CayuApp, source: str, fork: str, cursor: int | None = None) -> None:
    request = ForkSessionRequest(
        source_session_id=source, session_id=fork, transcript_cursor=cursor, copy_checkpoint=False
    )
    assert [event async for event in app.fork_session(request)]


async def _notes(app: CayuApp, session_id: str) -> list[str]:
    return [
        message.content[0].text
        for message in await app.session_store.load_transcript(session_id)
        if message.role is MessageRole.USER and message.content[0].text.startswith(NOTE)
    ]


async def _hears_once(app: CayuApp, session_id: str, name: str) -> None:
    before = await _notes(app, session_id)
    await turn(app, "And now?", session_id)
    [note] = (await _notes(app, session_id))[len(before) :]
    assert name in note and "approved this call and it ran" in note
    await turn(app, "Thanks.", session_id)
    assert len(await _notes(app, session_id)) == len(before) + 1


def test_a_successor_is_told_and_so_is_the_successor_of_that(session_store_case) -> None:
    async def scenario() -> None:
        app, _ = _app(await _open_store(session_store_case))
        await turn(app)
        [name] = await proposals(app)
        for source, successor in [("talk", "next"), ("next", "last")]:
            await app.roll_over_session(
                source, successor_session_id=successor, seed="What was said before."
            )
            # The same rollover again finds the same successor.
            await app.roll_over_session(
                source, successor_session_id=successor, seed="What was said before."
            )
            await turn(app, "Hello.", successor)
            assert await _notes(app, successor) == []
        await _approve(app, await app.read_tool_call_proposal(name))
        # Each of them believes that the call waits, so each is told, and only once.
        for session_id in ("last", "next", "talk"):
            await _hears_once(app, session_id, name)

    asyncio.run(scenario())


def test_a_fork_without_the_checkpoint_is_told_what_its_messages_leave_open(
    session_store_case,
) -> None:
    async def scenario() -> None:
        app, _ = _app(await _open_store(session_store_case))
        await turn(app)
        [name] = await proposals(app)
        store = app.session_store
        held_at = len(await store.load_transcript("talk"))
        await _fork(app, "talk", "all")
        await _fork(app, "all", "fork of a fork")
        await _fork(app, "talk", "before the call", 1)
        await _approve(app, await app.read_tool_call_proposal(name))
        await _hears_once(app, "talk", name)

        # The source was told since, but at this position it wasn't.
        await _fork(app, "talk", "before the note", held_at)
        for fork in ("all", "fork of a fork", "before the note"):
            await _hears_once(app, fork, name)
        await _fork(app, "talk", "after the note")
        await _fork(app, "before the call", "nothing held")
        for fork in ("before the call", "after the note", "nothing held"):
            told = await _notes(app, fork)
            await turn(app, "And now?", fork)
            assert await _notes(app, fork) == told

    asyncio.run(scenario())


class _TeamA(ResourceAccessPolicy):
    authority = "test-policy"

    async def resolve(self, subject: str) -> SessionAccessScope:
        rules = (SessionAccessRule((SessionAccessSelector("team", values=("a",)),)),)
        return SessionAccessScope(
            read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules
        )


@pytest.mark.parametrize("became", ["waits", "ran", "deleted"])
def test_a_conversation_learns_nothing_of_a_call_it_may_not_read(became) -> None:
    async def scenario() -> None:
        app = CayuApp(resource_access_policy=_TeamA(), enable_logging=False)
        app.register_provider(ScriptedModelProvider([calls(MAIL), say(), say()]), default=True)
        app.register_agent(
            AgentSpec(name="mailer", model="scripted"),
            tools=[Mail()],
            tool_policy=PerTool(send_mail=HOLD),
        )
        labels: Mapping[str, str] = {"team": "a"}
        caller = await admit_access(app, "somebody")
        request = RunRequest(
            agent_name="mailer",
            session_id="talk",
            labels=labels,
            messages=[Message.text("user", "Write to a.")],
        )
        assert [event async for event in caller.run(request)]
        [name] = await proposals(app)
        if became == "ran":
            await _approve(app, await app.read_tool_call_proposal(name))
        if became == "deleted":
            await app.close_session(name, reason="Not needed.")
            await app.delete_session(name)
        else:
            await app.session_store.update_labels(name, {"team": "b"})
        again = ResumeRequest(session_id="talk", messages=[Message.text("user", "And now?")])
        assert [event async for event in caller.resume(again)]
        [note] = await _notes(app, "talk")
        # The same words whatever became of it, and they don't claim that it ended.
        assert note == (
            f"{NOTE}, not from the user. What became of these tool calls, which waited for a "
            "person's approval, can't be seen from this conversation. Each may still wait, may "
            f"have run or may never run.\n- send_mail: {name}"
        )
        assert await untold(app) == {}

    asyncio.run(scenario())
