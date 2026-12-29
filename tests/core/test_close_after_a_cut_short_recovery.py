"""A close ends a session whatever the recovery before it had stored when its process died."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.test_abandoned_session_resume import _proposal_app
from tests.environments.test_sandbox_discard_steps import _after_each_commit
from tests.runtime.runtime_provider_support import VersionedFakeProvider

from cayu import (
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import IncompleteSessionRecoveryRequest
from cayu.sessions.records import SessionIdentity, SessionStatusConflict
from cayu.storage.sqlite import SQLiteSessionStore

CLAIM = "incomplete_session_recovery_claim"
SESSION, ABOVE = "cut-short", "above"
REASON = "No longer needed."
UNFINISHED = {"pending_session_interrupt", "session_run_operation"}
ENDINGS = {EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED}


def _copy(source, target):
    with (
        contextlib.closing(sqlite3.connect(source)) as current,
        contextlib.closing(sqlite3.connect(target)) as copied,
    ):
        current.backup(copied)
    return target


def _later(path, hours):
    return SQLiteSessionStore(
        path, ownership_clock=lambda: datetime.now(UTC) + timedelta(hours=hours)
    )


class _Looks(Tool):
    spec = ToolSpec(
        name="look",
        description="Look something up.",
        input_schema={"type": "object"},
        effect=ToolEffect.NONE,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:look", behavior_version="1", implementation_version="1"
        ),
    )
    receipt = None

    def __init__(self):
        self.started = asyncio.Event()

    async def run(self, _context, _arguments):
        self.started.set()
        await asyncio.Event().wait()
        return ToolResult(content="Never.")


def _app(store, *model, tool=None, provider="fake"):
    answers = VersionedFakeProvider(list(model))
    answers.name = provider
    return _proposal_app(store, tool or _Looks(), answers)


async def _drain(stream):
    async for _event in stream:
        pass


async def _recovers(app):
    await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=SESSION, inactive_for_seconds=0)
    )


async def _ends(store):
    return [e.type for e in await store.load_events(SESSION) if e.type in ENDINGS]


async def _cut_short(tmp_path, *, later_turn):
    """The database after each write of a recovery of a lost tool call's session.

    One for each different state, by its owner, what the checkpoint holds and what is published.
    """

    running, lost = tmp_path / "running.db", tmp_path / "lost.db"
    store, tool = SQLiteSessionStore(running), _Looks()
    above, first = (
        RunRequest(
            agent_name="assistant",
            session_id=session_id,
            parent_session_id=parent,
            messages=[Message.text("user", "Hi.")],
        )
        for session_id, parent in ((ABOVE, None), (SESSION, ABOVE))
    )
    await store.create(above, identity=SessionIdentity(provider_name="fake", model="fake-model"))
    if later_turn:
        app = _app(
            store,
            ModelStreamEvent.text_delta("Hello."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        await _drain(app.run(first))
        await app.aclose()
    app = _app(
        store,
        ModelStreamEvent.tool_call(id="look", name="look", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        tool=tool,
    )
    again = ResumeRequest(session_id=SESSION, messages=[Message.text("user", "Look.")])
    turn = asyncio.create_task(_drain(app.resume(again) if later_turn else app.run(first)))
    await asyncio.wait_for(tool.started.wait(), 60)
    _copy(running, lost)  # Its process dies here.
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    await app.aclose()
    await store.close()

    taken, seen = [], []
    store = _later(lost, 1)

    async def note():
        status = (await store.load(SESSION)).status
        owner = (await store._inspect_session_execution_owner(SESSION)).state
        held = sorted(await store.load_checkpoint(SESSION))
        state = (status, owner == "unknown", held, await _ends(store))
        if state not in seen:
            seen.append(state)
            taken.append(_copy(lost, tmp_path / f"after-{len(taken) + 1}.db"))

    app = _app(store)
    with _after_each_commit(store, lost, note):
        await _recovers(app)
    await app.aclose()
    await store.close()
    return taken


async def _asks_for(call):
    """The refusal of a close, or None when it closed the session."""

    try:
        await call
    except SessionStatusConflict as refused:
        return str(refused)
    return None


@pytest.mark.parametrize("closes", [SESSION, ABOVE], ids=["itself", "from above"])
@pytest.mark.parametrize("later_turn", [False, True], ids=["first turn", "later turn"])
def test_a_close_first_finishes_what_a_recovery_left(tmp_path, later_turn, closes):
    async def scenario():
        met = []
        for path in await _cut_short(tmp_path, later_turn=later_turn):
            store = _later(path, 2)
            app = _app(store)
            status = (await store.load(SESSION)).status
            held = set(await store.load_checkpoint(SESSION))
            if closes == ABOVE and status is not SessionStatus.INTERRUPTED:
                continue  # Refused: what is below still runs.
            met.append((status, held & UNFINISHED, CLAIM in held))
            refused = await _asks_for(app.close_session(closes, reason=REASON))
            if refused is not None:
                # Taken over by a recovery that isn't on record as the owner.
                assert status is SessionStatus.RUNNING and CLAIM in held
                assert "finish it with recover_incomplete_session" in refused
                await _recovers(app)
                refused = await _asks_for(app.close_session(closes, reason=REASON))
            assert refused is None
            assert (await store.load(closes)).status is SessionStatus.FAILED
            assert (await store.load(SESSION)).status is SessionStatus.FAILED
            assert not UNFINISHED.intersection(await store.load_checkpoint(SESSION))
            # The interruption is told once, and the close after it, once.
            assert await _ends(store) == [EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED]
            await app.close_session(closes, reason=REASON)
            assert len(await _ends(store)) == 2
            await app.aclose()
            await store.close()
        # What a recovery leaves in turn, so that no state is missed if its writes change.
        run = {"session_run_operation"} if later_turn else set()
        for left in ({"pending_session_interrupt", *run}, run):
            assert (SessionStatus.INTERRUPTED, left, True) in met
        if closes == SESSION:
            assert (SessionStatus.RUNNING, run, True) in met

    asyncio.run(scenario())


def test_an_interruption_is_finished_without_the_providers_registration(tmp_path):
    async def scenario():
        for path in await _cut_short(tmp_path, later_turn=True):
            store = _later(path, 2)
            if (await store.load(SESSION)).status is SessionStatus.INTERRUPTED:
                app = _app(store, provider="another")
                await app.close_session(SESSION, reason=REASON)
                assert await _ends(store) == [
                    EventType.SESSION_INTERRUPTED,
                    EventType.SESSION_FAILED,
                ]
                await app.aclose()
            await store.close()

    asyncio.run(scenario())


def test_a_close_waits_while_somebody_else_finishes_the_interruption(tmp_path):
    async def scenario():
        paths = await _cut_short(tmp_path, later_turn=True)
        # As soon as the recovery has stopped: its claim hasn't expired.
        for path in paths:
            store = _later(path, 1)
            left = UNFINISHED.intersection(await store.load_checkpoint(SESSION))
            before = await store.load(SESSION)
            if before.status is SessionStatus.INTERRUPTED and left:
                app = _app(store)
                refused = await _asks_for(app.close_session(SESSION, reason=REASON))
                assert refused is not None and "close it again once it is" in refused
                assert await store.load(SESSION) == before
                await app.aclose()
            await store.close()

    asyncio.run(scenario())
