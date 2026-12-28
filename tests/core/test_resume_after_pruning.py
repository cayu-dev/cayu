"""A session that stopped before the model answered, and whose events were then pruned."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.core._run_once_process import identity
from tests.core.test_session_rollover import _SummaryCompactor

from cayu import AgentSpec, CayuApp
from cayu.context.base import CheckpointCompactionContextPolicy
from cayu.evals import SessionTrajectoryError
from cayu.evals.trajectory import trajectory_from_session
from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.sessions import (
    ForkSessionRequest,
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    ResumeRequest,
    RunOnceSessionNotFinished,
    RunRequest,
    SessionStatus,
    TerminalSessionEvidenceError,
    run_once,
    run_once_attempt_id,
)
from cayu.storage import SQLiteSessionStore

SESSION = "session-1"
ENDS = {"fail": SessionStatus.FAILED, "stop": SessionStatus.INTERRUPTED}


def _copy(path: Path, name: str) -> Path:
    folder = path / name
    folder.mkdir()
    with (
        closing(sqlite3.connect(path / "sessions.sqlite")) as source,
        closing(sqlite3.connect(folder / "sessions.sqlite")) as copy,
    ):
        source.backup(copy)
    return folder


class _Provider(ModelProvider):
    name = "scripted"
    execution_profile_identity = identity("provider")

    def __init__(self) -> None:
        self.turn = "answer"
        self.asked = asyncio.Event()
        self.meanwhile = None

    async def stream(self, request):
        del request
        self.asked.set()
        if self.meanwhile is not None:
            await self.meanwhile()
        if self.turn == "fail":
            raise RuntimeError("provider is down")
        if self.turn == "stop":
            await asyncio.Event().wait()
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _World:
    def __init__(self, path, *, policy=None, tools=(), codec=None) -> None:
        self.provider = _Provider()
        self.store = SQLiteSessionStore(
            path / "sessions.sqlite", public_authority_alias_codec=codec
        )
        self.app = CayuApp(session_store=self.store, enable_logging=False)
        self.app.register_provider(self.provider, default=True)
        self.app.register_agent(
            AgentSpec(name="assistant", model="model"),
            context_policy=policy,
            tools=tools,
            targeted_tool_mode="call_tool" if tools else None,
        )

    async def turn(
        self, kind: str, *, session_id: str = SESSION, meanwhile=None, grants=()
    ) -> SessionStatus:
        self.provider.turn = kind
        self.provider.asked.clear()
        messages = [Message.text("user", "go")]
        if await self.store.load(session_id) is None:
            stream = self.app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=session_id,
                    messages=messages,
                    tool_grants=grants,
                )
            )
        else:
            stream = self.app.resume(ResumeRequest(session_id=session_id, messages=messages))

        async def consume() -> None:
            async for event in stream:
                if meanwhile is not None:
                    await meanwhile(event)

        running = asyncio.create_task(consume())
        if kind == "stop":
            await self.provider.asked.wait()
            stop = InterruptSessionRequest(session_id=session_id)
            async for _ in self.app.interrupt_session(stop):
                pass
        await running
        session = await self.store.load(session_id)
        assert session is not None
        return session.status

    async def prune(self, session_id: str | None, *, through: Event | None = None) -> int:
        last = datetime.now(UTC) if through is None else through.timestamp
        return await self.store.prune_events(
            before=last + timedelta(microseconds=1), session_id=session_id
        )

    async def recover(self) -> None:
        await self.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=SESSION, inactive_for_seconds=0)
        )

    async def types(self, session_id: str = SESSION) -> list[EventType | str]:
        return [event.type for event in await self.store.load_events(session_id)]


@pytest.mark.parametrize("scope", [SESSION, None], ids=["one-session", "store-wide"])
@pytest.mark.parametrize("turns", [("fail",), ("stop",), ("fail", "fail"), ("stop", "fail")])
def test_a_pruned_session_that_never_had_an_answer_resumes(tmp_path, turns, scope) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)
        try:
            for kind in turns:
                assert await world.turn(kind) is ENDS[kind]
                await world.prune(scope)
                assert await world.types() == []
                with pytest.raises(TerminalSessionEvidenceError):
                    await world.store.load_terminal_session_evidence(SESSION)
                with pytest.raises(SessionTrajectoryError):
                    await trajectory_from_session(world.app, SESSION)

            # The run ended, so there is nothing to recover and no second end to report.
            await world.recover()
            assert await world.types() == []

            assert await world.turn("answer") is SessionStatus.COMPLETED
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


@pytest.mark.parametrize("last", ["fail", "stop"])
def test_wherever_a_prune_cuts_the_session_resumes(tmp_path, last) -> None:
    async def scenario() -> None:
        recorded = _World(tmp_path)
        try:
            await recorded.turn(last)
            events = await recorded.store.load_events(SESSION)
        finally:
            await recorded.store.close()

        # The later cuts leave only the run's end.
        for position, last_pruned in enumerate(events):
            world = _World(_copy(tmp_path, str(position)))
            try:
                await world.prune(SESSION, through=last_pruned)
                left = {event.id for event in await world.store.load_events(SESSION)}
                assert left == {e.id for e in events if e.timestamp > last_pruned.timestamp}
                assert await world.turn("answer") is SessionStatus.COMPLETED, last_pruned.type
            finally:
                await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


@pytest.mark.parametrize("seen", ["in the run", "after it"])
def test_run_once_makes_no_further_attempt_wherever_a_prune_cuts(tmp_path, seen) -> None:
    request = RunRequest(
        agent_name="assistant", session_id=SESSION, messages=[Message.text("user", "go")]
    )

    async def scenario() -> None:
        recorded = _World(tmp_path)

        async def app_event() -> None:
            # Without this event the work could be tried again.
            await recorded.app.emit_hook_event(
                session_id=SESSION, event_type="custom.app.seen", payload={}
            )

        try:
            recorded.provider.turn = "fail"
            if seen == "in the run":
                recorded.provider.meanwhile = app_event
            assert not (await run_once(recorded.app, request)).ok
            if seen == "after it":
                await app_event()
            events = await recorded.store.load_events(SESSION)
        finally:
            await recorded.store.close()

        for position, last_pruned in enumerate([None, *events]):
            world = _World(_copy(tmp_path, str(position)))
            try:
                if last_pruned is not None:
                    await world.prune(SESSION, through=last_pruned)
                try:
                    outcome = await run_once(world.app, request, attempts=2)
                except RunOnceSessionNotFinished:
                    pass  # The end was pruned too.
                else:
                    assert (outcome.session_id, outcome.ok) == (SESSION, False)
                assert await world.store.load(run_once_attempt_id(SESSION, 2)) is None
            finally:
                await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


@pytest.mark.parametrize("pruned", ["the first run", "everything"])
@pytest.mark.parametrize(
    "died_after",
    [EventType.SESSION_RESUMED, EventType.TURN_COMPLETED, EventType.SESSION_FAILED],
)
def test_the_first_run_says_nothing_of_a_second_one_that_lost_its_worker(
    tmp_path, died_after, pruned
) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)

        async def die(event: Event) -> None:
            if event.type is died_after:
                _copy(tmp_path, "died")

        try:
            assert await world.turn("fail") is SessionStatus.FAILED
            first_run = await world.store.load_events(SESSION)
            assert await world.turn("fail", meanwhile=die) is SessionStatus.FAILED
        finally:
            await world.store.close()

        with closing(sqlite3.connect(tmp_path / "died" / "sessions.sqlite")) as connection:
            connection.execute(
                "UPDATE cayu_session_execution_owners SET owner_json = "
                "json_set(owner_json, '$.lease_expires_at', '2020-01-01T00:00:00Z')"
            )
            connection.commit()
        world = _World(tmp_path / "died")
        try:
            await world.prune(SESSION, through=None if pruned == "everything" else first_run[-1])
            # One that had ended but wasn't released has nothing that says so once its events are
            # gone, so its end is written again.
            await world.recover()
            ends = {EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED}
            [end] = [kind for kind in await world.types() if kind in ends]
            running = died_after is EventType.SESSION_RESUMED
            assert end is (EventType.SESSION_INTERRUPTED if running else EventType.SESSION_FAILED)
            assert await world.turn("answer") is SessionStatus.COMPLETED
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def test_a_prune_as_a_run_begins(tmp_path) -> None:
    async def scenario() -> None:
        world = _World(tmp_path)

        async def prune(event: Event) -> None:
            if event.type is EventType.SESSION_RESUMED:
                assert await world.prune(None) > 0

        try:
            assert await world.turn("fail") is SessionStatus.FAILED
            assert await world.turn("stop", meanwhile=prune) is SessionStatus.INTERRUPTED
            await world.prune(None)
            assert await world.turn("answer") is SessionStatus.COMPLETED
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


@pytest.mark.parametrize("child", ["fork", "successor"])
def test_a_pruned_child_that_never_ran_still_runs(tmp_path, child) -> None:
    async def scenario() -> None:
        # A successor needs a policy that summarizes. No session here is long enough for it to.
        policy = CheckpointCompactionContextPolicy(
            compactor=_SummaryCompactor(), max_user_turns=1, compact_after_messages=100
        )
        world = _World(tmp_path, policy=policy)
        try:
            await world.turn("answer")
            if child == "fork":
                request = ForkSessionRequest(source_session_id=SESSION, session_id=child)
                async for _ in world.app.fork_session(request):
                    pass
            else:
                await world.app.roll_over_session(
                    SESSION, successor_session_id=child, seed="Go on from here."
                )
            await world.prune(child)
            for kind, status in (
                ("fail", SessionStatus.FAILED),
                ("answer", SessionStatus.COMPLETED),
            ):
                assert await world.turn(kind, session_id=child) is status
                await world.prune(child)
        finally:
            await world.store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))
