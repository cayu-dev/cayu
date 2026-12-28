"""Exact evidence and trajectories are refused once any event of a session was pruned."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import timedelta

import pytest
from tests.core._run_once_process import identity

from cayu import AgentSpec, CayuApp
from cayu.evals import SessionTrajectoryError
from cayu.evals.trajectory import trajectory_from_session
from cayu.messages import Message
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime.evidence_spool import EvidenceSpool, IncrementalEvidenceLimits
from cayu.sessions import (
    ResumeRequest,
    RunRequest,
    SessionStatus,
    TerminalSessionEvidenceError,
    TerminalSessionEvidenceErrorCode,
)
from cayu.storage import SQLiteSessionStore

SESSION = "session-1"
MESSAGES = [Message.text("user", "go")]


class _Provider(ModelProvider):
    name = "scripted"
    execution_profile_identity = identity("provider")
    fails = True

    async def stream(self, request):
        del request
        if self.fails:
            raise RuntimeError("provider is down")
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _open(path) -> tuple[CayuApp, SQLiteSessionStore, _Provider]:
    store, provider = SQLiteSessionStore(path / "sessions.sqlite"), _Provider()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="model"))
    return app, store, provider


async def _fail(app: CayuApp) -> None:
    request = RunRequest(agent_name="assistant", session_id=SESSION, messages=MESSAGES)
    async for _ in app.run(request):
        pass


async def _resume(app: CayuApp) -> None:
    async for _ in app.resume(ResumeRequest(session_id=SESSION, messages=MESSAGES)):
        pass


async def _refused(app: CayuApp, store: SQLiteSessionStore, sequence: int) -> None:
    pruned = f"Events up to sequence {sequence} were pruned."
    with pytest.raises(TerminalSessionEvidenceError, match=pruned) as evidence:
        await store.load_terminal_session_evidence(SESSION)
    assert evidence.value.code is TerminalSessionEvidenceErrorCode.EVIDENCE_INCONSISTENT
    with (
        EvidenceSpool(IncrementalEvidenceLimits()) as spool,
        pytest.raises(TerminalSessionEvidenceError, match=pruned),
    ):
        await store.export_terminal_session_evidence(SESSION, spool=spool)
    with pytest.raises(SessionTrajectoryError) as trajectory:
        await trajectory_from_session(app, SESSION)
    assert trajectory.value.terminal_code is TerminalSessionEvidenceErrorCode.EVIDENCE_INCONSISTENT


def test_a_session_is_no_exact_evidence_wherever_a_prune_cut_it(tmp_path) -> None:
    async def scenario() -> None:
        app, store, _ = _open(tmp_path)
        try:
            await _fail(app)
            events = await store.load_events(SESSION)
            assert (await store.load_terminal_session_evidence(SESSION)).events
            assert (await trajectory_from_session(app, SESSION)).events

            for event in events:
                before = event.timestamp + timedelta(microseconds=1)
                await store.prune_events(before=before, session_id=SESSION)
                assert event not in await store.load_events(SESSION)
                chain = await store.read_event_chain_head(SESSION)
                assert chain.starts_after_sequence is not None
                await _refused(app, store, chain.starts_after_sequence)
        finally:
            await store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def test_a_complete_later_run_does_not_make_up_for_a_pruned_one(tmp_path) -> None:
    async def scenario() -> None:
        app, store, provider = _open(tmp_path)
        try:
            await _fail(app)
            first = (await store.load_events(SESSION))[0]
            before = first.timestamp + timedelta(microseconds=1)
            assert await store.prune_events(before=before, session_id=SESSION) == 1
            chain = await store.read_event_chain_head(SESSION)
            provider.fails = False
            await _resume(app)
            session = await store.load(SESSION)
            assert session is not None and session.status is SessionStatus.COMPLETED
            assert chain.starts_after_sequence is not None
            await _refused(app, store, chain.starts_after_sequence)
        finally:
            await store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))


def test_events_from_before_chaining_are_not_taken_for_pruned_ones(tmp_path) -> None:
    async def scenario() -> None:
        app, store, _ = _open(tmp_path)
        try:
            await _fail(app)
            old = await store.load_events(SESSION)
        finally:
            await store.close()
        with closing(sqlite3.connect(tmp_path / "sessions.sqlite")) as connection:
            connection.execute("UPDATE cayu_events SET chain_hash = NULL")
            connection.execute("DELETE FROM cayu_event_chains")
            connection.commit()

        app, store, _ = _open(tmp_path)
        try:
            await _resume(app)
            chain = await store.read_event_chain_head(SESSION)
            assert chain.starts_after_sequence is not None
            assert (await store.load_terminal_session_evidence(SESSION)).events
            assert (await trajectory_from_session(app, SESSION)).events

            new = [e for e in await store.load_events(SESSION) if e.id not in {o.id for o in old}]
            for event in (new[0], new[2]):
                before = event.timestamp + timedelta(microseconds=1)
                await store.prune_events(before=before, session_id=SESSION)
                chain = await store.read_event_chain_head(SESSION)
                assert chain.starts_after_sequence is not None
                await _refused(app, store, chain.starts_after_sequence)
        finally:
            await store.close()

    asyncio.run(asyncio.wait_for(scenario(), 170))
