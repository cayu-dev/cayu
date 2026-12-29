"""Two close attempts at the same epoch share the task-store fence."""

import asyncio
import sqlite3
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest, SessionStatus
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.storage import PostgresTaskStore, SQLiteTaskStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore, TaskCreate


@pytest.mark.parametrize(
    ("backend", "outcome"),
    [
        (backend, outcome)
        for backend in ("memory", "sqlite", "postgres")
        for outcome in ("closed", "both failed", "lost claim reply")
    ]
    + [("epoch-only", "conflict")],
)
def test_failed_closer_cannot_unfreeze_another_closers_task_set(
    monkeypatch, backend, outcome, request, tmp_path
):
    async def scenario():
        sessions = InMemorySessionStore()
        sid = str(uuid4())
        if backend == "epoch-only":

            class EpochOnly(InMemoryTaskStore):
                supports_session_retention_plan_release = False

            tasks = EpochOnly()
            guard_error = ValueError
        elif backend == "memory":
            tasks = InMemoryTaskStore()
            guard_error = ValueError
        elif backend == "sqlite":
            tasks = SQLiteTaskStore(tmp_path / "tasks.db")
            guard_error = sqlite3.IntegrityError
        else:
            from psycopg.errors import CheckViolation

            tasks = PostgresTaskStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
            guard_error = CheckViolation
        apps = [
            CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
            for _ in range(2)
        ]
        for app in apps:
            app.register_agent(AgentSpec(name="assistant", model="model"))
        first, second = apps
        try:
            await sessions.create(
                RunRequest(
                    session_id=sid,
                    agent_name="assistant",
                    messages=[Message.text("user", "hello")],
                ),
                identity=SessionIdentity(provider_name="provider", model="model"),
            )
            cleanup_started = asyncio.Event()
            finish_cleanup = asyncio.Event()
            advance = tasks.advance_session_retention_epoch

            async def unavailable(*args, **kwargs):
                assert kwargs.get("to_status") is SessionStatus.FAILED
                assert await tasks.load_session_closure_claim(sid) is not None
                raise OSError("session write unavailable")

            async def delayed_release(*args, **kwargs):
                release = kwargs.get("release_plan_id") or (
                    backend == "epoch-only" and kwargs.get("run_epoch") == 1
                )
                if release and not cleanup_started.is_set():
                    cleanup_started.set()
                    await asyncio.wait_for(finish_cleanup.wait(), 10)
                return await advance(*args, **kwargs)

            monkeypatch.setattr(
                first._runtime_session_store, "transition_status_and_checkpoint", unavailable
            )
            if outcome == "lost claim reply":
                claim = tasks.claim_session_closure

                async def lose_reply(request):
                    await claim(request)
                    raise OSError("lost reply")

                monkeypatch.setattr(tasks, "claim_session_closure", lose_reply)
                with pytest.raises(OSError, match="lost reply"):
                    await first.close_session(sid, reason="Cancelled")
                assert await tasks.load_session_closure_claim(sid) is None
                return
            monkeypatch.setattr(tasks, "advance_session_retention_epoch", delayed_release)
            failed = asyncio.create_task(first.close_session(sid, reason="Cancelled"))
            try:
                await asyncio.wait_for(cleanup_started.wait(), 10)
                if backend == "epoch-only":
                    from cayu.sessions.records import SessionStatusConflict

                    with pytest.raises(SessionStatusConflict):
                        await second.close_session(sid, reason="Cancelled")
                    return
                if outcome == "both failed":
                    monkeypatch.setattr(
                        second._runtime_session_store,
                        "transition_status_and_checkpoint",
                        unavailable,
                    )
                    with pytest.raises(OSError, match="session write unavailable"):
                        await second.close_session(sid, reason="Cancelled")
                else:
                    result = await second.close_session(sid, reason="Cancelled")
                    assert result.status is SessionStatus.FAILED
                assert await tasks.load_session_closure_claim(sid) is not None
            finally:
                finish_cleanup.set()
                with pytest.raises(OSError, match="session write unavailable"):
                    await failed

            if outcome == "both failed":
                assert await tasks.load_session_closure_claim(sid) is None
                await tasks.create_task(TaskCreate(type="late", session_id=sid))
                return
            assert "abandoned_session" in await sessions.load_checkpoint(sid)
            with pytest.raises(guard_error, match="owned by closure"):
                await tasks.create_task(TaskCreate(type="late", session_id=sid))
        finally:
            for app in apps:
                await app.aclose()
            if backend in {"sqlite", "postgres"}:
                await tasks.close()

    asyncio.run(scenario())
