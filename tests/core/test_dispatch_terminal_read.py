"""A transient post-execution read must not orphan a completed dispatch."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_dispatch import _batch, _build, _dispatch_request

from cayu.events import EventType
from cayu.messages import Message
from cayu.sessions.requests import RunRequest
from cayu.tasks.dispatch import (
    DispatchStatus,
    TaskStoreDispatcher,
    _QueuedDispatchEnvelope,
    _QueuedDispatchSettlementState,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskStatus


def test_terminal_evidence_read_failure_keeps_completed_dispatch_recoverable(monkeypatch):
    async def scenario():
        tasks = InMemoryTaskStore()
        harness = _build([_batch("initial"), _batch("queued result")], task_store=tasks)
        session_id = "terminal-read-failure"
        async for _ in harness.app.run(
            RunRequest(
                session_id=session_id,
                agent_name="assistant",
                messages=[Message.text("user", "initial")],
            )
        ):
            pass
        submitted = await harness.app.dispatch(_dispatch_request(session_id, "queued-read"))
        task_id = submitted.metadata["queue_task_id"]
        lookup = harness.app._queued_dispatch_settlement_state
        reads = 0

        async def fail_post_execution_read(envelope):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise ConnectionError("terminal evidence temporarily unavailable")
            return await lookup(envelope)

        monkeypatch.setattr(
            harness.app, "_queued_dispatch_settlement_state", fail_post_execution_read
        )
        with pytest.raises(ConnectionError, match="terminal evidence temporarily unavailable"):
            await harness.dispatcher.process_next(harness.app, worker_id="first-worker")
        assert reads == 2
        assert len(harness.provider.requests) == 2
        events = await harness.store.load_events(session_id)
        assert events[-1].type is EventType.SESSION_COMPLETED

        # A fresh dispatcher must recover immediately without a lease expiry.
        current = await tasks.load_task(task_id)
        assert current is not None and current.status is TaskStatus.PENDING
        settlement = await lookup(_QueuedDispatchEnvelope.model_validate(current.input["dispatch"]))
        assert settlement.state is _QueuedDispatchSettlementState.TERMINAL_EVIDENCE_DURABLE
        assert settlement.terminal_status is DispatchStatus.COMPLETED
        replacement = TaskStoreDispatcher(tasks)
        await replacement.process_next(harness.app, worker_id="replacement")
        terminal = await tasks.load_task(task_id)
        assert terminal is not None
        assert terminal.status is TaskStatus.COMPLETED, (
            terminal.status,
            terminal.status_reason,
        )
        assert len(harness.provider.requests) == 2
        await harness.app.aclose()

    asyncio.run(scenario())
