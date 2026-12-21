"""A renewal that reads the worker's own terminal row is not a lost claim."""

from __future__ import annotations

import asyncio

from tests.core.test_dispatch import _dispatch_request, _SecretFreeDispatchRuntime

from cayu.events import Event, EventType
from cayu.tasks.dispatch import DispatchStatus, TaskStoreDispatcher
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.records import TaskStatus


async def _scenario() -> None:
    renewal_started = asyncio.Event()
    terminal_written = asyncio.Event()
    renewal_answered = asyncio.Event()
    renewal_outcomes: list[str] = []

    class RenewalAfterTerminalStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        async def heartbeat(self, *args, **kwargs):
            if renewal_started.is_set():
                return await super().heartbeat(*args, **kwargs)
            renewal_started.set()
            # This renewal was sent before the terminal write and is answered
            # after it, so the store sees a terminal task.
            await terminal_written.wait()
            try:
                renewed = await super().heartbeat(*args, **kwargs)
            except BaseException as exc:
                renewal_outcomes.append(type(exc).__name__)
                raise
            finally:
                renewal_answered.set()
            renewal_outcomes.append("renewed")
            return renewed

        async def terminalize_task(self, request):
            task = await super().terminalize_task(request)
            terminal_written.set()
            # The answer to the renewal arrives before this write's own.
            await renewal_answered.wait()
            return task

    class CompletesAfterRenewalRuntime(_SecretFreeDispatchRuntime):
        async def dispatch_inline(self, request):
            await renewal_started.wait()
            yield Event(type=EventType.SESSION_COMPLETED, session_id=request.session_id)

    tasks = RenewalAfterTerminalStore()
    dispatcher = TaskStoreDispatcher(tasks)
    runtime = CompletesAfterRenewalRuntime()
    submitted = await dispatcher.submit(runtime, _dispatch_request("renewal-session", "renewal"))
    task_id = submitted.metadata["queue_task_id"]

    handle = await asyncio.wait_for(dispatcher.process_next(runtime, worker_id="owner"), 30)

    assert renewal_outcomes == ["TaskClaimLost"]
    assert handle is not None
    assert not handle.metadata.get("reclaimed")
    assert handle.status is DispatchStatus.COMPLETED
    terminal = await tasks.load_task(task_id)
    assert terminal is not None
    assert terminal.status is TaskStatus.COMPLETED


def test_renewal_answered_after_own_terminal_write_keeps_the_result() -> None:
    asyncio.run(_scenario())
