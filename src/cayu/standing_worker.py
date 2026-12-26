"""Serve independent standing inboxes and, optionally, the application's wake queue."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import TYPE_CHECKING
from uuid import uuid4

from cayu.standing import StandingAgent
from cayu.tasks.cloud_worker_exits import worker_id_for_run, worker_run_reference
from cayu.tasks.queries import TaskQuery
from cayu.tasks.session_wakes import SESSION_WAKE_TASK_TYPE
from cayu.tasks.until_idle import worker_until_idle_requested
from cayu.tasks.worker import TaskHandler, run_task_worker

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.tasks.records import Task

__all__ = ["run_standing_worker"]


async def _unexpected_task(app: CayuApp, task: Task, worker_id: str) -> None:
    # The native worker handles every wake before consulting its application handler.
    raise RuntimeError("Unexpected task in the session wake queue.")


def _queues(
    app: CayuApp, agents: Iterable[StandingAgent], session_wakes: bool
) -> list[tuple[TaskQuery, TaskHandler]]:
    queues: list[tuple[TaskQuery, TaskHandler]] = []
    names = {SESSION_WAKE_TASK_TYPE}
    for agent in agents:
        if not isinstance(agent, StandingAgent):
            raise TypeError("Expected registered standing agents.")
        name = agent.task_type.name
        if name in names:
            raise ValueError("Standing queues must be distinct from each other and session wakes.")
        names.add(name)
        # Snapshot before any worker starts. The registration's nested models are mutable.
        query = TaskQuery._standing(name)
        if (
            agent.query != query
            or agent.task_type.agent_name != agent.agent_name
            or app.get_task_type(name) != agent.task_type
        ):
            raise ValueError("Standing queue does not match its registration.")
        queues.append((query, agent.handler))
    if not queues:
        raise ValueError("Provide at least one registered standing agent.")
    if session_wakes:
        queues.append((TaskQuery(type=SESSION_WAKE_TASK_TYPE), _unexpected_task))
    return queues


async def run_standing_worker(
    app: CayuApp,
    agents: Iterable[StandingAgent],
    *,
    stop: asyncio.Event,
    session_wakes: bool = False,
    reconcile_abandoned_after_s: float | None = None,
) -> int:
    """Serve registrations created on this app until stopped. Return total tasks handled.

    Each inbox gets its own native worker and readiness order. Set session_wakes
    to serve the whole application's sleep_until queue in a separate worker
    with one shared handler slot per supplied inbox. Slots are not reserved
    for individual agents.
    Use dedicated stores for the application. Pass reconcile_abandoned_after_s
    only for an exclusive worker whose predecessor is known to have stopped.
    This enables bounded restart of restartable tasks after lease expiry.
    Normal Cloud worker-exit settlement and project worker options still apply.
    """
    if worker_until_idle_requested():
        raise ValueError("Standing workers run continuously. Omit --until-idle.")
    if not isinstance(stop, asyncio.Event) or type(session_wakes) is not bool:
        raise TypeError("Expected an asyncio.Event for stop and a bool for session_wakes.")
    store = app.task_store
    if store is None or app.task_step_store is None:
        raise ValueError("Standing workers require task and task step stores.")
    queues = _queues(app, agents, session_wakes)
    if stop.is_set():
        return 0

    # Resolve once before launching siblings so every queue names the same hosted run.
    reference = await worker_run_reference()
    async with asyncio.TaskGroup() as group:
        workers = [
            group.create_task(
                run_task_worker(
                    app,
                    store,
                    handler,
                    worker_id=worker_id_for_run(f"standing-{uuid4().hex}", reference),
                    query=query,
                    # A wake runs the resumed turn. Allow one such turn per validated
                    # inbox, excluding the shared wake queue itself from the count.
                    concurrency=len(queues) - 1 if query.type == SESSION_WAKE_TASK_TYPE else 1,
                    stop=stop,
                    # Standing turns and wakes are unattached. The native interrupted
                    # handoff scan would also take responsibility for unrelated tasks.
                    recover_interrupted_handoffs=False,
                    reconcile_abandoned_after_s=reconcile_abandoned_after_s,
                    restart_abandoned=True if reconcile_abandoned_after_s is not None else None,
                )
            )
            for query, handler in queues
        ]
        # TaskGroup alone treats a cancelled child as a normal exit. Do not leave
        # the rest of a team serving indefinitely with a missing inbox.
        done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
        if any(worker.cancelled() for worker in done):
            raise asyncio.CancelledError
    return sum(worker.result() for worker in workers)
