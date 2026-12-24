"""Watch a local status value across invocations. Run with a private state directory."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from cayu import AgentSpec, CayuApp
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.sessions import Session
from cayu.standing import StandingScope, register_standing_agent
from cayu.storage import open_application_stores
from cayu.tasks import TaskStatus, run_task_worker_until_idle
from cayu.tools.monitor import MonitorEvent, monitor_tool
from cayu.tools.reminders import ReminderDestination

THREAD = "build"
AGENT = "observer"
# The example's status protocol is a single line up to 256 UTF-8 bytes.
MAX_BYTES = 256


async def run(state: Path, status: str) -> None:
    state.mkdir(exist_ok=True)
    database = state / "monitor.db"
    stores = open_application_stores(None, sqlite_path=database)
    tasks, sessions = stores.task_store, stores.session_store
    assert tasks is not None
    async with CayuApp(
        session_store=sessions,
        task_store=tasks,
        task_step_store=stores.task_step_store,
        owned_resources=(stores,),
        enable_logging=False,
    ) as app:
        scope = StandingScope(
            task_store_namespace=f"{database.as_uri()}/tasks",
            session_store_namespace=f"{database.as_uri()}/sessions",
            caller_scope="local-operator",
            access_scope=THREAD,
        )

        async def resolve(session: Session) -> ReminderDestination:
            if (
                session.id != agent.session_id(THREAD)
                or session.agent_name != AGENT
                or session.invocation.resource_access is not None
                or session.labels
            ):
                raise PermissionError("Unknown conversation")
            return ReminderDestination(THREAD, scope.caller_scope)

        samples = 0

        async def read(session: Session, command: str) -> str:
            nonlocal samples
            await resolve(session)
            samples += 1
            if command != "build status" or len(status.encode()) > MAX_BYTES:
                raise PermissionError("Only the bounded build status is available")
            return status

        async def enqueue(event: MonitorEvent) -> str:
            # One writer owns this directory. The session cannot be replaced during enqueue.
            current = await sessions.load(event.session_id)
            if (
                current is None
                or current.instance_id != event.session_instance_id
                or await resolve(current) != event.destination
            ):
                raise PermissionError("Conversation changed")
            await agent.enqueue(app, thread_key=THREAD, event_id=event.event_id, text=event.text)
            return event.event_id

        # Demo policy: three observations at the worker's one-second poll cadence.
        tool = monitor_tool(
            app,
            namespace=database.as_uri(),
            resolve=resolve,
            read=read,
            enqueue=enqueue,
            interval_seconds=1,
            timeout_seconds=1,
            max_checks=3,
            max_bytes=MAX_BYTES,
        )
        provider = DemoModelProvider(
            [
                ModelStreamEvent.tool_call(name="monitor", arguments={"command": "build status"}),
                "Monitoring the build.",
                "Received the build update.",
            ]
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name=AGENT, model=DEMO_MODEL), tools=[tool])
        agent = register_standing_agent(app, AGENT, scope=scope, defer_seconds=1)
        if await tasks.load_task(agent.task_id("start")) is None:
            await agent.enqueue(app, thread_key=THREAD, event_id="start", text="Watch the build.")
        else:
            (pending,) = await tasks.list_tasks(tool.query)
            if pending.status == TaskStatus.PENDING and pending.available_at is not None:
                while (remaining := (pending.available_at - datetime.now(UTC)).total_seconds()) > 0:
                    await asyncio.sleep(remaining)
            await run_task_worker_until_idle(
                app, tasks, tool.handle_task, worker_id="reader", query=tool.query, max_tasks=1
            )
        await run_task_worker_until_idle(
            app, tasks, agent.handler, worker_id="conversation", query=agent.query, max_tasks=1
        )
        (monitor,) = await tasks.list_tasks(tool.query)
        turns = await tasks.list_tasks(agent.query)
        if any(t.status != TaskStatus.COMPLETED for t in turns):
            raise RuntimeError("Unfinished standing turn")
        print(
            json.dumps(
                {
                    "provider_turns": provider.turns_played,
                    "samples": samples,
                    "monitor": monitor.id,
                    "status": monitor.status,
                    "result": monitor.result,
                    "turns": {
                        t.input["event_id"]: {"proof": t.result, "text": t.input["text"]}
                        for t in turns
                    },
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("status")
    args = parser.parse_args()
    asyncio.run(run(args.state.resolve(), args.status))
