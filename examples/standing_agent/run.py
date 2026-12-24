"""Run 'start' and then 'resume' with the same private state directory."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cayu import AgentSpec, CayuApp
from cayu.connectors.github import Marker, comment_once
from cayu.connectors.github.testing import FakeGitHub
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.sessions import Session
from cayu.standing import StandingAgent, StandingScope, register_standing_agent
from cayu.storage import open_application_stores
from cayu.tasks import (
    Task,
    TaskCreate,
    TaskMisfirePolicy,
    TaskQuery,
    TaskRecurrence,
    TaskSeries,
    TaskStatus,
    complete_managed_task,
    run_task_worker_until_idle,
    series_task_handler,
)
from cayu.tasks.worker import TaskHandler
from cayu.tools.reminders import (
    REMINDER_TASK_TYPE,
    ReminderDestination,
    ReminderEvent,
    reminder_tool,
)
from cayu.webhooks import verify_webhook_signature, webhook_task_id

REPO = "example/widgets"
ISSUE = 7
THREAD = f"{REPO}/issues/{ISSUE}"
AGENT = "triage"
SERIES = "daily-check"
NOTE = "Check whether the issue still needs a reproducer."


async def webhook(
    app: CayuApp, agent: StandingAgent, body: bytes, signature: str, key: bytes
) -> Task:
    if not verify_webhook_signature(key, body, signature):
        raise ValueError("Invalid webhook signature")
    payload = json.loads(body)
    if payload["thread"] != THREAD:
        raise ValueError("Unknown issue")
    return await agent.enqueue(
        app,
        thread_key=THREAD,
        event_id=webhook_task_id("issue-update", payload["delivery"]),
        text=payload["message"],
    )


async def acknowledge(state: Path, marker: Marker) -> dict:
    """Rebuild the remote side from every comment the local fake accepted."""
    journal = state / "comments.jsonl"
    fake = FakeGitHub(login="triage[bot]")
    issue = fake.add_issue(REPO, ISSUE, title="Blank preview")
    if journal.exists():
        for line in journal.read_text().splitlines():
            fake.add_comment(REPO, ISSUE, **json.loads(line))

    previous = len(issue.comments)
    result = await comment_once(
        fake.client(), REPO, ISSUE, "Thanks for the update.", marker, login=fake.login
    )
    if fake.writes():
        with journal.open("a") as stream:
            for comment in issue.comments[previous:]:
                print(json.dumps({"body": comment.body, "author": comment.author}), file=stream)
    if fake.unanswered or result.duplicates or len(issue.comments) != 1:
        raise RuntimeError("Expected exactly one acknowledged comment")
    return {"outcome": result.outcome.value, "writes": len(fake.writes()), "id": result.id}


async def run(phase: str, state: Path) -> None:
    starting = phase == "start"
    if starting:
        state.mkdir(mode=0o700)
    elif not (state / "comments.jsonl").is_file():
        raise ValueError("Run start first")
    database = state / "app.db"
    stores = open_application_stores(None, sqlite_path=database)
    sessions, tasks = stores.session_store, stores.task_store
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
                or session.parent_session_id is not None
                or session.invocation.resource_access is not None
                or session.labels
            ):
                raise ValueError("No authorized thread")
            return ReminderDestination(thread_id=THREAD, scope=scope.caller_scope)

        async def enqueue(event: ReminderEvent) -> str:
            # This single-writer host never replaces a session or changes its routing.
            live = await sessions.load(event.session_id)
            if (
                live is None
                or live.instance_id != event.session_instance_id
                or event.agent_name != live.agent_name
                or event.destination != await resolve(live)
            ):
                raise ValueError("Stale reminder")
            await agent.enqueue(app, thread_key=THREAD, event_id=event.event_id, text=event.note)
            return event.event_id

        reminder = reminder_tool(app, namespace=state.as_uri(), resolve=resolve, enqueue=enqueue)
        # Due immediately. Leave the reminder queue untouched until the next process.
        script = [
            ModelStreamEvent.tool_call(
                name="set_reminder", arguments={"at": datetime.now(UTC).isoformat(), "note": NOTE}
            ),
            "I'll check back about the reproducer.",
        ]
        app.register_provider(DemoModelProvider(script if starting else ()), default=True)
        app.register_agent(AgentSpec(name=AGENT, model=DEMO_MODEL), tools=[reminder])
        # Match the native worker's one-second idle poll interval.
        agent = register_standing_agent(app, AGENT, scope=scope, defer_seconds=1.0)

        async def work(query: TaskQuery, handler: TaskHandler) -> None:
            await run_task_worker_until_idle(
                app, tasks, handler, worker_id=phase, query=query, max_tasks=1
            )

        async def deliver(event: Task) -> dict:
            if event.status != TaskStatus.COMPLETED:
                await work(agent.query, agent.handler)
            done = await tasks.load_task(event.id)
            if done is None or done.status != TaskStatus.COMPLETED or not done.result:
                raise RuntimeError(f"Unfinished event {event.id}: {done and done.status}")
            proof = done.result
            if (
                proof["status"] != "completed"
                or proof["event_id"] != event.input["event_id"]
                or proof["session_id"] != agent.session_id(THREAD)
                or not proof["completion_event_id"]
            ):
                raise RuntimeError("Missing turn evidence")
            return {
                "event_id": proof["event_id"],
                "kind": proof["kind"],
                "session_id": proof["session_id"],
                "session_instance_id": proof["session_instance_id"],
                "completion_event_id": proof["completion_event_id"],
                "text": event.input["text"],
            }

        async def message(event_id: str, text: str) -> dict:
            return await deliver(
                await agent.enqueue(app, thread_key=THREAD, event_id=event_id, text=text)
            )

        async def daily(app: CayuApp, task: Task, worker_id: str) -> None:
            event = await agent.enqueue(
                app, thread_key=THREAD, event_id=task.id, text="Review today's open issue."
            )
            await complete_managed_task(tasks, task, worker_id, {"queued": event.id})

        turns = {}
        if starting:
            turns["first"] = await message("opening", "Track the blank preview and remind me.")
            await tasks.save_task_series(
                TaskSeries(
                    series_id=SERIES,
                    recurrence=TaskRecurrence(
                        start_at=datetime.now(UTC),
                        every_seconds=int(timedelta(days=1).total_seconds()),
                    ),
                    misfire_policy=TaskMisfirePolicy.FIRE_ONCE,
                    task=TaskCreate(type=SERIES, restartable=True),
                )
            )
        else:
            turns["later"] = await message("follow-up", "The preview is blank only on mobile.")

        # The local sender signs the same delivery in both processes.
        body = json.dumps(
            {"delivery": "update-1", "thread": THREAD, "message": "Screenshot attached."}
        ).encode()
        key = secrets.token_bytes(hashlib.sha256().digest_size)
        signature = "sha256=" + hmac.digest(key, body, "sha256").hex()
        update = await webhook(app, agent, body, signature, key)
        turns["webhook"] = await deliver(update)
        comment = await acknowledge(state, Marker(agent.event_key(update.input["event_id"])))

        series = await tasks.load_task_series(SERIES)
        if series is None or not series.next_task_id:
            raise RuntimeError("Missing daily occurrence")
        occurrence = series.next_task_id
        reminder_query = TaskQuery(type=REMINDER_TASK_TYPE)
        (scheduled,) = await tasks.list_tasks(reminder_query)
        if not starting:
            for name, source, query, handler in (
                ("daily", occurrence, TaskQuery(type=SERIES), series_task_handler(tasks, daily)),
                ("reminder", scheduled.id, reminder_query, reminder.handle_task),
            ):
                await work(query, handler)
                completed = await tasks.load_task(source)
                if completed is None or completed.status != TaskStatus.COMPLETED:
                    raise RuntimeError(f"Unfinished {name} task")
                event = await tasks.load_task(agent.task_id(source))
                if event is None:
                    raise RuntimeError(f"Missing {name} event")
                turns[name] = await deliver(event)
            series = await tasks.load_task_series(SERIES)
            if series is None or not series.next_task_id or series.next_task_id == occurrence:
                raise RuntimeError("Daily series did not advance")
        elif scheduled.status != TaskStatus.PENDING:
            raise RuntimeError("Expected a queued reminder")

        print(
            json.dumps(
                {
                    "turns": turns,
                    "comment": comment,
                    "next": series.next_task_id,
                    "reminder": scheduled.id,
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("start", "resume"))
    parser.add_argument("state", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.phase, args.state.resolve()))
