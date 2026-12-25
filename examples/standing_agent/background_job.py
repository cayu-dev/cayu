"""Run a fixed, deliberately failing check. Use a private directory and one process at a time.

On Linux with process-tree containment, run this file with the directory as its argument.
Rerun after lease expiry or a deferred turn. Acceptance only queues the result.
Inspect failed turns or missing proof. Replaying an elected turn only checks evidence.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

from cayu import AgentSpec, CayuApp
from cayu.providers import DEMO_MODEL, DemoModelProvider, ModelStreamEvent
from cayu.runtime import (
    LocalExecutionAttemptAuthority,
    LocalExecutionAttemptCoordinator,
    LocalExecutionAttemptLimits,
    LocalExecutionAttemptQuiescence,
    LocalExecutionAttemptRecord,
    LocalExecutionAttemptRequest,
    LocalExecutionEffectPolicy,
)
from cayu.sessions import Session
from cayu.standing import StandingScope, register_standing_agent
from cayu.storage import SQLiteSessionStore, SQLiteTaskStepStore, SQLiteTaskStore
from cayu.tasks import (
    Task,
    TaskStatus,
    TaskSteps,
    current_task_cancellation,
    run_task_worker_until_idle,
)
from cayu.tools.background import BackgroundEvent, BackgroundResult, background_tool
from cayu.tools.reminders import ReminderDestination

THREAD = "checks"
AGENT = "developer"


class JobStore(SQLiteTaskStore):
    # Claiming, reclamation and verified-work mutations use unchanged SQLite methods.
    verified_work_mutations_are_cancellation_quiescent = True

    def __init__(self, database: Path, steps: SQLiteTaskStepStore):
        super().__init__(database)
        self.steps = steps

    async def prepare_local_execution_attempt(
        self, authority: LocalExecutionAttemptAuthority
    ) -> LocalExecutionAttemptRecord:
        # A heartbeat can change the attempt ID during preparation. Remember the
        # actual ID before returning control to the coordinator for launch.
        record = await super().prepare_local_execution_attempt(authority)
        key = {"attempt": authority.attempt_id, "digest": authority.request_sha256}
        saved = await TaskSteps(self.steps, authority.task_id).save("local-check", key)
        if saved.result != key:
            raise RuntimeError("Job already bound to a different attempt")
        return record

    async def outcome(self, task: Task) -> BackgroundResult | None:
        steps = TaskSteps(self.steps, task.id)
        if task.status in (TaskStatus.CANCELLED, TaskStatus.FAILED):
            # The single writer retains every step. Close an unused launch slot
            # against late preparation, or preserve the winning attempt and its receipt.
            stopped = {f"{task.status.value}_before_launch": True}
            saved = await steps.save("local-check", stopped)
            if saved.result == stopped:
                return BackgroundResult(task.status.value)
        else:
            saved = await steps.load("local-check")
        if saved is None:
            return None
        record = await self.load_local_execution_attempt(saved.result["attempt"])
        if record is None:
            return None
        authority = record.authority
        if (
            authority.task_id != task.id
            or authority.task_created_at != task.created_at
            or authority.effect_lineage_id != task.id
            or authority.request_sha256 != saved.result["digest"]
        ):
            raise RuntimeError("Attempt belongs to a different job")
        receipt = record.receipt
        if receipt is None:
            return None
        if receipt.quiescence == LocalExecutionAttemptQuiescence.NOT_DISPATCHED:
            if (
                task.status == TaskStatus.CANCELLED
                or receipt.terminal_reason == "cancelled_before_dispatch"
            ):
                return BackgroundResult("cancelled")
            return BackgroundResult("failed")
        if receipt.quiescence != LocalExecutionAttemptQuiescence.QUIESCENT:
            return None
        if receipt.terminal_reason == "root_exit" and receipt.exit_code is not None:
            return BackgroundResult("exited", exit_code=receipt.exit_code)
        if receipt.terminal_reason == "deadline":
            return BackgroundResult("timed_out")
        if receipt.terminal_reason == "owner_gone":
            return BackgroundResult("failed")
        if receipt.terminal_reason == "cancelled":
            return BackgroundResult("cancelled")
        return None


async def run(state: Path) -> None:
    state.mkdir(mode=0o700, exist_ok=True)
    if state.stat().st_mode & 0o077:
        raise PermissionError("Use a private state directory")
    database = state / "jobs.db"
    sessions = SQLiteSessionStore(database)
    steps = SQLiteTaskStepStore(database)
    tasks = JobStore(database, steps)
    owner = LocalExecutionAttemptCoordinator(tasks, state_dir=state / "attempts")
    worker = str(uuid4())
    async with CayuApp(
        session_store=sessions,
        task_store=tasks,
        task_step_store=steps,
        owned_resources=(sessions, steps, tasks),
        enable_logging=False,
    ) as app:
        scope = StandingScope(
            f"{database.as_uri()}/tasks", f"{database.as_uri()}/sessions", "local", THREAD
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

        async def authorize(session: Session, command: str) -> bool:
            await resolve(session)
            return command == "test"

        async def execute(task: Task, worker_id: str) -> BackgroundResult:
            stop = current_task_cancellation()
            if stop is None or stop.requested or task.input["command"] != "test":
                raise PermissionError("No active check authorized")
            request = LocalExecutionAttemptRequest(
                effect_lineage_id=task.id,
                argv=(sys.executable, "-I", "-S", "-B", "-c", "raise SystemExit(7)"),
                inherit_env=False,
                effect_policy=LocalExecutionEffectPolicy.LOCAL_ONLY,
                # The check only starts Python. Allow one supervisor startup budget.
                limits=LocalExecutionAttemptLimits(
                    deadline_seconds=LocalExecutionAttemptLimits().startup_timeout_seconds,
                    max_output_bytes=0,
                ),
            )

            # TaskGroup needs a coroutine. The decorated run method promises only Awaitable.
            async def run_check() -> None:
                await owner.run(app=app, task=task, worker_id=worker_id, request=request)

            async with asyncio.TaskGroup() as group:
                job = group.create_task(run_check())
                cancellation = group.create_task(stop.wait())
                await asyncio.wait({job, cancellation}, return_when=asyncio.FIRST_COMPLETED)
                if stop.requested:
                    job.cancel()
                cancellation.cancel()
            result = await tasks.outcome(task)
            if result is None:
                raise RuntimeError("Check needs reconciliation")
            return result

        async def enqueue(event: BackgroundEvent) -> str:
            # This single writer never replaces the session during acceptance.
            current = await sessions.load(event.session_id)
            if (
                current is None
                or current.instance_id != event.session_instance_id
                or current.agent_name != event.agent_name
                or await resolve(current) != event.destination
            ):
                raise PermissionError("Conversation changed")
            await agent.enqueue(app, thread_key=THREAD, event_id=event.event_id, text=event.text)
            return event.event_id

        tool = background_tool(
            app,
            namespace=f"{database.as_uri()}/local/{AGENT}/{THREAD}/check-v1",
            resolve=resolve,
            authorize=authorize,
            execute=execute,
            reconcile=tasks.outcome,
            enqueue=enqueue,
        )
        provider = DemoModelProvider(
            [
                ModelStreamEvent.tool_call(name="background", arguments={"command": "test"}),
                "Check queued.",
                "Received the check result.",
            ]
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name=AGENT, model=DEMO_MODEL), tools=[tool])
        agent = register_standing_agent(app, AGENT, scope=scope, defer_seconds=1)

        async def turn() -> None:
            await run_task_worker_until_idle(
                app,
                tasks,
                agent.handler,
                worker_id=worker,
                query=agent.query,
                reconcile_abandoned_after_s=0,
                restart_abandoned=True,
                max_tasks=1,
            )

        await owner.recover(worker_id=worker)
        opening = await agent.enqueue(
            app, thread_key=THREAD, event_id="start", text="Run the check."
        )
        if opening.status != TaskStatus.COMPLETED:
            await turn()
        jobs = await tasks.list_tasks(tool.query)
        if len(jobs) > 1:
            raise RuntimeError("Unexpected extra jobs. Inspect the private state directory.")
        job = None
        if jobs:
            # Settle abandoned jobs without restarting the command.
            await run_task_worker_until_idle(
                app,
                tasks,
                tool.handle_task,
                worker_id=worker,
                query=tool.query,
                reconcile_abandoned_after_s=0,
                max_tasks=1,
            )
            job = await tasks.load_task(jobs[0].id)
            if job is None:
                raise RuntimeError("The submitted job disappeared")
            delivery = await tool.deliver(job.id)
            if delivery == "accepted":
                await turn()
        else:
            current = await tasks.load_task(opening.id)
            waiting = current and current.status in (TaskStatus.PENDING, TaskStatus.CLAIMED)
            delivery = "waiting_for_job" if waiting else "missing_job"
        turns = await tasks.list_tasks(agent.query)
        print(
            json.dumps(
                {
                    "job_id": job.id if job else None,
                    "status": job.status if job else None,
                    "delivery": delivery,
                    "turns": {
                        t.input["event_id"]: {
                            "text": t.input["text"],
                            "status": t.status,
                            "proof": t.result,
                        }
                        for t in turns
                    },
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    asyncio.run(run(parser.parse_args().state.resolve()))
