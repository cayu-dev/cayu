"""Two workers that share a store and a workspace, for copy-backs that arrive late."""

import asyncio
import contextlib
import sys
from pathlib import Path

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryResult,
    EnvironmentSpec,
    SyncBinding,
)
from cayu.environments.bindings import SyncBindingStagingCapacity
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.checkpoints import UNSAVED_BIND_CHECKPOINT_KEY
from cayu.sessions.execution import SessionExecutionConfig
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.workspaces import LocalWorkspace, RunnerWorkspace

MARKER = "pending_completion_finalization"


def open_store(location):
    if location.endswith(".sqlite"):
        return SQLiteSessionStore(location)
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    return PostgresSessionStore(location, schema_mode=SchemaMode.MIGRATE)


async def forget_the_bind(store, session_id):
    """Leave the session as a release does that doesn't record its binds."""

    def forget(_session, checkpoint):
        assert UNSAVED_BIND_CHECKPOINT_KEY in checkpoint
        return {k: v for k, v in checkpoint.items() if k != UNSAVED_BIND_CHECKPOINT_KEY}

    await store.transform_checkpoint(session_id, forget)


class Gate:
    def __init__(self):
        self.reached = asyncio.Event()
        self.opened = asyncio.Event()

    async def __call__(self):
        self.reached.set()
        await self.opened.wait()


class Worker:
    """One application with its own store connection and its own staging capacity."""

    tasks = None
    policy = "overwrite"
    # "static", "factory" (each turn gets a new one) or "reattached" (each turn reconnects).
    kind = "static"

    def __init__(self, location, root, session_id):
        self.source, self.target = Path(root) / "source", Path(root) / "target"
        self.session_id = session_id
        self.store = open_store(location)
        self.capacity = SyncBindingStagingCapacity(max_concurrency=1)
        self.transfer = None
        self.app = CayuApp(
            session_store=self.store,
            task_store=self.tasks,
            enable_logging=False,
            session_execution=SessionExecutionConfig(
                heartbeat_interval_seconds=0.3, lease_seconds=1.5
            ),
        )
        answer = [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]
        self.app.register_provider(ScriptedModelProvider([answer] * 3), default=True)
        self.app.register_agent(AgentSpec(name="assistant", model="fake-model"))
        self.identity = ExecutionProfileBehaviorIdentity(
            name="sync", behavior_version="1", implementation_version="1"
        )
        self.register_sandbox()
        self.app.register_environment(Environment(EnvironmentSpec(name="plain")))

    def register_sandbox(self):
        target = LocalWorkspace(self.target, workspace_id="target")
        options = {}
        if self.policy == "writes_win":
            # It compares files, which takes a sandbox that can run a command.
            target = RunnerWorkspace(LocalRunner(self.target), cwd=None, workspace_id="target")
            options = {"copy_back_scope": "changed", "max_total_bytes": 4096}
        environment = Environment(
            EnvironmentSpec(name="sync", execution_profile_identity=self.identity),
            workspace=LocalWorkspace(self.source, workspace_id="source"),
            binding=SyncBinding(
                target_workspace=target,
                staging_capacity=self.capacity,
                source_conflict_policy=self.policy,
                **options,
            ),
        )
        if self.kind == "static":
            self.app.register_environment(environment, default=True)
            return
        stored = {"target": "target"} if self.kind == "reattached" else {}

        class Factory(EnvironmentFactory):
            execution_profile_identity = self.identity

            async def create(self, request):
                return EnvironmentFactoryResult(environment=environment, reconnect_metadata=stored)

        self.app.register_environment_factory(environment.spec, Factory(), default=True)

    async def write(self, name, text):
        """Leave a file in the sandbox, as a tool of the turn would."""

        (self.target / name).write_text(text)

    @property
    def lifecycle(self):
        return self.app._environment_lifecycle

    async def run(self, *, while_model_runs=None, task_id=None, hold=(None, None)):
        """Run the first turn. ``hold`` is an event type and the gate to wait at then."""

        request = RunRequest(
            agent_name="assistant",
            session_id=self.session_id,
            messages=[Message.text("user", "answer")],
            task_id=task_id,
        )
        async with contextlib.aclosing(self.app.run(request)) as stream:
            async for event in stream:
                if event.type is hold[0]:
                    await hold[1]()
                if event.type is EventType.MODEL_STARTED:
                    await self.write("answer.txt", "saved answer")
                    if while_model_runs is not None:
                        await while_model_runs()

    async def resume(self, *, writes="next turn", while_model_runs=None, hold=(None, None)):
        """Run the session's next turn, which leaves ``writes`` in ``next.txt``.

        ``hold`` is an event type and the gate to wait at when it comes.
        """

        request = ResumeRequest(
            session_id=self.session_id, messages=[Message.text("user", "go on")]
        )
        events = []
        async with contextlib.aclosing(self.app.resume(request)) as stream:
            async for event in stream:
                events.append(event)
                if event.type is hold[0]:
                    await hold[1]()
                if event.type is EventType.MODEL_STARTED:
                    await self.write("next.txt", writes)
                    if while_model_runs is not None:
                        await while_model_runs()
        return events

    async def interrupt_with_copy_back_owed(self, *, task_id=None):
        """Interrupt a run whose copy-back waits, so that this worker keeps owing it."""

        async def fill_staging():
            self.transfer = await self.capacity._acquire_transfer()

        owner = asyncio.create_task(self.run(while_model_runs=fill_staging, task_id=task_id))
        while self.capacity.snapshot().waiting_transfers != 1:
            assert not owner.done(), owner
            await asyncio.sleep(0.01)
        request = InterruptSessionRequest(session_id=self.session_id, reason="stop")
        async for _ in self.app.interrupt_session(request):
            pass
        await asyncio.gather(owner, return_exceptions=True)
        assert (await self.store.load_checkpoint(self.session_id))[MARKER]["outcome"] == (
            "completed"
        )

    def let_copy_go(self):
        self.transfer.release()
        self.transfer = None

    async def lose_lease(self):
        async def unreachable(*_args, **_kwargs):
            raise RuntimeError("store unreachable")

        self.store._renew_session_execution = unreachable

    async def close(self):
        if self.transfer is not None:
            self.let_copy_go()
        outcome = await self.app.aclose(timeout_s=5)
        await self.store.close()
        return outcome


async def _late_worker(location, root, session_id):
    worker = Worker(location, root, session_id)
    await worker.interrupt_with_copy_back_owed()
    print("owed", flush=True)
    await asyncio.to_thread(sys.stdin.readline)
    worker.let_copy_go()
    drained = await worker.app.drain_environment_cleanups(timeout_s=30)
    print("drained" if drained else "kept", flush=True)
    await worker.close()


if __name__ == "__main__":
    asyncio.run(_late_worker(*sys.argv[1:]))
