"""A failed run whose worker is lost before its workspace finalization begins.

Its files are copied back and its environment is let go by whoever finds the failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryResult,
    EnvironmentSpec,
    SyncBinding,
)
from cayu.evals import ScriptedModelProvider
from cayu.observability.events import EventSink
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity, _sandbox_discard
from cayu.runtime._failed_session_debts import FAILED_SESSION_RULES
from cayu.runtime._session_outcome_publication import SessionOutcomePublication
from cayu.sessions import (
    EventQuery,
    InterruptSessionRequest,
    SessionExecutionConfig,
    SessionQuery,
    SessionStatus,
)
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import TaskCreate, TaskStatus
from cayu.workspaces import LocalWorkspace

SESSION = "failed-run"
MARKER = "pending_completion_finalization"
POINTS = ["interaction.failed", "turn.completed", "environment.binding.finalize_started"]
# A linked task's failure is decided first, and its session fails after its finalization.
LINKED_POINTS = ["task.failed", *POINTS[1:]]
CASES = [
    *((kind, point) for kind in ("static", "factory") for point in POINTS),
    *(("linked", point) for point in LINKED_POINTS),
]
NOT_REATTACHED = [
    *((kind, point) for kind in ("no_reattach", "no_metadata") for point in POINTS),
    *(("linked_no_reattach", point) for point in LINKED_POINTS),
]


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests:failed-run:{name}", behavior_version="1", implementation_version="1"
    )


class _Mutate(Tool):
    spec = ToolSpec(
        name="mutate",
        input_schema={"type": "object", "properties": {}},
        execution_profile_identity=_identity("mutate"),
    )

    async def run(self, ctx, args):
        await ctx.workspace.write_bytes("result.txt", b"made by the run")
        return ToolResult(content="written")


class _At(EventSink):
    def __init__(self, point: str | None, act) -> None:
        self.point, self.act = point, act

    async def emit(self, event) -> None:
        if self.point and self.point in (event.type, event.payload.get("outcome")):
            await self.act()


async def _die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


class _NoReattach(SyncBinding):
    """Like the brokered sandbox's binding: only the process that bound it can finish it."""

    async def _recover_completion_finalization(self, *args, **kwargs):
        raise RuntimeError("can't be reattached")

    def _recovers_completion_finalization(self, bound) -> bool:
        return False


def _app(root: Path, kind: str, sink: _At, batches: list) -> CayuApp:
    environment = Environment(
        EnvironmentSpec(name="coding", execution_profile_identity=_identity("coding")),
        workspace=LocalWorkspace(root / "source", workspace_id="source"),
        binding=(_NoReattach if kind.endswith("no_reattach") else SyncBinding)(
            target_workspace=LocalWorkspace(root / "target", workspace_id="target"),
            sync_back="always",
            source_conflict_policy="require_revision",
            max_file_bytes=1024,
            max_total_bytes=4096,
        ),
    )

    class Factory(EnvironmentFactory):
        execution_profile_identity = _identity("factory")

        async def create(self, request):
            stored = {} if kind == "no_metadata" else {"target": "target"}
            return EnvironmentFactoryResult(environment=environment, reconnect_metadata=stored)

    app = CayuApp(
        session_store=SQLiteSessionStore(root / "sessions.db"),
        task_store=SQLiteTaskStore(root / "tasks.db") if kind.startswith("linked") else None,
        event_sinks=[sink],
        enable_logging=False,
        session_execution=SessionExecutionConfig(lease_seconds=2, heartbeat_interval_seconds=0.3),
    )
    app.register_provider(ScriptedModelProvider(batches, name="fixture"), default=True)
    app.register_agent(AgentSpec(name="agent", model="fixture"), tools=[_Mutate()])
    if kind in ("factory", "no_metadata", "linked"):
        app.register_environment_factory(environment.spec, Factory(), default=True)
    else:
        app.register_environment(environment, default=True)
    return app


async def _run(root: Path, kind: str, sink: _At) -> CayuApp:
    for name in ("source", "target"):
        (root / name).mkdir()
    (root / "source" / "result.txt").write_bytes(b"original")
    batches = [
        [
            ModelStreamEvent.tool_call(id="write", name="mutate", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ],
        [
            ModelStreamEvent.error("deliberate provider failure"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ],
    ]
    app = _app(root, kind, sink, batches)
    if kind.startswith("linked"):
        await app.create_task(TaskCreate(task_id="task", type="work"))
    request = RunRequest(
        agent_name="agent",
        session_id=SESSION,
        task_id="task" if kind.startswith("linked") else None,
        messages=[Message.text("user", "write once")],
    )
    async for _ in app.run(request):
        pass
    return app


async def _settled(app: CayuApp) -> None:
    session = await app.session_store.load(SESSION)
    assert session is not None and session.status.value == "failed"
    assert MARKER not in (await app.session_store.load_checkpoint(SESSION) or {})
    ends = await app.session_store.query_events(
        EventQuery(session_id=SESSION, event_types=(EventType.SESSION_FAILED,))
    )
    assert len(ends) == 1
    # A missing record of a copy-back doesn't show that the files are lost.
    assert "workspace_output_committed" not in ends[0].event.payload
    if app.task_store is not None:
        assert (await app.task_store.load_task("task")).status is TaskStatus.FAILED


async def _said_to_be_lost(app: CayuApp) -> int:
    said = await app.session_store.query_events(
        EventQuery(session_id=SESSION, event_types=(EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,))
    )
    return sum("may be lost" in record.event.payload["error"] for record in said)


def _lose(root: Path, kind: str, point: str) -> None:
    script = (
        "import asyncio,sys; from pathlib import Path; "
        "from tests.faults.test_failed_run_workspace_loss import _At,_die,_run; "
        "asyncio.run(_run(Path(sys.argv[1]),sys.argv[2],_At(sys.argv[3],_die)))"
    )
    lost = subprocess.run(
        [sys.executable, "-c", script, str(root), kind, point],
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert lost.returncode == -signal.SIGKILL, lost.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX SIGKILL")
@pytest.mark.parametrize(("kind", "point"), NOT_REATTACHED)
def test_a_lost_failed_run_ends_when_nothing_can_reattach(tmp_path, kind, point) -> None:
    if kind == "no_metadata" and point == POINTS[2]:
        pytest.skip("A finalization that began leaves its marker to the factory.")
    _lose(tmp_path, kind, point)

    async def recover() -> None:
        app = _app(tmp_path, kind, _At(None, _die), [])
        assert MARKER not in (await app.session_store.load_checkpoint(SESSION) or {})
        await asyncio.sleep(2.2)  # The lost worker's lease.
        for _ in range(2):
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            await _settled(app)
        # The history says it once, for whoever reads it.
        assert await _said_to_be_lost(app) == 1
        await app.session_store.close()

    asyncio.run(recover())
    assert (tmp_path / "source" / "result.txt").read_bytes() == b"original"


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX SIGKILL")
def test_a_later_sweep_says_what_a_lost_recovery_could_not(tmp_path, monkeypatch) -> None:
    kind, point = NOT_REATTACHED[0]
    _lose(tmp_path, kind, point)

    async def lost(*_):
        raise RuntimeError("lost before it said so")

    async def recover() -> None:
        app = _app(tmp_path, kind, _At(None, _die), [])
        await asyncio.sleep(2.2)
        with monkeypatch.context() as patch, contextlib.suppress(RuntimeError):
            patch.setattr(_sandbox_discard, "with_files_out_of_reach", lost)
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        await _settled(app)
        assert await _said_to_be_lost(app) == 0

        [said] = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert "may be lost" in said.message
        assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        assert await _said_to_be_lost(app) == 1
        # Nothing is left to look at.
        page = await app.session_store._look_at_failed_sessions(
            SessionQuery(status=SessionStatus.FAILED), rules=FAILED_SESSION_RULES
        )
        assert page is not None and not page.sessions
        await app.session_store.close()

    asyncio.run(recover())


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX SIGKILL")
@pytest.mark.parametrize("kind", ["no_reattach", "no_metadata"])
@pytest.mark.parametrize("point", ["released", "environment.binding.finalize_completed"])
def test_a_run_lost_after_its_copy_back_ends_once(tmp_path, kind, point) -> None:
    _lose(tmp_path, kind, point)

    async def recover() -> None:
        app = _app(tmp_path, kind, _At(None, _die), [])
        await asyncio.sleep(2.2)
        for _ in range(2):
            await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            await _settled(app)
        assert await _said_to_be_lost(app) == 0
        await app.session_store.close()

    asyncio.run(recover())
    assert (tmp_path / "source" / "result.txt").read_bytes() == b"made by the run"


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX SIGKILL")
@pytest.mark.parametrize(("kind", "point"), CASES)
def test_the_sweep_copies_back_what_a_lost_failed_run_made(tmp_path, kind, point) -> None:
    _lose(tmp_path, kind, point)
    saved = tmp_path / "source" / "result.txt"
    assert saved.read_bytes() == b"original"

    async def recover() -> None:
        app = _app(tmp_path, kind, _At(None, _die), [])
        checkpoint = await app.session_store.load_checkpoint(SESSION)
        assert checkpoint is not None and checkpoint[MARKER]["outcome"] == "failed"
        await asyncio.sleep(2.2)  # The lost worker's lease.
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert saved.read_bytes() == b"made by the run"
        await _settled(app)
        # A later change to the source stays.
        saved.write_bytes(b"changed since")
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert saved.read_bytes() == b"changed since"
        await app.session_store.close()

    asyncio.run(recover())


@pytest.mark.parametrize(("kind", "point"), [*CASES, *NOT_REATTACHED])
def test_a_cancelled_failed_run_leaves_nothing_owed(tmp_path, kind, point) -> None:
    async def scenario() -> None:
        reached = asyncio.Event()

        async def wait() -> None:
            reached.set()
            await asyncio.Event().wait()

        running = asyncio.create_task(_run(tmp_path, kind, _At(point, wait)))
        await asyncio.wait_for(reached.wait(), 30)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(scenario())

    async def look() -> None:
        app = _app(tmp_path, kind, _At(None, _die), [])
        await asyncio.sleep(2.2)
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert (tmp_path / "source" / "result.txt").read_bytes() == b"made by the run"
        await _settled(app)
        await app.session_store.close()

    asyncio.run(look())


@pytest.mark.parametrize("kind", ["linked", "linked_no_reattach"])
@pytest.mark.parametrize("winner", ["interrupt", "failure"])
def test_a_linked_failure_and_a_remote_interrupt_leave_nothing_owed(
    tmp_path, monkeypatch, kind, winner
) -> None:
    claim = SessionOutcomePublication.claim_invocation_terminal_decision
    seen: dict[str, object] = {}

    async def interrupt(app: CayuApp) -> None:
        async for _ in app.interrupt_session(InterruptSessionRequest(session_id=SESSION)):
            pass

    async def claim_in_the_race(self, **given) -> None:
        peer = _app(tmp_path, kind, _At(None, _die), [])
        assert (given["finalization_marker"] is None) == (kind == "linked_no_reattach")
        if winner == "failure":
            await claim(self, **given)
            with pytest.raises((RuntimeError, TimeoutError), match="terminal|fenc|finalizing"):
                await interrupt(peer)
        else:
            seen["interrupt"] = asyncio.create_task(interrupt(peer))
            async with asyncio.timeout(30):
                while (
                    await peer.session_store.load(SESSION)
                ).status is not SessionStatus.INTERRUPTING:
                    await asyncio.sleep(0.02)
        try:
            if winner == "interrupt":
                await claim(self, **given)
        finally:
            seen["checkpoint"] = await peer.session_store.load_checkpoint(SESSION) or {}

    monkeypatch.setattr(
        SessionOutcomePublication, "claim_invocation_terminal_decision", claim_in_the_race
    )

    async def scenario() -> None:
        await asyncio.gather(
            _run(tmp_path, kind, _At(None, _die)), return_exceptions=winner == "interrupt"
        )
        if winner == "interrupt":
            await asyncio.wait_for(seen["interrupt"], 30)
        app = _app(tmp_path, kind, _At(None, _die), [])
        owed = winner == "failure" and kind == "linked"
        assert (MARKER in seen["checkpoint"]) == owed
        if winner == "failure":
            await _settled(app)
        else:
            assert (await app.session_store.load(SESSION)).status is SessionStatus.INTERRUPTED
            assert MARKER not in (await app.session_store.load_checkpoint(SESSION) or {})
            ends = await app.session_store.query_events(
                EventQuery(
                    session_id=SESSION,
                    event_types=(EventType.SESSION_FAILED, EventType.SESSION_INTERRUPTED),
                )
            )
            assert [end.event.type for end in ends] == [EventType.SESSION_INTERRUPTED]
        assert (tmp_path / "source" / "result.txt").read_bytes() == b"made by the run"

    asyncio.run(scenario())
