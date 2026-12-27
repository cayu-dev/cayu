"""A failed run whose worker is lost before its workspace finalization begins.

Its files are copied back and its environment is let go by whoever finds the failure.
"""

from __future__ import annotations

import asyncio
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
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import EventQuery, SessionExecutionConfig
from cayu.storage import SQLiteSessionStore
from cayu.workspaces import LocalWorkspace

SESSION = "failed-run"
MARKER = "pending_completion_finalization"
POINTS = ["interaction.failed", "turn.completed", "environment.binding.finalize_started"]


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
        binding=(_NoReattach if kind == "no_reattach" else SyncBinding)(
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
        event_sinks=[sink],
        enable_logging=False,
        session_execution=SessionExecutionConfig(lease_seconds=2, heartbeat_interval_seconds=0.3),
    )
    app.register_provider(ScriptedModelProvider(batches, name="fixture"), default=True)
    app.register_agent(AgentSpec(name="agent", model="fixture"), tools=[_Mutate()])
    if kind in ("factory", "no_metadata"):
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
    request = RunRequest(
        agent_name="agent", session_id=SESSION, messages=[Message.text("user", "write once")]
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
@pytest.mark.parametrize("kind", ["no_reattach", "no_metadata"])
@pytest.mark.parametrize("point", POINTS)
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
        await app.session_store.close()

    asyncio.run(recover())
    assert (tmp_path / "source" / "result.txt").read_bytes() == b"original"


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
        await app.session_store.close()

    asyncio.run(recover())
    assert (tmp_path / "source" / "result.txt").read_bytes() == b"made by the run"


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX SIGKILL")
@pytest.mark.parametrize("kind", ["static", "factory"])
@pytest.mark.parametrize("point", POINTS)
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


@pytest.mark.parametrize("kind", ["static", "factory", "no_reattach", "no_metadata"])
@pytest.mark.parametrize("point", POINTS)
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
