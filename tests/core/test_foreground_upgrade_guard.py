"""Orphan reconciliation may settle an older build's invocation, not dispatch under it."""

import asyncio
import sys

from tests.core.test_foreground_child_restart import _RestartRecordingTool
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_tool_approval_profile_adoption import _use_cayu

from cayu import AgentSpec, CayuApp, EventType
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._runtime_upgrade import invocation_runtime_changed
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool


def test_sweep_after_runtime_upgrade_never_dispatches_post_approval_model(tmp_path, monkeypatch):
    async def scenario():
        db = tmp_path / "sessions.sqlite"
        worker = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "tests.core.test_foreground_child_restart",
            str(db),
            "approve",
            "action-close",
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            assert await asyncio.wait_for(worker.stdout.readline(), 60) == b"PAUSED\n"
        finally:
            if worker.returncode is None:
                worker.kill()
            await worker.wait()

        _use_cayu(monkeypatch, "1.2.3")
        store = SQLiteSessionStore(db)
        provider = _Provider(
            [
                [ModelStreamEvent.text_delta("child finished"), ModelStreamEvent.completed()],
                [ModelStreamEvent.text_delta("parent finished"), ModelStreamEvent.completed()],
            ]
        )
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="parent", model="test"),
            tools=[
                SubagentTool(
                    app,
                    agents={"child": SubagentSpec(agent_name="child")},
                    execution_profile_identity=_identity("restart-subagent"),
                ),
            ],
        )
        app.register_agent(
            AgentSpec(name="child", model="test"),
            tools=[_RestartRecordingTool()],
            tool_policy=AlwaysRequireApprovalToolPolicy(tools=["record"]),
        )
        try:
            [child] = (await store.list_sessions(SessionQuery(parent_session_id="parent"))).sessions
            assert child.status is SessionStatus.RUNNING
            assert "foreground_child_post_action_continuation" in await store.load_checkpoint(
                child.id
            )
            assert await invocation_runtime_changed(store, child)
            for _ in range(80):
                if (await store._inspect_session_execution_owner(child.id)).state == "owner_lost":
                    break
                await asyncio.sleep(0.1)
            assert (await store._inspect_session_execution_owner(child.id)).state == "owner_lost"
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            events = await store.load_events(child.id)
            assert not provider.requests, (
                [r.message for r in results],
                [e.type for e in events[-6:]],
            )
            assert sum(e.type is EventType.MODEL_STARTED for e in events) == 1
            assert (await store.load(child.id)).status is SessionStatus.INTERRUPTED
            assert (await store.load("parent")).status is SessionStatus.INTERRUPTED
            assert "foreground_child_post_action_continuation" not in await store.load_checkpoint(
                child.id
            )
        finally:
            await app.aclose()
            await store.close()

    asyncio.run(scenario())
