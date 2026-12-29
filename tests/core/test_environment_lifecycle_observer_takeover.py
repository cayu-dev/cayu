"""Recovery by another application must respect an outstanding final observer."""

import asyncio

import pytest

import cayu.runtime._environment_lifecycle as lifecycle_module
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.sessions.recovery import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.workspaces import LocalWorkspace


@pytest.mark.anyio
async def test_recovery_respects_live_predecessor_observer(tmp_path, monkeypatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    target.mkdir()
    store = InMemorySessionStore()
    session_id = "observer-takeover"
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    monkeypatch.setattr(lifecycle_module, "_FINAL_WORKSPACE_OBSERVATION_TIMEOUT_SECONDS", 0.05)

    def application():
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(ScriptedModelProvider([[ModelStreamEvent.completed()]]), default=True)
        binding = SyncBinding(target_workspace=LocalWorkspace(target, workspace_id="target"))
        app.register_environment(
            Environment(
                EnvironmentSpec(name="sync"),
                workspace=LocalWorkspace(source, workspace_id="source"),
                binding=binding,
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="scripted-model"))
        return app, binding

    first, binding = application()
    second, _ = application()
    observe = binding.observe_revision

    async def slow_observe(bound):
        started.set()
        await release.wait()
        result = await observe(bound)
        finished.set()
        return result

    monkeypatch.setattr(binding, "observe_revision", slow_observe)
    try:
        async for event in first.run(
            RunRequest(
                agent_name="assistant", session_id=session_id, messages=[Message.text("user", "go")]
            )
        ):
            if event.type is EventType.MODEL_STARTED:
                (target / "answer.txt").write_text("answer")
        assert started.is_set() and not finished.is_set()
        assert "pending_completion_finalization" in await store.load_checkpoint(session_id)
        assert not (source / "answer.txt").exists()
        execution = await store._inspect_session_execution_owner(session_id)
        assert execution.state == "executing"
        assert execution.run_epoch == (await store.load(session_id)).run_epoch
        owner = first._environment_lifecycle._active_environment_setups[session_id]
        assert owner.registered_environment.workspace_mutation_fence.has_uncertain_mutations()
        result = await second.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )
        assert not finished.is_set()
        assert not (source / "answer.txt").exists(), (
            "A second application finalized a workspace still behind a mutation fence",
            result.actions,
        )
        assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
        release.set()
        await asyncio.wait_for(finished.wait(), 5)
        fence = owner.registered_environment.workspace_mutation_fence
        async with asyncio.timeout(5):
            while fence.has_uncertain_mutations():
                await asyncio.sleep(0)
        # The first app is idle. Only the second app retries recovery.
        result = await second.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=session_id)
        )
        assert result.actions == (
            IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
        ), result.message
        assert (source / "answer.txt").read_text() == "answer"
    finally:
        release.set()
        await first.drain_environment_cleanups(timeout_s=2)
        await second.drain_environment_cleanups(timeout_s=2)
    assert finished.is_set()
    assert (source / "answer.txt").read_text() == "answer"
    await first.aclose()
    await second.aclose()
