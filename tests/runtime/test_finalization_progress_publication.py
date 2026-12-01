"""Diagnostic progress publication failures after a successful copy-back.

A lost progress write must not replay finalization, and completion evidence survives it.
"""

import asyncio

from tests.core.test_environment_lifecycle import _collect_events, _FakeProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.environments.lifecycle import EnvironmentLifecyclePolicy
from cayu.providers import ModelStreamEvent
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.workspaces import LocalWorkspace


def test_finished_binding_is_not_retried_after_progress_publication_failure(tmp_path, monkeypatch):
    asyncio.run(_scenario(tmp_path, monkeypatch))


async def _scenario(tmp_path, monkeypatch):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    (source_root / "input.txt").write_text("original")

    class CountingBinding(SyncBinding):
        finalize_calls = 0
        finalize_succeeded = False

        async def finalize(self, bound, **kwargs):
            self.finalize_calls += 1
            result = await super().finalize(bound, **kwargs)
            self.finalize_succeeded = True
            return result

    binding = CountingBinding(target_workspace=LocalWorkspace(target_root, workspace_id="target"))
    app = CayuApp(enable_logging=False)
    app.register_provider(
        _FakeProvider([ModelStreamEvent.completed({"finish_reason": "stop"})]), default=True
    )
    app.register_environment(
        Environment(
            EnvironmentSpec(name="sync", lifecycle_policy=EnvironmentLifecyclePolicy()),
            workspace=LocalWorkspace(source_root, workspace_id="source"),
            binding=binding,
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    emit = app._event_writer.emit
    injected = False

    async def fail_completed_progress_once(event):
        nonlocal injected
        if (
            not injected
            and event.type == EventType.ENVIRONMENT_LIFECYCLE_PROGRESS
            and event.payload["operation"] == "finalization"
            and event.payload["status"] == "completed"
            and event.payload["operation_terminal"]
        ):
            assert binding.finalize_succeeded
            injected = True
            raise ConnectionError("lost finalization progress write")
        return await emit(event)

    monkeypatch.setattr(app._event_writer, "emit", fail_completed_progress_once)
    try:
        await _collect_events(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="finalize-progress",
                messages=[Message.text("user", "run")],
            ),
        )
    except ConnectionError as error:
        assert str(error) == "lost finalization progress write"
    assert injected
    drained = await app.drain_environment_cleanups(timeout_s=1)
    assert binding.finalize_calls == 1, (
        "Only the failed diagnostic may be retried, not a released binding generation",
        binding.finalize_calls,
    )
    assert drained, "A completed binding is retained forever retrying its released generation"


def test_progress_failure_preserves_completion_evidence(tmp_path, monkeypatch):
    results = []
    finalize = EnvironmentLifecycle.finalize_terminal_event

    async def capture_finalization(self, **kwargs):
        result = await finalize(self, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(EnvironmentLifecycle, "finalize_terminal_event", capture_finalization)
    asyncio.run(_scenario(tmp_path, monkeypatch))

    result = next(result for result in results if result.events)
    releases = [
        event
        for event in result.events
        if event.type == EventType.ENVIRONMENT_LIFECYCLE_TRANSITION
        and event.payload["phase"] == "release"
    ]
    assert len(releases) == 1
    assert releases[0].payload["outcome"] == "released"
    completions = [
        event
        for event in result.events
        if event.type == EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
    ]
    assert len(completions) == 1
    assert {
        "final_snapshot",
        "source_publication_receipt",
        "final_git_receipt",
        "final_revision",
    } <= completions[0].payload.keys()
    assert completions[0].payload["final_snapshot"] is not None
    failures = result.event.payload["binding_finalize_publication_error"]["failures"]
    assert [failure["phase"] for failure in failures] == ["finalize_completed_progress"]
    assert failures[0]["error_type"] == "ConnectionError"
    assert "binding_finalize_error" not in result.event.payload
