"""Generated public workflow recovery, without claiming Docker execution."""

from __future__ import annotations

import asyncio
import importlib
import subprocess
from dataclasses import replace
from typing import Any

import pytest
from tests.coding_scaffold_fixtures import generated_docker_toolchain_profile
from tests.core.test_queued_session_messages import RecordingOneShotProvider

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.artifacts.local import LocalArtifactStore
from cayu.cli import main
from cayu.cli.project import project_context
from cayu.coding_products import (
    CodingProductAdmissionError,
    CodingProductArtifactRepository,
    CodingProductState,
    CodingSettlementPolicy,
)
from cayu.connections.models import ModelSlots
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.workspaces.local import LocalWorkspace


class _BoundModel:
    """Cayu Cloud's listing with the `primary` slot bound to one model."""

    def __init__(self, model: str) -> None:
        self.model = model

    async def listing(self, *, release: str | None = None) -> dict[str, Any]:
        return {
            "models": [
                {"slot": "primary", "model": self.model, "source": "bound", "approved": True}
            ]
        }


# With a slot, the Organization binds another model between the run and its recovery.
@pytest.mark.parametrize("bound", [None, ("model-a", "model-b")])
def test_generated_workflow_recovers_settled_publication(tmp_path, monkeypatch, bound):
    assert (
        main(
            [
                "new",
                "recovery-coder",
                "--preset",
                "coding",
                "--execution",
                "docker",
                "--coding-toolchain",
                "python",
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "recovery-coder"
    source = tmp_path / "source"
    source.mkdir()
    (source / "example.py").write_text("value = 1\n", encoding="utf-8")
    for command in (
        ["init"],
        ["add", "example.py"],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-m",
            "initial fixture",
        ],
    ):
        subprocess.run(["git", "-C", str(source), *command], check=True, capture_output=True)

    with project_context(project):
        workflow = importlib.import_module("workflows.coding_product")
        domain = importlib.import_module("domain.coding_product")
        composition = importlib.import_module("operations.coding")
        profile = generated_docker_toolchain_profile(composition)
        workspace = LocalWorkspace(
            source,
            workspace_id="coding-source-workspace",
            excluded_directory_names=composition._SOURCE_EXCLUDED_DIRECTORY_NAMES,
            excluded_path_patterns=composition._SOURCE_EXCLUDED_PATH_PATTERNS,
        )
        artifacts = LocalArtifactStore(tmp_path / "artifacts", store_id="fixture-artifacts")
        provider = RecordingOneShotProvider()
        task = domain.CodingProductTask(
            product_run_id="generated-recovery",
            session_id="generated-recovery",
            task_id="fixture-task",
            instruction="inspect the fixture",
        )

        def build_application(store, task_store, model=None):
            app = CayuApp(
                session_store=store,
                task_store=task_store,
                enable_logging=False,
                model_slots=None if model is None else ModelSlots(_BoundModel(model)),
            )
            app.register_provider(provider)
            if model is not None:
                app.require_model("primary", default="fake-model")
            app.register_agent(
                AgentSpec(name="coder", model="fake-model"),
                model_slot=None if model is None else "primary",
            )
            app.register_environment(
                Environment(
                    EnvironmentSpec(
                        name="coding",
                        execution_profile_identity=ExecutionProfileBehaviorIdentity(
                            name="tests:generated-recovery-environment",
                            behavior_version="1",
                            implementation_version="1",
                        ),
                    )
                )
            )
            return workflow.CodingProductApplication(
                app,
                source_workspace=workspace,
                artifact_store=artifacts,
                toolchain_profile=profile,
                agent_name="coder",
                project_root=source,
            )

        async def scenario():
            store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
            task_store = SQLiteTaskStore(tmp_path / "tasks.sqlite")
            try:
                application = build_application(store, task_store, bound and bound[0])
                if bound:
                    # Bound to another model after admission: stopped before a model call.
                    slots = application.app._model_slots_reader
                    observe = CodingProductArtifactRepository.publish_source_observation

                    async def rebind(self, **arguments):
                        slots._source.model = bound[1]
                        await slots.poll_once()
                        return await observe(self, **arguments)

                    moved = replace(task, product_run_id="moved", session_id="moved")
                    with monkeypatch.context() as faults:
                        faults.setattr(
                            CodingProductArtifactRepository, "publish_source_observation", rebind
                        )
                        with pytest.raises(CodingProductAdmissionError, match="changed after"):
                            await application.run(moved)
                    assert not provider.requests
                    slots._source.model = bound[0]
                    await slots.poll_once()
                with pytest.raises(FileNotFoundError):
                    await application.recover_settled(task)
                assert not provider.requests
                with pytest.raises(FileNotFoundError):
                    await CodingProductArtifactRepository(artifacts).load_request(
                        task.product_run_id,
                        session_id=task.session_id,
                    )

                selected = []

                async def lose_publication(self, candidate):
                    selected.append(candidate.digest)
                    raise RuntimeError("publication process lost")

                with monkeypatch.context() as faults:
                    faults.setattr(
                        CodingProductArtifactRepository, "publish_candidate", lose_publication
                    )
                    with pytest.raises(RuntimeError, match="publication process lost"):
                        await application.run(task)
                await application.app.stop_model_slots()
                assert [request.model for request in provider.requests] == [
                    bound[0] if bound else "fake-model"
                ]
                # A task without a settlement is gated by checks alone, although
                # CodingSettlementPolicy() requires a reviewer by default.
                admitted = await CodingProductArtifactRepository(artifacts).load_request(
                    task.product_run_id,
                    session_id=task.session_id,
                )
                assert admitted.settlement == CodingSettlementPolicy(
                    required_checks=("format", "lint", "test"),
                    reviewer_required=False,
                    human_approval_required=False,
                )
            finally:
                await store.close()
                await task_store.close()

            store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
            task_store = SQLiteTaskStore(tmp_path / "tasks.sqlite")
            try:
                replacement = build_application(store, task_store, bound and bound[1])
                with pytest.raises(CodingProductAdmissionError):
                    await replacement.recover_settled(replace(task, instruction="another task"))
                result = await replacement.recover_settled(task)
                assert result.candidate.state is CodingProductState.RECONSTRUCTION_REQUIRED
                assert selected == [result.candidate.digest]
                assert await replacement.recover_settled(task) == result
                await replacement.app.stop_model_slots()
                assert len(provider.requests) == 1
            finally:
                await store.close()
                await task_store.close()

        asyncio.run(scenario())
