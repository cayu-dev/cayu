"""Queued profile adoption uses the policies of the requested new invocation."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.tools import ResolutionActor, ResolutionActorSource
from cayu.evals import ScriptedModelProvider
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.runtime.loop_policies import RequirePlanDone
from cayu.sessions import InMemorySessionStore
from cayu.storage.sqlite import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks.dispatch import DispatchRequest, DispatchStatus, TaskStoreDispatcher
from cayu.tasks.memory import InMemoryTaskStore


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("entrance", ["inline", "queued"])
def test_dispatch_can_adopt_removal_of_preceding_request_policies(tmp_path, backend, entrance):
    asyncio.run(_dispatch_without_preceding_request_policies(tmp_path, backend, entrance))


async def _dispatch_without_preceding_request_policies(tmp_path, backend, entrance):
    sessions = (
        InMemorySessionStore()
        if backend == "memory"
        else SQLiteSessionStore(tmp_path / "sessions.sqlite")
    )
    tasks = (
        InMemoryTaskStore() if backend == "memory" else SQLiteTaskStore(tmp_path / "tasks.sqlite")
    )
    dispatcher = TaskStoreDispatcher(tasks)
    provider = ScriptedModelProvider(
        [
            [ModelStreamEvent.text_delta("first answer"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("second answer"), ModelStreamEvent.completed()],
        ]
    )
    app = CayuApp(
        session_store=sessions,
        task_store=tasks,
        dispatcher=dispatcher,
        execution_profile_policy=RecordingExecutionProfilePolicy(
            ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.ADOPT,
                authority_decision=ExecutionProfileAuthorityDecision.AUTHORIZED,
                reason="The next invocation no longer needs the planning policy.",
            )
        ),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="model"))
    try:
        initial_events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="request-policy-dispatch",
                    messages=[Message.text("user", "first question")],
                    loop_policies=(RequirePlanDone(),),
                )
            )
        ]
        assert initial_events[-1].type is EventType.SESSION_COMPLETED
        request = DispatchRequest(
            session_id="request-policy-dispatch",
            dispatch_id="without-planning-policy",
            messages=[Message.text("user", "second question")],
            profile_adoption=ExecutionProfileAdoptionIntent(
                idempotency_key="remove-planning-policy",
                reason="Run the next invocation without request-specific policies.",
                requested_by=ResolutionActor(
                    subject="operator", source=ResolutionActorSource.REQUEST
                ),
            ),
        )
        if entrance == "inline":
            events = [event async for event in app.dispatch_inline(request)]
            assert events[-1].type is EventType.SESSION_COMPLETED
        else:
            submitted = await app.dispatch(request)
            result = await dispatcher.process_next(app, worker_id="dispatch-worker")
            assert result is not None
            queued_task = await tasks.load_task(submitted.metadata["queue_task_id"])
            assert queued_task is not None
            assert result.status is DispatchStatus.COMPLETED, (
                None if queued_task.error is None else queued_task.error["error"]
            )
        assert len(provider.requests) == 2
    finally:
        await app.aclose()
        if backend == "sqlite":
            await tasks.close()
            await sessions.close()
