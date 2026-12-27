"""A run of a task group's member ends while the store is slow to note that it returned."""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from tests.core import test_setup_failure_stop as setup_stop
from tests.core import test_setup_task_group_quiescence as setup
from tests.core.test_task_group_quiescence import request as group_request
from tests.core.test_verified_task_worker import _RecordingProvider

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.runtime._task_group_invocation import observe_owner_return
from cayu.sessions import InMemorySessionStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskGroupInvocationSettlementPending,
    TaskStatus,
    run_task_worker,
)
from cayu.tasks.groups import TaskGroupInvocationObligation
from cayu.tasks.queries import TaskQuery
from cayu.vaults import SecretRedactor


@pytest.fixture
def slow(monkeypatch):
    """The store answers each owner's return after longer than one watch of it."""

    original, returns = InMemoryTaskStore._observe_task_group_invocation, []

    async def observe(self, observation):
        if observation.owner_settled and observation.release_record_sha256 is None:
            returns.append(observation)
            await asyncio.sleep(1.5)
        await original(self, observation)

    monkeypatch.setattr(InMemoryTaskStore, "_observe_task_group_invocation", observe)
    return returns


@pytest.mark.parametrize("failure", [None, "factory", "transcript"])
def test_a_run_ends_as_it_did_when_the_store_is_slow(failure, tmp_path, slow) -> None:
    setup.test_setup_failure_releases_task_group_after_cleanup(failure, "memory", tmp_path, False)
    assert len(slow) == 1


@pytest.mark.parametrize("start", ["run", "resume"])
def test_a_failed_setup_ends_as_it_did_when_the_store_is_slow(start, request, slow) -> None:
    setup_stop.test_a_group_settles_when_the_setup_of_its_member_fails(start, "memory", request)
    assert len(slow) == 1


def test_a_workers_finished_run_completes_its_task_when_the_store_is_slow(slow) -> None:
    async def scenario() -> None:
        tasks = InMemoryTaskStore()
        app = CayuApp(task_store=tasks, enable_logging=False)
        provider = _RecordingProvider()
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="worker", model="verified-work-test-model"))
        await app.create_task_group(group_request())

        handled = []

        async def handler(_app, task, worker_id):
            async for _ in app.run(
                RunRequest(
                    session_id="slow-return",
                    task_id=task.id,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                    agent_name="worker",
                    messages=[Message.text("user", "Work")],
                )
            ):
                pass
            handled.append(task.id)

        await run_task_worker(
            app, tasks, handler, worker_id="owner", query=TaskQuery(type="b"), max_tasks=1
        )
        done = await tasks.load_task("b")
        assert done.status is TaskStatus.COMPLETED, done.error
        assert len(provider.requests) == 1 and handled == ["b"]
        await app.aclose()

    asyncio.run(scenario())
    assert len(slow) == 1


def test_the_warning_about_a_slow_store_keeps_a_secret_in_the_session_id(slow, caplog) -> None:
    observation = TaskGroupInvocationObligation(
        task_id="member",
        session_id="session-canary-value",
        session_instance_id="instance",
        interaction_id="interaction",
        run_epoch=1,
        profile_fingerprint="a" * 64,
    )

    async def scenario() -> None:
        # The group doesn't exist, which is only found out after the slow part.
        with contextlib.suppress(TaskGroupInvocationSettlementPending):
            await observe_owner_return(
                InMemoryTaskStore(),
                InMemorySessionStore(),
                observation,
                redactor=SecretRedactor("canary-value"),
            )

    asyncio.run(scenario())
    assert len(slow) == 1
    assert "is slow to record" in caplog.text and "canary-value" not in caplog.text
