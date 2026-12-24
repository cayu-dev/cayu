"""Public standing preparation can discover a concurrently admitted delivery."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from tests.core.test_standing_approval import _Host
from tests.core.test_standing_deployment import _approved, _Provider, _Registry

from cayu import Message, standing
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.runtime._execution_profile_comparison import SessionExecutionProfileUnavailable
from cayu.sessions import SessionRunFenced
from cayu.sessions.turns import TurnRequest, send_turn
from cayu.tasks import TaskStatus
from cayu.tasks.steps import TaskSteps


@pytest.mark.parametrize("window", ["checkpoint", "stage", "revoked", "access_lost"])
def test_only_the_winning_revision_can_be_observed(window):
    async def scenario():
        host = _Host()
        async with host.app(["read"], _Provider()) as app:
            await host.deliver(app, await host.register(app, "seed"), "seed")

        winning, losing = _Provider(), _Provider()
        async with (
            host.app(["read", "write"], winning) as first,
            host.app(["read", "list"], losing) as second,
        ):
            winner = await host.register(first, "winner", ("write",))
            # Independent leases over the same durable host registry.
            registry = _Registry()
            registry.records = host.registry.records
            manifest = await _approved(second, registry, "observer", ("list",))
            observer = await host.register(second, "observer", approval=manifest)
            task = await winner.enqueue(first, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=winner.query)
            assert claimed and claimed.id == task.id
            proof = {}
            saved = None
            original = standing._run_managed_text_delivery
            calls = []
            reservations = []
            begin = TaskSteps.begin

            async def reserve(*args, **kwargs):
                reservations.append(args[1])
                return await begin(*args, **kwargs)

            async def record(*args, **kwargs):
                calls.append(kwargs)
                return await original(*args, **kwargs)

            async def advance():
                nonlocal saved
                assert not proof
                # Keep the same task generation live after native completion.
                with patch.object(standing, "complete_managed_task") as complete:
                    await winner.handler(first, claimed, "worker")
                assert complete.await_args is not None
                proof.update(complete.await_args.args[-1])
                assert proof["elected"]
                saved = await host.steps.list_steps(task.id)
                if window == "revoked":
                    registry.current = False

            read = second._runtime_session_store.load_checkpoint
            write = registry.compare_and_set
            authorize = second._require_participant_execution

            async def checkpoint(*args, **kwargs):
                if window == "checkpoint" and not proof:
                    await advance()
                return await read(*args, **kwargs)

            async def stage(*args, **kwargs):
                result = await write(*args, **kwargs)
                if window != "checkpoint" and not proof:
                    await advance()
                return result

            async def access(*args, **kwargs):
                if window == "access_lost" and proof:
                    raise ResourceAccessDenied()
                return await authorize(*args, **kwargs)

            with (
                patch.object(second._runtime_session_store, "load_checkpoint", checkpoint),
                patch.object(registry, "compare_and_set", stage),
                patch.object(second, "_require_participant_execution", access),
                patch.object(standing, "_run_managed_text_delivery", record),
                patch.object(TaskSteps, "begin", reserve),
            ):
                if window in {"access_lost", "revoked"}:
                    with pytest.raises(ResourceAccessDenied):
                        await observer.handler(second, claimed, "worker")
                    assert len(calls) == 1
                else:
                    await observer.handler(second, claimed, "worker")
                    fresh, replay = calls
                    assert replay["delivery_input"] == fresh["delivery_input"]
                    assert replay["replay_only"] and replay["approval"] is None
                    finished = await host.tasks.load_task(task.id)
                    assert finished and finished.status == TaskStatus.COMPLETED
                    assert finished.result == {**proof, "elected": False}
            assert proof and saved == await host.steps.list_steps(task.id)
            assert len(reservations) == len(winning.requests) == 1 and not losing.requests
            assert not registry.held and not host.registry.held
            enrollment = host.enrollments()[winner.session_id("thread")]
            assert enrollment["revision"] == "winner"
            assert enrollment["latest"]["completion_event_id"] == proof["completion_event_id"]

    asyncio.run(scenario())


@pytest.mark.parametrize("advance", [False, True])
def test_unavailable_comparison_never_authorizes_a_new_election(advance):
    async def scenario():
        host, provider = _Host(), _Provider(turns=2)
        async with host.app(["read"], provider) as app:
            agent = await host.register(app, "one")
            await host.deliver(app, agent, "seed")
            task = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id

            async def unavailable(sid):
                if advance:
                    turn = await send_turn(
                        app,
                        TurnRequest(
                            session_id=sid,
                            agent_name="plain",
                            messages=[Message.text("user", "outside")],
                        ),
                    )
                    assert turn.ok
                raise SessionExecutionProfileUnavailable("comparison interrupted")

            error = SessionRunFenced if advance else SessionExecutionProfileUnavailable
            with (
                patch.object(app, "_compare_session_execution_profile", unavailable),
                patch.object(TaskSteps, "begin", side_effect=AssertionError("unexpected election")),
                pytest.raises(error),
            ):
                await agent.handler(app, claimed, "worker")
            assert len(provider.requests) == 1 + advance
            steps = await host.steps.list_steps(task.id)
            assert len(steps) == 1 and steps[0].step.startswith("cayu:standing:pin:")

    asyncio.run(scenario())


def test_first_inspection_uses_live_task_labels_without_attaching_the_root():
    async def scenario():
        host = _Host()
        async with host.app(["read"], _Provider()) as app:
            agent = await host.register(app, "first")
            request, operation = agent.build_operation(
                thread_key="thread", event_id="start", text="start"
            )
            labels = {"topic": "guide"}
            created = await app.create_task_operation(
                request.model_copy(update={"labels": labels}), operation
            )
            assert created.invocation.access_labels == labels and "labels" not in created.input
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == created.id
            inspect = app.inspect_effective_run_configuration
            with patch.object(
                app, "inspect_effective_run_configuration", wraps=inspect
            ) as inspected:
                await agent.handler(app, claimed, "worker")
            assert inspected.await_args is not None
            reviewed = inspected.await_args.args[0]
            assert reviewed.labels == labels
            assert reviewed.task_id is None and reviewed.parent_session_id is None
            assert reviewed.session_id == agent.session_id("thread")

    asyncio.run(scenario())
