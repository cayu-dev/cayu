"""The helper that opens a runner over the in-memory broker, and the limits it keeps."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from cayu.sandbox_broker import SandboxAllocationFailedError, SandboxQuotaExceededError
from cayu.testing import FakeSandboxBroker


def test_runners_opened_together_have_sandboxes_of_their_own(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        # The first create is answered with an error and asked again after the second.
        broker.unknown_errors = 1
        first, second = await asyncio.gather(broker.runner(), broker.runner())
        assert first.sandbox_id != second.sandbox_id

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", ["agent", "organization", "install"])
def test_a_create_over_a_limit_is_refused_or_waits_for_its_place(
    tmp_path: Path, scope: str
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        setattr(broker, f"{scope}_limit", 1)
        held = await broker.runner()
        with pytest.raises(SandboxQuotaExceededError) as refused:
            await broker.runner()
        assert (refused.value.scope, refused.value.limit) == (scope, 1)

        waiting = asyncio.create_task(broker.runner(queue_seconds=30))
        await asyncio.sleep(0.3)
        assert not waiting.done() and len(broker.requests) < 30
        requests = (await broker.client().capacity()).queue.requests or ()
        assert [(item.waiting_for, item.position) for item in requests] == [(scope, 1)]
        await held.close()
        await waiting

    asyncio.run(scenario())


def test_a_queued_create_fails_once_its_time_is_up_even_if_a_place_is_free(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        broker.agent_limit = 1
        held = await broker.runner()
        client = broker.client()
        queued = await client.create(
            idempotency_key="late",
            image="coding-python",
            egress_mode="none",
            lease_seconds=900,
            queue_seconds=1,
        )
        await asyncio.sleep(1.1)
        await held.close()
        late = await client.get(queued.id)
        assert late.status == "failed" and late.failure is not None
        assert late.failure.code == "capacity_unavailable"
        # And the caller of the helper hears it.
        await broker.runner()
        with pytest.raises(SandboxAllocationFailedError, match="capacity_unavailable"):
            await broker.runner(queue_seconds=1)

    asyncio.run(scenario())


def test_another_applications_sandboxes_hold_no_place_of_the_agents(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        broker.applications.add("other-app")
        broker.agent_limit = 1
        await broker.runner()
        other = broker.client(application_id="other-app")
        assert (await other.capacity()).agent.available == 1

        async def create(key: str) -> None:
            await other.create(
                idempotency_key=key, image="coding-python", egress_mode="none", lease_seconds=900
            )

        await create("theirs")
        # The Organization's limit counts both.
        broker.organization_limit = 2
        broker.agent_limit = 8
        with pytest.raises(SandboxQuotaExceededError) as refused:
            await create("theirs-too")
        assert refused.value.scope == "organization"

    asyncio.run(scenario())


def test_a_freed_place_goes_to_the_oldest_queued_create(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        broker.agent_limit = 1
        held = await broker.runner()
        client = broker.client()
        first, second, third = [
            await client.create(
                idempotency_key=key,
                image="coding-python",
                egress_mode="none",
                lease_seconds=900,
                queue_seconds=30,
            )
            for key in ("first", "second", "third")
        ]

        async def line() -> list[tuple[str, str | None, int | None]]:
            requests = (await client.capacity()).queue.requests or ()
            return [(item.id, item.waiting_for, item.position) for item in requests]

        assert await line() == [
            (first.id, "agent", 1),
            (second.id, "agent", 2),
            (third.id, "agent", 3),
        ]
        await held.close()
        # Reading a later one first doesn't take the place from the oldest.
        assert (await client.get(second.id)).queued_until is not None
        assert (await client.get(first.id)).queued_until is None
        assert await line() == [(second.id, "agent", 1), (third.id, "agent", 2)]
        # Another limit is full too, so no count of the Agent's places would admit them.
        broker.organization_limit = 1
        assert await line() == [(second.id, "agent", None), (third.id, "agent", None)]

    asyncio.run(scenario())
