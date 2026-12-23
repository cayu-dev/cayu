"""Brokered creates that keep places free beside them under Cayu Cloud's sandbox limits."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.environments import EnvironmentFactoryReleaseAction, EnvironmentFactoryRequest
from cayu.sandbox_broker import (
    BrokeredSandboxCodingEnvironmentFactory,
    SandboxBrokerClient,
    SandboxBrokerRefusedError,
    SandboxBrokerSettings,
    SandboxKeepFreeUnsupportedError,
    SandboxPlacesKeptFreeError,
    SandboxProvenance,
    SandboxQuotaExceededError,
)
from cayu.sandbox_broker.client import MAX_KEEP_FREE
from cayu.testing.sandbox_broker import API_URL, APPLICATION, TOKEN
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.workspaces import LocalWorkspace


async def _create(client: SandboxBrokerClient, key: str, **options: Any):
    return await client.create(
        idempotency_key=key, image="coding-python", egress_mode="none", lease_seconds=60, **options
    )


def _create_bodies(broker: FakeBroker) -> list[dict[str, Any]]:
    return [
        json.loads(request.content)
        for request in broker.requests
        if request.method == "POST" and request.url.path.endswith("/sandboxes")
    ]


def _factory(
    tmp_path: Path, client: SandboxBrokerClient, **overrides: Any
) -> BrokeredSandboxCodingEnvironmentFactory:
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    (source / "calc.py").write_bytes(b"def add(a, b):\n    return a + b\n")
    return BrokeredSandboxCodingEnvironmentFactory(
        broker=client,
        source_workspace=LocalWorkspace(source, workspace_id="project"),
        egress="none",
        git_baseline=False,
        **overrides,
    )


def _request() -> EnvironmentFactoryRequest:
    return EnvironmentFactoryRequest(
        session_id="coding", agent_name="coder", environment_name="sandbox"
    )


@pytest.mark.parametrize("value", [-1, MAX_KEEP_FREE + 1, True, 1.5, "1", None])
def test_keep_free_is_checked_against_clouds_maximum(tmp_path: Path, value: Any) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario() -> None:
        client = broker.client()
        with pytest.raises(ValueError, match="keep_free must be an integer from 0 to 100"):
            await _create(client, "a", keep_free=value)
        with pytest.raises(ValueError, match="keep_free"):
            _factory(tmp_path, client, keep_free=value)
        assert _factory(tmp_path, client).keep_free == 0
        await client.aclose()

    asyncio.run(scenario())
    assert _create_bodies(broker) == []


def test_keep_free_cant_be_combined_with_queue_seconds(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario() -> None:
        client = broker.client()
        with pytest.raises(ValueError, match="keep_free and queue_seconds can't be combined"):
            await _create(client, "a", keep_free=1, queue_seconds=60)
        with pytest.raises(ValueError, match="can't be combined"):
            _factory(tmp_path, client, keep_free=1, queue_seconds=60)
        await client.aclose()

    asyncio.run(scenario())
    assert _create_bodies(broker) == []


def test_keep_free_is_sent_only_when_asked_for(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario() -> None:
        client = broker.client()
        await _create(client, "a")
        await _create(client, "b", keep_free=0)
        await _create(client, "c", keep_free=5)
        await client.aclose()

    asyncio.run(scenario())
    bodies = _create_bodies(broker)
    # Without it, the body older Runtimes sent, so their idempotency keys still match.
    assert ["keep_free" in body for body in bodies] == [False, False, True]
    assert bodies[2]["keep_free"] == 5


def test_a_create_that_would_leave_too_few_places_is_refused_until_one_frees(
    tmp_path: Path,
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.agent_limit = 2

    async def scenario() -> None:
        client = broker.client()
        held = await _create(client, "held")
        with pytest.raises(SandboxPlacesKeptFreeError) as refused:
            await _create(client, "builder", keep_free=1)
        error = refused.value
        assert isinstance(error, SandboxBrokerRefusedError)
        assert not isinstance(error, SandboxQuotaExceededError)
        assert (error.status, error.code) == (409, "sandbox_places_kept_free")
        assert (error.keep_free, error.available, error.limited_by) == (1, 1, "agent")
        assert len(broker.sandboxes) == 1
        # Ask again once a sandbox ends.
        await client.destroy(held.id)
        admitted = await _create(client, "builder", keep_free=1)
        assert admitted.status == "provisioning"
        await client.aclose()

    asyncio.run(scenario())


def test_a_replayed_create_returns_its_sandbox_whatever_is_free_now(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.agent_limit = 3

    async def scenario() -> None:
        client = broker.client()
        first = await _create(client, "builder", keep_free=1)
        await _create(client, "other")
        # Only one place is free now, so a new create keeping one would be refused.
        with pytest.raises(SandboxPlacesKeptFreeError):
            await _create(client, "next", keep_free=1)
        assert (await _create(client, "builder", keep_free=1)).id == first.id
        await client.aclose()

    asyncio.run(scenario())


def test_an_unknown_detail_reads_as_none() -> None:
    error = SandboxPlacesKeptFreeError(
        "refused",
        status=409,
        code="sandbox_places_kept_free",
        detail={"keep_free": "1", "available": True, "limited_by": "region"},
    )
    assert (error.keep_free, error.available, error.limited_by) == (None, None, None)


def test_a_cloud_before_keep_free_refuses_it_without_a_resend(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.keeps_free = False
    broker.provenance = False

    async def scenario() -> None:
        client = broker.client(release_id="dep_7")
        with pytest.raises(SandboxKeepFreeUnsupportedError) as refused:
            await _create(client, "a", keep_free=1, provenance=SandboxProvenance())
        assert (refused.value.status, refused.value.code) == (422, "sandbox_invalid")
        assert len(_create_bodies(broker)) == 1
        # The caller's fallback: the same create without keeping places free.
        record = await _create(client, "a", provenance=SandboxProvenance())
        assert record.status == "provisioning"
        await client.aclose()

    asyncio.run(scenario())
    assert len(broker.sandboxes) == 1
    assert ["keep_free" in body for body in _create_bodies(broker)] == [True, False, False]


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (409, "sandbox_idempotency_conflict", "The key was used with another body."),
        (422, "sandbox_invalid", "keep_free must be an integer from 0 to 100."),
        (422, "sandbox_invalid", "Unknown field: provenance.keep_free."),
    ],
)
def test_other_refusals_of_a_create_with_keep_free_are_raised_as_they_are(
    status: int, code: str, message: str
) -> None:
    async def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status, json={"error": {"code": code, "message": message, "detail": {}}}
        )

    async def scenario() -> None:
        client = SandboxBrokerClient(
            SandboxBrokerSettings(api_url=API_URL, application_id=APPLICATION, token=TOKEN),
            transport=httpx.MockTransport(refuse),
        )
        with pytest.raises(SandboxBrokerRefusedError) as refused:
            await _create(client, "a", keep_free=1)
        assert type(refused.value) is SandboxBrokerRefusedError
        assert (refused.value.status, refused.value.code) == (status, code)
        await client.aclose()

    asyncio.run(scenario())


def test_the_factory_keeps_places_free_for_each_session(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.agent_limit = 2

    async def scenario() -> None:
        client = broker.client()
        factory = _factory(tmp_path, client, keep_free=1)
        copy = factory.with_source_workspace(factory.source_workspace)
        assert copy is not None and copy.keep_free == 1
        result = await factory.create(_request())
        assert result.release is not None
        # The session holds one of the two places, so the next can't keep one free.
        with pytest.raises(SandboxPlacesKeptFreeError):
            await factory.create(_request())
        await result.release(EnvironmentFactoryReleaseAction.DISCARD)
        await client.aclose()

    asyncio.run(scenario())
    assert [body.get("keep_free") for body in _create_bodies(broker)] == [1, 1]
