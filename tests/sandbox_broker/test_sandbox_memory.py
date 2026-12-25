"""Brokered creates that ask Cayu Cloud for a sandbox's memory."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from cayu.environments import EnvironmentFactoryReleaseAction, EnvironmentFactoryRequest
from cayu.sandbox_broker import (
    BrokeredCodingBackendOptions,
    BrokeredSandboxCodingEnvironmentFactory,
    BrokeredSandboxPool,
    BrokeredSandboxReuse,
    SandboxBrokerClient,
    SandboxBrokerRefusedError,
    SandboxBrokerSettings,
    SandboxCapacity,
    SandboxKeepFreeUnsupportedError,
    SandboxMemoryTooLargeError,
    SandboxMemoryUnsupportedError,
    SandboxProvenance,
    SandboxRecord,
    open_brokered_sandbox,
)
from cayu.testing.sandbox_broker import API_URL, APPLICATION, DEFAULT_MEMORY_MIB, TOKEN
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.workspaces import LocalWorkspace

_ASKED = 2 * DEFAULT_MEMORY_MIB


async def _create(client: SandboxBrokerClient, key: str, **options: Any) -> SandboxRecord:
    return await client.create(
        idempotency_key=key, image="coding-python", egress_mode="none", lease_seconds=60, **options
    )


def _broker(tmp_path: Path) -> FakeBroker:
    broker = FakeBroker(tmp_path / "cloud")
    broker.max_memory_mib = _ASKED
    return broker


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


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "8192"])
def test_memory_must_be_a_positive_integer(tmp_path: Path, value: Any) -> None:
    broker = _broker(tmp_path)

    async def scenario() -> None:
        client = broker.client()
        with pytest.raises(ValueError, match="memory_mib must be a positive integer"):
            await _create(client, "a", memory_mib=value)
        with pytest.raises(ValueError, match="memory_mib"):
            _factory(tmp_path, client, memory_mib=value)
        with pytest.raises(ValueError, match="memory_mib"):
            BrokeredCodingBackendOptions(memory_mib=value)
        await client.aclose()

    asyncio.run(scenario())
    assert _create_bodies(broker) == []


def test_memory_is_sent_only_when_asked_for(tmp_path: Path) -> None:
    broker = _broker(tmp_path)

    async def scenario() -> None:
        client = broker.client()
        default = await _create(client, "a")
        asked = await _create(client, "b", memory_mib=_ASKED)
        assert (default.memory_mib, asked.memory_mib) == (DEFAULT_MEMORY_MIB, _ASKED)
        assert (await client.get(asked.id)).memory_mib == _ASKED
        # It is part of the request: a replay needs the same value.
        assert (await _create(client, "b", memory_mib=_ASKED)).id == asked.id
        with pytest.raises(SandboxBrokerRefusedError) as refused:
            await _create(client, "b", memory_mib=DEFAULT_MEMORY_MIB)
        assert refused.value.code == "sandbox_idempotency_conflict"
        # Asking for the default is the same request as not asking.
        assert (await _create(client, "a", memory_mib=DEFAULT_MEMORY_MIB)).id == default.id
        # A replay returns its sandbox after the maximum went down; a new create is refused.
        broker.max_memory_mib = DEFAULT_MEMORY_MIB
        assert (await _create(client, "b", memory_mib=_ASKED)).id == asked.id
        with pytest.raises(SandboxMemoryTooLargeError):
            await _create(client, "c", memory_mib=_ASKED)
        await client.aclose()

    asyncio.run(scenario())
    bodies = _create_bodies(broker)
    # Without it, the body older Runtimes sent, so their idempotency keys still match.
    assert "memory_mib" not in bodies[0]
    assert bodies[1]["memory_mib"] == _ASKED


def test_memory_over_the_clouds_maximum_is_refused(tmp_path: Path) -> None:
    broker = _broker(tmp_path)

    async def scenario() -> None:
        client = broker.client()
        capacity = await client.capacity()
        assert capacity.max_memory_mib == _ASKED
        with pytest.raises(SandboxMemoryTooLargeError) as refused:
            await _create(client, "a", memory_mib=_ASKED + 1)
        error = refused.value
        assert (error.status, error.code) == (422, "sandbox_memory_unsupported")
        assert (error.memory_mib, error.max_memory_mib) == (_ASKED + 1, _ASKED)
        # Less than the least is Cloud's to refuse.
        with pytest.raises(SandboxBrokerRefusedError) as invalid:
            await _create(client, "a", memory_mib=1)
        assert type(invalid.value) is SandboxBrokerRefusedError
        assert invalid.value.code == "sandbox_invalid"
        await client.aclose()

    asyncio.run(scenario())
    assert broker.sandboxes == {}


def test_an_unknown_detail_reads_as_none() -> None:
    error = SandboxMemoryTooLargeError(
        "refused",
        status=422,
        code="sandbox_memory_unsupported",
        detail={"memory_mib": "8192", "max_memory_mib": True},
    )
    assert (error.memory_mib, error.max_memory_mib) == (None, None)


def test_a_cloud_before_memory_refuses_it_without_a_resend(tmp_path: Path) -> None:
    broker = _broker(tmp_path)
    broker.sizes_memory = False
    broker.provenance = False

    async def scenario() -> None:
        client = broker.client(release_id="dep_7")
        assert (await client.capacity()).max_memory_mib is None
        with pytest.raises(SandboxMemoryUnsupportedError) as refused:
            await _create(
                client, "a", keep_free=1, memory_mib=_ASKED, provenance=SandboxProvenance()
            )
        assert (refused.value.status, refused.value.code) == (422, "sandbox_invalid")
        assert len(_create_bodies(broker)) == 1
        # The caller's fallback: the same create with Cloud's default memory.
        record = await _create(client, "a", provenance=SandboxProvenance())
        assert record.memory_mib is None
        await client.aclose()

    asyncio.run(scenario())
    assert len(broker.sandboxes) == 1
    assert ["memory_mib" in body for body in _create_bodies(broker)] == [True, False, False]


def test_a_cloud_before_both_names_keep_free_first(tmp_path: Path) -> None:
    broker = _broker(tmp_path)
    broker.keeps_free = False
    broker.sizes_memory = False

    async def scenario() -> None:
        client = broker.client()
        with pytest.raises(SandboxKeepFreeUnsupportedError):
            await _create(client, "a", keep_free=1, memory_mib=_ASKED)
        with pytest.raises(SandboxMemoryUnsupportedError):
            await _create(client, "a", memory_mib=_ASKED)
        await client.aclose()

    asyncio.run(scenario())
    assert broker.sandboxes == {}


def test_a_create_sent_again_without_provenance_keeps_its_memory(tmp_path: Path) -> None:
    broker = _broker(tmp_path)
    broker.provenance = False

    async def scenario() -> None:
        client = broker.client(release_id="dep_7")
        record = await _create(client, "a", memory_mib=_ASKED, provenance=SandboxProvenance())
        assert record.memory_mib == _ASKED
        await client.aclose()

    asyncio.run(scenario())
    bodies = _create_bodies(broker)
    assert ["provenance" in body for body in bodies] == [True, False]
    assert [body["memory_mib"] for body in bodies] == [_ASKED, _ASKED]


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (409, "sandbox_idempotency_conflict", "The key was used with another body."),
        (422, "sandbox_invalid", "memory_mib must be at least 4096."),
        (422, "sandbox_invalid", "Unknown field: provenance.memory_mib."),
    ],
)
def test_other_refusals_of_a_create_with_memory_are_raised_as_they_are(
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
            await _create(client, "a", memory_mib=_ASKED)
        assert type(refused.value) is SandboxBrokerRefusedError
        assert (refused.value.status, refused.value.code) == (status, code)
        await client.aclose()

    asyncio.run(scenario())


def test_a_record_without_a_usable_memory_reads_as_none(tmp_path: Path) -> None:
    broker = _broker(tmp_path)

    async def scenario() -> tuple[SandboxRecord, SandboxCapacity]:
        client = broker.client()
        found = await _create(client, "a"), await client.capacity()
        await client.aclose()
        return found

    record, capacity = asyncio.run(scenario())
    body = record.model_dump()
    for value in ("4096", True, 0, None):
        assert SandboxRecord.model_validate({**body, "memory_mib": value}).memory_mib is None
    # A capacity answer that doesn't hold together is refused, as for its other counts.
    with pytest.raises(ValidationError):
        SandboxCapacity.model_validate({**capacity.model_dump(), "max_memory_mib": "4096"})


def test_a_held_sandbox_has_the_memory_it_asked_for(tmp_path: Path) -> None:
    broker = _broker(tmp_path)

    async def scenario() -> None:
        client = broker.client()
        async with open_brokered_sandbox(client, egress_mode="none", memory_mib=_ASKED) as runner:
            assert (await client.get(runner.sandbox_id)).memory_mib == _ASKED
        await client.aclose()

    asyncio.run(scenario())


def test_the_factory_asks_memory_for_each_session(tmp_path: Path) -> None:
    broker = _broker(tmp_path)

    async def scenario() -> None:
        client = broker.client()
        factory = _factory(tmp_path, client, memory_mib=_ASKED)
        copy = factory.with_source_workspace(factory.source_workspace)
        assert copy is not None and copy.memory_mib == _ASKED
        result = await factory.create(
            EnvironmentFactoryRequest(
                session_id="coding", agent_name="coder", environment_name="sandbox"
            )
        )
        assert result.release is not None
        await result.release(EnvironmentFactoryReleaseAction.DISCARD)
        await client.aclose()

    asyncio.run(scenario())
    assert [body.get("memory_mib") for body in _create_bodies(broker)] == [_ASKED]


def test_memory_is_part_of_the_factorys_identity_only_when_asked_for(tmp_path: Path) -> None:
    broker = _broker(tmp_path)
    client = broker.client()
    options: dict[str, Any] = {
        "reuse": BrokeredSandboxReuse(),
        "reuse_pool": BrokeredSandboxPool(),
    }
    plain = _factory(tmp_path, client, **options)
    omitted = _factory(tmp_path, client, memory_mib=None, **options)
    asked = _factory(tmp_path, client, memory_mib=_ASKED, **options)
    assert plain.memory_mib is None
    assert plain.execution_profile_identity == omitted.execution_profile_identity
    assert plain.execution_profile_identity != asked.execution_profile_identity
    # A shared pool doesn't hand a kept sandbox to a session that asked for more memory.
    assert plain._sandbox_fingerprint == omitted._sandbox_fingerprint
    assert plain._sandbox_fingerprint != asked._sandbox_fingerprint
