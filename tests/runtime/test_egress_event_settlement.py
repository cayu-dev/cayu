"""Waiting for a command's egress request events, and naming the sandbox that ran it."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.runtime.test_egress_factory import (
    _broker_request,
    _RecordingAdapter,
    _virtual_factory,
)

from cayu.egress import CapturedResponse, EgressError, EgressUpstreamOperation
from cayu.environments.deferred import DeferredRunner
from cayu.environments.factory import EnvironmentFactoryRequest
from cayu.events import Event, EventType
from cayu.runners import LaunchedRunner
from cayu.runners.base import Runner
from cayu.runners.local import LocalRunner
from cayu.tools._runner import InvocationRunnerHandle


class _Upstream:
    def prepare(self, request: Any, *, limits: Any) -> EgressUpstreamOperation:
        del request, limits

        async def send() -> CapturedResponse:
            return CapturedResponse(status_code=200, body=b"{}")

        return EgressUpstreamOperation(send)


class _SlowStore:
    """An event emitter that holds each request event until released."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.received: list[str] = []
        self.stored: list[str] = []
        self.refuse: str | None = None

    async def emit(self, event: Event) -> Event:
        if event.type not in {EventType.EGRESS_REQUEST_AUTHORIZED, EventType.EGRESS_REQUEST_DENIED}:
            return event
        path = event.payload["path"]
        self.received.append(path)
        await self.release.wait()
        if path == self.refuse:
            raise RuntimeError("the store refused the event")
        self.stored.append(path)
        return event


async def _managed(
    emitter: Any, *, runner_factory: Callable[[Any], Any] | None = None
) -> tuple[Runner, Callable[[str], Any]]:
    adapter = _RecordingAdapter("fake", runner_factory=runner_factory)
    factory = _virtual_factory(adapter=adapter, event_emitter=emitter, upstream=_Upstream())
    created = await factory.create(
        EnvironmentFactoryRequest(
            session_id="sess_settle", agent_name="agent", environment_name="egress-env"
        )
    )
    runner = created.environment.runner
    assert runner is not None
    broker, grant = adapter.captured["broker"], adapter.captured["grant"]

    async def request(path: str) -> None:
        await broker.handle_request(_broker_request(grant.presented_value, path))

    return runner, request


def test_settling_waits_for_the_events_of_the_requests_completed_so_far() -> None:
    async def run() -> None:
        store = _SlowStore()
        runner, request = await _managed(store.emit)
        await request("/v1/customers")
        await request("/v1/payouts")  # Denied by the policy, and recorded the same way.

        settled = asyncio.create_task(runner.egress_events_settled())
        await asyncio.sleep(0)
        assert not settled.done() and store.stored == []
        store.release.set()
        await settled
        assert store.stored == ["/v1/customers", "/v1/payouts"]

        await runner.egress_events_settled()  # Nothing left to wait for.
        await runner.close()

    asyncio.run(run())


def test_a_cancelled_wait_leaves_the_events_to_be_emitted() -> None:
    async def run() -> None:
        store = _SlowStore()
        runner, request = await _managed(store.emit)
        await request("/v1/customers")
        waiting = asyncio.create_task(runner.egress_events_settled())
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        store.release.set()
        await runner.egress_events_settled()
        assert store.stored == ["/v1/customers"]
        await runner.close()

    asyncio.run(run())


@pytest.mark.parametrize("failed_before_waiting", [True, False])
def test_settling_says_once_that_an_event_was_lost(failed_before_waiting: bool) -> None:
    async def run() -> None:
        store = _SlowStore()
        store.refuse = "/v1/customers"
        runner, request = await _managed(store.emit)
        await request("/v1/customers")
        await request("/v1/payouts")
        store.release.set()
        if failed_before_waiting:
            while not store.stored:
                await asyncio.sleep(0)
        with pytest.raises(EgressError, match="1 egress request event"):
            await runner.egress_events_settled()
        assert store.stored == ["/v1/payouts"]
        await runner.egress_events_settled()
        await runner.close()

    asyncio.run(run())


def test_settling_does_not_wait_for_requests_that_come_later() -> None:
    async def run() -> None:
        store = _SlowStore()
        runner, request = await _managed(store.emit)
        await request("/v1/customers")
        settled = asyncio.create_task(runner.egress_events_settled())
        while not store.received:
            await asyncio.sleep(0)
        first, store.release = store.release, asyncio.Event()
        await request("/v1/payouts")  # Its event waits for the new release.
        while len(store.received) < 2:
            await asyncio.sleep(0)
        first.set()
        await settled
        assert store.stored == ["/v1/customers"]
        store.release.set()
        await runner.close()

    asyncio.run(run())


def test_a_loss_is_reported_by_each_wait_that_covers_it_and_no_other() -> None:
    async def run() -> None:
        store = _SlowStore()
        store.refuse = "/v1/refunds"
        runner, request = await _managed(store.emit)
        await request("/v1/customers")
        earlier = asyncio.create_task(runner.egress_events_settled())
        while not store.received:
            await asyncio.sleep(0)
        first, store.release = store.release, asyncio.Event()

        # A later request's event is lost before the earlier one is stored.
        await request("/v1/refunds")
        later = [asyncio.create_task(runner.egress_events_settled()) for _ in range(2)]
        while len(store.received) < 2:
            await asyncio.sleep(0)
        store.release.set()
        for _ in range(10):
            await asyncio.sleep(0)
        assert not earlier.done()
        first.set()

        await earlier
        for waiting in later:
            with pytest.raises(EgressError, match="1 egress request event"):
                await waiting
        await runner.egress_events_settled()
        await runner.close()

    asyncio.run(run())


class _Settling(LocalRunner):
    waits = 0

    async def egress_events_settled(self) -> None:
        self.waits += 1


def test_runner_wrappers_forward_the_wait(tmp_path: Path) -> None:
    async def run() -> None:
        inner = _Settling(tmp_path)
        await LaunchedRunner(inner, ("env",)).egress_events_settled()
        handle = InvocationRunnerHandle(inner, redactor_snapshot_provider=lambda: None)
        await handle.egress_events_settled()
        assert inner.waits == 2

        # A runner without virtual egress has nothing to wait for.
        await LocalRunner(tmp_path).egress_events_settled()

    asyncio.run(run())


def test_a_deferred_runner_waits_only_once_its_runner_exists(tmp_path: Path) -> None:
    async def run() -> None:
        live = _Settling(tmp_path)
        current: Runner | None = None
        deferred = DeferredRunner.__new__(DeferredRunner)
        deferred._live = lambda: current  # type: ignore[method-assign]
        await deferred.egress_events_settled()
        assert live.waits == 0
        current = live
        await deferred.egress_events_settled()
        assert live.waits == 1

    asyncio.run(run())


def test_the_managed_runner_names_its_sandbox_and_keeps_provider_handles_private(
    tmp_path: Path,
) -> None:
    class Remote(LocalRunner):
        sandbox_id = "sandbox-under-test"
        sandbox = SimpleNamespace(kill=lambda: None)  # A provider's live handle.

    async def run() -> None:
        async def emitter(event: Event) -> Event:
            return event

        async def remote(request: Any) -> Runner:
            del request
            return Remote(tmp_path)

        async def local(request: Any) -> Runner:
            del request
            return LocalRunner(tmp_path)

        named, _ = await _managed(emitter, runner_factory=remote)
        assert named.sandbox_id == "sandbox-under-test"  # type: ignore[attr-defined]
        with pytest.raises(AttributeError, match="no sandbox record"):
            _ = named.sandbox  # type: ignore[attr-defined]
        await named.close()

        unnamed, _ = await _managed(emitter, runner_factory=local)
        with pytest.raises(AttributeError, match="no sandbox id"):
            _ = unnamed.sandbox_id  # type: ignore[attr-defined]
        await unnamed.close()

    asyncio.run(run())
