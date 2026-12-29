"""Same-process coalescing and concurrent continuation admission race coverage."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from tests.external_wait_support import CONTEXT, Policy, registration, reservation, stores

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.evals.testing import ScriptedModelProvider
from cayu.external_wait_host import ExternalWaitHost
from cayu.external_waits import ExternalEventWaits, ExternalWaitContext
from cayu.providers.base import ModelStreamEvent
from cayu.runtime import _invocation_lifecycle as lifecycle_module
from cayu.runtime._checkpoint_store import runtime_checkpoint_session_store
from cayu.runtime._session_continuation import admit_continuation
from cayu.runtime._session_continuation_owner import SessionContinuationOwner
from cayu.session_external_waits import SessionExternalWaitAdapter
from cayu.sessions._invocation_lifecycle import AdmitInvocationCommand
from cayu.sessions._session_continuation import ContinuationConflict
from cayu.sessions._session_continuation_scope import admission_claim_scope, consumption_scope
from cayu.sessions.external_waits import ExternalEventDelivery, ExternalWaitUnavailable
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.store import SessionStore


class _CountingProvider(ScriptedModelProvider):
    def __init__(self, responses, *, on_stream=None):
        super().__init__(responses)
        self.dispatches = 0
        self._on_stream = on_stream

    @property
    def execution_profile_identity(self):
        from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity

        return ExecutionProfileBehaviorIdentity(
            name="tests:external-wait-continuation-races-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request):
        self.dispatches += 1
        if self._on_stream is not None:
            await self._on_stream(self.dispatches, request)
        async for event in super().stream(request):
            yield event


def _stop_responses(count: int):
    return [[ModelStreamEvent.completed({"finish_reason": "stop"})] for _ in range(count)]


def _build_runtime(store, provider, *, policy=None):
    waits = ExternalEventWaits(store=store, access_policy=Policy() if policy is None else policy)
    waits._owners.observation_timeout = 30.0
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="root", model="model"))
    adapter = SessionExternalWaitAdapter(app, waits)
    adapter._continuation_owners.observation_timeout = 30.0
    return app, waits, adapter


_WORKER: ContextVar[str] = ContextVar("test_continuation_race_worker", default="")


async def _as_worker(name: str, coro):
    token = _WORKER.set(name)
    try:
        return await coro
    finally:
        _WORKER.reset(token)


async def _park_and_deliver(
    adapter: SessionExternalWaitAdapter,
    waits: ExternalEventWaits,
    *,
    scope,
    correlation_key: str,
    session_id: str,
    delivery_id: str = "done",
):
    correlation = await waits.reserve_correlation(
        reservation().model_copy(update={"scope": scope, "correlation_key": correlation_key}),
        context=CONTEXT,
    )
    registered = registration(correlation)
    await waits.register(registered, context=CONTEXT)
    await adapter.run_to_wait(
        RunRequest(
            agent_name="root",
            session_id=session_id,
            messages=[Message.text("user", "submit")],
        ),
        registered,
        context=CONTEXT,
    )
    await waits.deliver(
        ExternalEventDelivery(
            correlation=correlation,
            delivery_id=delivery_id,
            payload_json='{"ok": true}',
        ),
        context=CONTEXT,
    )
    return correlation, registered


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_same_process_retry_coalesces_slow_continuation(backend, tmp_path, request, monkeypatch):
    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store, _reopen):
            entered = asyncio.Event()
            release = asyncio.Event()

            async def on_stream(dispatch_num, _req):
                if dispatch_num == 3:
                    entered.set()
                    await release.wait()

            provider = _CountingProvider(_stop_responses(6), on_stream=on_stream)
            app, waits, adapter = _build_runtime(store, provider)

            original_resume = app._resume_private
            resume_calls = 0

            def counted_resume(*args, **kwargs):
                nonlocal resume_calls
                resume_calls += 1
                return original_resume(*args, **kwargs)

            monkeypatch.setattr(app, "_resume_private", counted_resume)

            scope = reservation().scope
            try:
                corr_a, reg_a = await _park_and_deliver(
                    adapter,
                    waits,
                    scope=scope,
                    correlation_key="a-slow",
                    session_id="race-slow-" + uuid4().hex,
                )
                corr_b, _reg_b = await _park_and_deliver(
                    adapter,
                    waits,
                    scope=scope,
                    correlation_key="b-fast",
                    session_id="race-fast-" + uuid4().hex,
                )

                # Keep latch generous under slow DB load, then use a short timeout only
                # for a-slow's service() calls so the first call and its retry time out
                # cleanly while b-fast always gets the full timeout.
                original_service = SessionContinuationOwner.service
                first_service_call = True
                in_host_slow = False

                async def timed_service(self, *args, **kwargs):
                    nonlocal first_service_call
                    if first_service_call:
                        first_service_call = False
                        adapter._continuation_owners.observation_timeout = 0.5
                    elif in_host_slow:
                        adapter._continuation_owners.observation_timeout = 0.2
                    else:
                        adapter._continuation_owners.observation_timeout = 30.0
                    try:
                        return await original_service(self, *args, **kwargs)
                    finally:
                        adapter._continuation_owners.observation_timeout = 30.0

                monkeypatch.setattr(SessionContinuationOwner, "service", timed_service)
                with pytest.raises(
                    ExternalWaitUnavailable, match="External continuation remains pending"
                ):
                    await adapter.service_wait(reg_a, context=CONTEXT)

                await asyncio.wait_for(entered.wait(), 30.0)
                assert resume_calls == 1

                # A same-process retry via ExternalWaitHost must join the in-flight
                # continuation rather than launching a second resume, and still settle
                # independent waits on the same page.
                host = ExternalWaitHost(adapter, context=CONTEXT)
                original_service_row = host.service_row

                async def scoped_service_row(row):
                    nonlocal in_host_slow
                    in_host_slow = row.correlation.request.correlation_key == "a-slow"
                    try:
                        return await original_service_row(row)
                    finally:
                        in_host_slow = False

                monkeypatch.setattr(host, "service_row", scoped_service_row)
                page = await host.service_once(scope=scope, source="renderer")
                assert page.failures == ()
                assert page.pending == ("a-slow",)
                assert page.settled == ("b-fast",)
                assert resume_calls == 2  # 1 for a-slow (joined), 1 for b-fast

                # Release the slow continuation while a direct retry joins it.
                adapter._continuation_owners.observation_timeout = 30.0
                retry_task = asyncio.create_task(adapter.service_wait(reg_a, context=CONTEXT))
                await asyncio.sleep(0.01)
                release.set()
                receipt = await asyncio.wait_for(retry_task, 30.0)
                assert not receipt.wait.pending_handoff
                assert resume_calls == 2
                assert provider.dispatches == 4

                snap_a = await waits.inspect(corr_a, context=CONTEXT)
                snap_b = await waits.inspect(corr_b, context=CONTEXT)
                assert snap_a.handoff == "settled"
                assert snap_b.handoff == "settled"
            finally:
                release.set()
                await app.aclose()
                await waits.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_concurrent_claim_commit_to_readback_consumed_race(backend, tmp_path, request, monkeypatch):
    """W1 finalizes CONSUMED between W2's claim commit and its post-commit readback."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            session_a = "race-readback-" + uuid4().hex
            w1_prepared = asyncio.Event()
            w2_prepared = asyncio.Event()
            w1_claimed = asyncio.Event()
            w2_after_claim_commit = asyncio.Event()
            w1_finalized = asyncio.Event()

            store_cls = type(store1)
            original_consume = store_cls.consume_continuation
            original_claim = SessionStore._claim_continuation_admission
            original_finalize = SessionStore._finalize_continuation_admission
            original_load_ticket = store_cls.load_continuation_ticket
            w2_in_claim_readback = False

            async def hooked_consume(self, consumption):
                if consumption.ticket.session_id == session_a:
                    if _WORKER.get() == "w1":
                        result = await original_consume(self, consumption)
                        w1_prepared.set()
                        await asyncio.wait_for(w2_prepared.wait(), 30.0)
                        return result
                    if _WORKER.get() == "w2":
                        await asyncio.wait_for(w1_prepared.wait(), 30.0)
                        result = await original_consume(self, consumption)
                        w2_prepared.set()
                        return result
                return await original_consume(self, consumption)

            async def hooked_claim(self, consumption):
                nonlocal w2_in_claim_readback
                if consumption.ticket.session_id == session_a:
                    if _WORKER.get() == "w1":
                        result = await original_claim(self, consumption)
                        w1_claimed.set()
                        await asyncio.wait_for(w2_after_claim_commit.wait(), 30.0)
                        return result
                    if _WORKER.get() == "w2":
                        await asyncio.wait_for(w1_claimed.wait(), 30.0)
                        w2_in_claim_readback = True
                        try:
                            return await original_claim(self, consumption)
                        finally:
                            w2_in_claim_readback = False
                return await original_claim(self, consumption)

            async def hooked_load_ticket(self, *args, **kwargs):
                if _WORKER.get() == "w2" and w2_in_claim_readback:
                    w2_after_claim_commit.set()
                    await asyncio.wait_for(w1_finalized.wait(), 30.0)
                return await original_load_ticket(self, *args, **kwargs)

            async def hooked_finalize(self, consumption, command=None):
                result = await original_finalize(self, consumption, command)
                if _WORKER.get() == "w1" and consumption.ticket.session_id == session_a:
                    w1_finalized.set()
                return result

            monkeypatch.setattr(store_cls, "consume_continuation", hooked_consume)
            monkeypatch.setattr(SessionStore, "_claim_continuation_admission", hooked_claim)
            monkeypatch.setattr(store_cls, "load_continuation_ticket", hooked_load_ticket)
            monkeypatch.setattr(SessionStore, "_finalize_continuation_admission", hooked_finalize)

            try:
                corr_a, reg_a = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="a-race",
                    session_id=session_a,
                )
                corr_b, _reg_b = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="b-other",
                    session_id="race-other-" + uuid4().hex,
                )

                host2 = ExternalWaitHost(adapter2, context=CONTEXT)
                t1 = asyncio.create_task(
                    _as_worker("w1", adapter1.service_wait(reg_a, context=CONTEXT))
                )
                t2 = asyncio.create_task(
                    _as_worker("w2", host2.service_once(scope=scope, source="renderer"))
                )
                receipt1, page2 = await asyncio.wait_for(asyncio.gather(t1, t2), 30.0)

                assert not receipt1.wait.pending_handoff
                assert page2.failures == ()
                assert "a-race" in page2.settled
                assert "b-other" in page2.settled
                # Exact turn count: 2 initial (provider1) + 1 resumed for a-race (provider1)
                # + 1 resumed for b-other (provider2) = 4 total.
                assert provider1.dispatches + provider2.dispatches == 4
                assert (await waits1.inspect(corr_a, context=CONTEXT)).handoff == "settled"
                assert (await waits1.inspect(corr_b, context=CONTEXT)).handoff == "settled"
            finally:
                w1_prepared.set()
                w2_prepared.set()
                w1_claimed.set()
                w2_after_claim_commit.set()
                w1_finalized.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_concurrent_consume_to_claim_admitted_race(backend, tmp_path, request, monkeypatch):
    """W1 finalizes admitted between W2's consume_continuation and _claim_continuation_admission."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w1_prepared = asyncio.Event()
            w2_prepared = asyncio.Event()
            w1_finalized = asyncio.Event()

            store_cls = type(store1)
            original_consume = store_cls.consume_continuation
            original_finalize = SessionStore._finalize_continuation_admission

            async def hooked_consume(self, consumption):
                if _WORKER.get() == "w1":
                    result = await original_consume(self, consumption)
                    w1_prepared.set()
                    await asyncio.wait_for(w2_prepared.wait(), 30.0)
                    return result
                if _WORKER.get() == "w2":
                    await asyncio.wait_for(w1_prepared.wait(), 30.0)
                    result = await original_consume(self, consumption)
                    w2_prepared.set()
                    await asyncio.wait_for(w1_finalized.wait(), 30.0)
                    return result
                return await original_consume(self, consumption)

            async def hooked_finalize(self, consumption, command=None):
                result = await original_finalize(self, consumption, command)
                if _WORKER.get() == "w1":
                    w1_finalized.set()
                return result

            monkeypatch.setattr(store_cls, "consume_continuation", hooked_consume)
            monkeypatch.setattr(SessionStore, "_finalize_continuation_admission", hooked_finalize)

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="consume-to-claim",
                    session_id="race-c2c-" + uuid4().hex,
                )
                t1 = asyncio.create_task(
                    _as_worker("w1", adapter1.service_wait(reg, context=CONTEXT))
                )
                t2 = asyncio.create_task(
                    _as_worker("w2", adapter2.service_wait(reg, context=CONTEXT))
                )
                r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), 30.0)
                assert r1.wait.handoff == "settled"
                assert r2.wait.handoff == "settled"
                assert provider1.dispatches == 2
                assert provider2.dispatches == 0
                assert (await waits1.inspect(corr, context=CONTEXT)).handoff == "settled"
            finally:
                w1_prepared.set()
                w2_prepared.set()
                w1_finalized.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("w1_finalizes_first", [False, True])
def test_concurrent_service_release_after_commit_race(
    backend, w1_finalizes_first, tmp_path, request, monkeypatch
):
    """W1 commits admission (and optionally finalizes) before W2 releases W1's claim in _service."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w1_claimed = asyncio.Event()
            w2_about_to_release = asyncio.Event()
            w1_ready = asyncio.Event()

            original_claim = SessionStore._claim_continuation_admission
            original_release = SessionStore._release_continuation_admission_claim
            original_apply = lifecycle_module.apply_invocation_lifecycle_command
            original_finalize = SessionStore._finalize_continuation_admission

            async def hooked_claim(self, consumption):
                result = await original_claim(self, consumption)
                if _WORKER.get() == "w1":
                    w1_claimed.set()
                    await asyncio.wait_for(w2_about_to_release.wait(), 30.0)
                return result

            async def hooked_apply(store, command):
                result = await original_apply(store, command)
                if (
                    _WORKER.get() == "w1"
                    and type(command) is AdmitInvocationCommand
                    and not w1_finalizes_first
                ):
                    w1_ready.set()
                return result

            async def hooked_finalize(self, consumption, command=None):
                if _WORKER.get() == "w1" and not w1_finalizes_first:
                    await asyncio.sleep(0.05)
                result = await original_finalize(self, consumption, command)
                if _WORKER.get() == "w1" and w1_finalizes_first:
                    w1_ready.set()
                return result

            async def hooked_release(self, consumption):
                if _WORKER.get() == "w2":
                    w2_about_to_release.set()
                    await asyncio.wait_for(w1_ready.wait(), 30.0)
                return await original_release(self, consumption)

            monkeypatch.setattr(SessionStore, "_claim_continuation_admission", hooked_claim)
            monkeypatch.setattr(
                lifecycle_module, "apply_invocation_lifecycle_command", hooked_apply
            )
            monkeypatch.setattr(SessionStore, "_finalize_continuation_admission", hooked_finalize)
            monkeypatch.setattr(
                SessionStore, "_release_continuation_admission_claim", hooked_release
            )

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="service-release-race",
                    session_id="race-srel-" + uuid4().hex,
                )
                t1 = asyncio.create_task(
                    _as_worker("w1", adapter1.service_wait(reg, context=CONTEXT))
                )
                await asyncio.wait_for(w1_claimed.wait(), 30.0)
                t2 = asyncio.create_task(
                    _as_worker("w2", adapter2.service_wait(reg, context=CONTEXT))
                )
                r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), 30.0)
                assert r1.wait.handoff == "settled"
                assert r2.wait.handoff == "settled"
                assert provider1.dispatches + provider2.dispatches == 2
                assert (await waits1.inspect(corr, context=CONTEXT)).handoff == "settled"
            finally:
                w1_claimed.set()
                w2_about_to_release.set()
                w1_ready.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("w2_progress", ["claimed", "applied", "finalized"])
def test_concurrent_claim_replacement_before_apply_race(
    backend, w2_progress, tmp_path, request, monkeypatch
):
    """W2 releases W1's live claim C1 and claims C2 before W1 calls apply."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w1_claimed = asyncio.Event()
            w2_reached_point = asyncio.Event()
            w1_done = asyncio.Event()

            original_claim = SessionStore._claim_continuation_admission
            original_apply = lifecycle_module.apply_invocation_lifecycle_command
            original_finalize = SessionStore._finalize_continuation_admission

            async def hooked_claim(self, consumption):
                result = await original_claim(self, consumption)
                if _WORKER.get() == "w1":
                    w1_claimed.set()
                    await asyncio.wait_for(w2_reached_point.wait(), 30.0)
                elif _WORKER.get() == "w2" and w2_progress == "claimed":
                    w2_reached_point.set()
                    await asyncio.wait_for(w1_done.wait(), 30.0)
                return result

            async def hooked_apply(store, command):
                result = await original_apply(store, command)
                if (
                    _WORKER.get() == "w2"
                    and type(command) is AdmitInvocationCommand
                    and w2_progress == "applied"
                ):
                    w2_reached_point.set()
                    await asyncio.wait_for(w1_done.wait(), 30.0)
                return result

            async def hooked_finalize(self, consumption, command=None):
                result = await original_finalize(self, consumption, command)
                if _WORKER.get() == "w2" and w2_progress == "finalized":
                    w2_reached_point.set()
                return result

            monkeypatch.setattr(SessionStore, "_claim_continuation_admission", hooked_claim)
            monkeypatch.setattr(
                lifecycle_module, "apply_invocation_lifecycle_command", hooked_apply
            )
            monkeypatch.setattr(SessionStore, "_finalize_continuation_admission", hooked_finalize)

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="claim-replaced-" + w2_progress,
                    session_id="race-crepl-" + uuid4().hex,
                )

                async def run_w1():
                    try:
                        return await _as_worker("w1", adapter1.service_wait(reg, context=CONTEXT))
                    finally:
                        w1_done.set()

                t1 = asyncio.create_task(run_w1())
                await asyncio.wait_for(w1_claimed.wait(), 30.0)
                t2 = asyncio.create_task(
                    _as_worker("w2", adapter2.service_wait(reg, context=CONTEXT))
                )

                if w2_progress == "claimed":
                    # W1 sees its claim replaced before commit -> pending (not conflict),
                    # while W2 completes and settles the wait cleanly.
                    with pytest.raises(ExternalWaitUnavailable):
                        await asyncio.wait_for(t1, 30.0)
                    r2 = await asyncio.wait_for(t2, 30.0)
                    assert r2.wait.handoff == "settled"
                else:
                    # W2 already committed admission with C2; W1 replays admission and
                    # finalizes/reconciles cleanly without ContinuationConflict.
                    r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), 30.0)
                    assert r1.wait.handoff == "settled"
                    assert r2.wait.handoff == "settled"

                assert provider1.dispatches + provider2.dispatches == 2
                assert (await waits1.inspect(corr, context=CONTEXT)).handoff == "settled"
            finally:
                w1_claimed.set()
                w2_reached_point.set()
                w1_done.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_concurrent_claim_released_between_commit_and_readback_race(
    backend, tmp_path, request, monkeypatch
):
    """W2's claim is released between its claim commit and post-commit readback."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w2_in_claim_readback = False
            w2_at_readback = asyncio.Event()
            w1_released = asyncio.Event()

            store_cls = type(store1)
            original_claim = SessionStore._claim_continuation_admission
            original_load_ticket = store_cls.load_continuation_ticket
            claim_ref: list = []

            async def hooked_claim(self, consumption):
                nonlocal w2_in_claim_readback
                if _WORKER.get() == "w2":
                    w2_in_claim_readback = True
                    try:
                        return await original_claim(self, consumption)
                    finally:
                        w2_in_claim_readback = False
                return await original_claim(self, consumption)

            async def hooked_load_ticket(self, *args, **kwargs):
                nonlocal w2_in_claim_readback
                if _WORKER.get() == "w2" and w2_in_claim_readback:
                    w2_in_claim_readback = False
                    # Read the just-committed claim using store1, then release it
                    # before store2 performs its post-commit readback.
                    committed = await original_load_ticket(store1, *args, **kwargs)
                    assert committed is not None and committed.consumption is not None
                    claim_ref.append(committed.consumption)
                    w2_at_readback.set()
                    await asyncio.wait_for(w1_released.wait(), 30.0)
                return await original_load_ticket(self, *args, **kwargs)

            monkeypatch.setattr(SessionStore, "_claim_continuation_admission", hooked_claim)
            monkeypatch.setattr(store_cls, "load_continuation_ticket", hooked_load_ticket)

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="claim-released-readback",
                    session_id="race-clrel-" + uuid4().hex,
                )
                t2 = asyncio.create_task(
                    _as_worker("w2", adapter2.service_wait(reg, context=CONTEXT))
                )
                await asyncio.wait_for(w2_at_readback.wait(), 30.0)
                with consumption_scope(claim_ref[0]):
                    await store1._release_continuation_admission_claim(claim_ref[0])
                w1_released.set()

                with pytest.raises(ExternalWaitUnavailable):
                    await asyncio.wait_for(t2, 30.0)

                # A retry must now settle cleanly without any conflict.
                receipt = await adapter1.service_wait(reg, context=CONTEXT)
                assert receipt.wait.handoff == "settled"
                assert provider1.dispatches + provider2.dispatches == 2
                assert (await waits1.inspect(corr, context=CONTEXT)).handoff == "settled"
            finally:
                w2_at_readback.set()
                w1_released.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_concurrent_turn_completes_before_competing_prepare_resume_race(
    backend, tmp_path, request, monkeypatch
):
    """W1 completes the whole turn between W2's _read_service_record and app._resume_private."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w2_read_service = asyncio.Event()
            w1_finished = asyncio.Event()

            original_read_service = SessionContinuationOwner._read_service_record
            paused_once = False

            async def hooked_read_service(self, service, service_digest):
                nonlocal paused_once
                result = await original_read_service(self, service, service_digest)
                if _WORKER.get() == "w2" and not paused_once:
                    paused_once = True
                    w2_read_service.set()
                    await asyncio.wait_for(w1_finished.wait(), 30.0)
                return result

            monkeypatch.setattr(
                SessionContinuationOwner, "_read_service_record", hooked_read_service
            )

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="completed-before-resume",
                    session_id="race-comp-" + uuid4().hex,
                )
                t2 = asyncio.create_task(
                    _as_worker("w2", adapter2.service_wait(reg, context=CONTEXT))
                )
                await asyncio.wait_for(w2_read_service.wait(), 30.0)

                r1 = await adapter1.service_wait(reg, context=CONTEXT)
                assert r1.wait.handoff == "settled"
                w1_finished.set()

                r2 = await asyncio.wait_for(t2, 30.0)
                assert r2.wait.handoff == "settled"
                assert provider1.dispatches == 2
                assert provider2.dispatches == 0
                assert (await waits1.inspect(corr, context=CONTEXT)).handoff == "settled"
            finally:
                w2_read_service.set()
                w1_finished.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_latch_continuation_idempotent_after_concurrent_consumption(
    backend, tmp_path, request, monkeypatch
):
    """latch_continuation returns an identical committed latch even after run_epoch advanced."""

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            provider1 = _CountingProvider(_stop_responses(4))
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w2_at_publish = asyncio.Event()
            w1_finished = asyncio.Event()
            original_publish = SessionStore._publish_continuation_operation
            paused_once = False

            async def hooked_publish(
                self, session_id, *, idempotency_key, operation_transform, events
            ):
                nonlocal paused_once
                if _WORKER.get() == "w2" and not paused_once:
                    paused_once = True
                    w2_at_publish.set()
                    await asyncio.wait_for(w1_finished.wait(), 30.0)
                return await original_publish(
                    self,
                    session_id,
                    idempotency_key=idempotency_key,
                    operation_transform=operation_transform,
                    events=events,
                )

            monkeypatch.setattr(SessionStore, "_publish_continuation_operation", hooked_publish)

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="latch-toctou",
                    session_id="race-latch-" + uuid4().hex,
                )
                t2 = asyncio.create_task(
                    _as_worker("w2", adapter2.service_wait(reg, context=CONTEXT))
                )
                await asyncio.wait_for(w2_at_publish.wait(), 30.0)

                r1 = await adapter1.service_wait(reg, context=CONTEXT)
                assert r1.wait.handoff == "settled"
                w1_finished.set()

                r2 = await asyncio.wait_for(t2, 30.0)
                assert r2.wait.handoff == "settled"
                assert provider1.dispatches == 2
                assert provider2.dispatches == 0
                assert (await waits1.inspect(corr, context=CONTEXT)).handoff == "settled"
            finally:
                w2_at_publish.set()
                w1_finished.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize(
    "crash_point", ["after_prepare", "after_claim", "after_apply", "after_finalize"]
)
def test_crash_between_continuation_writes_recovers_cleanly(
    backend, crash_point, tmp_path, request, monkeypatch
):
    """A worker killed between any two durable continuation writes recovers on reopen."""

    class _SimulatedCrash(RuntimeError):
        pass

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            provider1 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            scope = reservation().scope

            store_cls = type(store1)
            original_consume = store_cls.consume_continuation
            original_claim = SessionStore._claim_continuation_admission
            original_apply = lifecycle_module.apply_invocation_lifecycle_command
            original_finalize = SessionStore._finalize_continuation_admission

            async def crashing_consume(self, consumption):
                result = await original_consume(self, consumption)
                if self is store1 and crash_point == "after_prepare":
                    raise _SimulatedCrash("killed after prepare")
                return result

            async def crashing_claim(self, consumption):
                result = await original_claim(self, consumption)
                if self is store1 and crash_point == "after_claim":
                    raise _SimulatedCrash("killed after claim")
                return result

            async def crashing_apply(store, command):
                result = await original_apply(store, command)
                if type(command) is AdmitInvocationCommand and crash_point == "after_apply":
                    raise _SimulatedCrash("killed after apply")
                return result

            async def crashing_finalize(self, consumption, command=None):
                result = await original_finalize(self, consumption, command)
                if self is store1 and crash_point == "after_finalize":
                    raise _SimulatedCrash("killed after finalize")
                return result

            monkeypatch.setattr(store_cls, "consume_continuation", crashing_consume)
            monkeypatch.setattr(SessionStore, "_claim_continuation_admission", crashing_claim)
            monkeypatch.setattr(
                lifecycle_module, "apply_invocation_lifecycle_command", crashing_apply
            )
            monkeypatch.setattr(SessionStore, "_finalize_continuation_admission", crashing_finalize)

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="crash-" + crash_point,
                    session_id="race-crash-" + uuid4().hex,
                )
                with pytest.raises((ExternalWaitUnavailable, _SimulatedCrash)):
                    await adapter1.service_wait(reg, context=CONTEXT)
            finally:
                await app1.aclose()
                await waits1.aclose()

            # Restore hooks and reopen a fresh runtime against the same durable store.
            monkeypatch.undo()
            store2 = reopen()
            provider2 = _CountingProvider(_stop_responses(4))
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            try:
                if crash_point == "after_apply":
                    # Session admission already committed while the continuation ticket
                    # remained WAITING/prepared; service_wait reconciles CONSUMED and
                    # settles the handoff without creating a second invocation.
                    receipt = await adapter2.service_wait(reg, context=CONTEXT)
                    assert receipt.wait.handoff == "settled"
                else:
                    host2 = ExternalWaitHost(adapter2, context=CONTEXT)
                    page = await host2.service_once(scope=scope, source="renderer")
                    assert page.failures == ()
                    assert page.pending == ()
                    assert page.settled == ("crash-" + crash_point,)
                assert (await waits2.inspect(corr, context=CONTEXT)).handoff == "settled"
                if crash_point in {"after_prepare", "after_claim"}:
                    assert provider1.dispatches == 1
                    assert provider2.dispatches == 1
                else:
                    # Admission already committed before crash; reconciliation settles
                    # without creating a second invocation.
                    assert provider1.dispatches == 1
                    assert provider2.dispatches == 0
            finally:
                await app2.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


def test_real_permission_error_still_propagates_on_service_and_host():
    async def scenario():
        store = InMemorySessionStore()
        policy = Policy()
        provider = _CountingProvider(_stop_responses(4))
        app, waits, adapter = _build_runtime(store, provider, policy=policy)
        scope = reservation().scope
        try:
            _corr, reg = await _park_and_deliver(
                adapter,
                waits,
                scope=scope,
                correlation_key="perm-check",
                session_id="race-perm-" + uuid4().hex,
            )
            denied = ExternalWaitContext(principal="unprivileged")
            with pytest.raises(PermissionError):
                await adapter.service_wait(reg, context=denied)

            # A policy that allows list/read but denies service must still abort service_once.
            class ReadOnlyPolicy(Policy):
                def authorize(self, context, *, scope, source, action):
                    if action == "service":
                        return False
                    return super().authorize(context, scope=scope, source=source, action=action)

            ro_waits = ExternalEventWaits(store=store, access_policy=ReadOnlyPolicy())
            ro_adapter = SessionExternalWaitAdapter(app, ro_waits)
            host = ExternalWaitHost(ro_adapter, context=CONTEXT)
            with pytest.raises(PermissionError):
                await host.service_once(scope=scope, source="renderer")
            await ro_waits.aclose()
        finally:
            await app.aclose()
            await waits.aclose()

    asyncio.run(scenario())


def test_direct_store_claim_finalize_and_scope_still_require_authority():
    async def scenario():
        store = InMemorySessionStore()
        provider = _CountingProvider(_stop_responses(4))
        app, waits, adapter = _build_runtime(store, provider)
        scope = reservation().scope
        try:
            corr, reg = await _park_and_deliver(
                adapter,
                waits,
                scope=scope,
                correlation_key="scope-auth",
                session_id="race-auth-" + uuid4().hex,
            )
            await adapter.service_wait(reg, context=CONTEXT)
            retained = await store._read_external_wait(
                corr.request.scope, corr.request.correlation_key
            )
            assert retained is not None and retained.continuation is not None
            native = await store.load_continuation_ticket(
                retained.continuation.intent.session_id,
                registration_key=retained.continuation.intent.registration_key,
                session_instance_id=retained.continuation.intent.session_instance_id,
            )
            assert native is not None and native.consumption is not None
            consumed = native.consumption
            prepared_like = consumed.model_copy(
                update={
                    "ticket": consumed.ticket.model_copy(
                        update={"state": "WAITING", "revision": consumed.ticket.revision - 1}
                    ),
                    "receipt_stage": "prepared",
                    "admission_claimed": False,
                    "admission_claim_id": None,
                }
            )

            # Direct calls without consumption_scope must still raise PermissionError.
            with pytest.raises(
                PermissionError, match="Continuation consumption requires runtime admission"
            ):
                await store._claim_continuation_admission(prepared_like)

            with pytest.raises(
                PermissionError, match="Continuation consumption requires runtime admission"
            ):
                await store._finalize_continuation_admission(consumed)

            with (
                pytest.raises(
                    PermissionError, match="Continuation consumption requires runtime admission"
                ),
                admission_claim_scope(consumed),
            ):
                pass

            # Mismatched consumption_scope must still raise PermissionError.
            with (
                consumption_scope(prepared_like),
                pytest.raises(
                    PermissionError, match="Continuation consumption requires runtime admission"
                ),
                admission_claim_scope(consumed),
            ):
                pass

            # Mismatched continuation_id on an already-admitted record must still conflict.
            mismatched = prepared_like.model_copy(
                update={"continuation_id": prepared_like.continuation_id + ":other"}
            )
            with consumption_scope(mismatched):
                with pytest.raises(ContinuationConflict):
                    await store._claim_continuation_admission(mismatched)
                with pytest.raises(ContinuationConflict):
                    await store._finalize_continuation_admission(
                        mismatched.model_copy(
                            update={
                                "receipt_stage": "admitted",
                                "admission_claimed": True,
                                "admission_claim_id": consumed.admission_claim_id,
                            }
                        )
                    )
        finally:
            await app.aclose()
            await waits.aclose()

    asyncio.run(scenario())


def test_real_lifecycle_conflict_with_active_claim_still_raises_conflict(monkeypatch):
    """A genuine lifecycle ContinuationConflict while our own claim is active must not become pending."""

    async def scenario():
        store = InMemorySessionStore()
        provider = _CountingProvider(_stop_responses(4))
        app, waits, adapter = _build_runtime(store, provider)
        scope = reservation().scope
        try:
            corr, reg = await _park_and_deliver(
                adapter,
                waits,
                scope=scope,
                correlation_key="real-conflict",
                session_id="race-real-conflict-" + uuid4().hex,
            )

            captured: list[tuple] = []
            original_admit = admit_continuation

            async def capture_and_fail(admit_store, consumption, command):
                captured.append((admit_store, consumption, command))
                raise RuntimeError("stop-before-admit")

            monkeypatch.setattr(
                "cayu.runtime._session_continuation_owner.admit_continuation",
                capture_and_fail,
            )
            with pytest.raises(ExternalWaitUnavailable):
                await adapter.service_wait(reg, context=CONTEXT)
            assert len(captured) == 1
            _, consumption, command = captured[0]

            monkeypatch.undo()

            async def real_lifecycle_conflict(admit_store, cmd):
                raise ContinuationConflict("Real lifecycle fence conflict.")

            monkeypatch.setattr(
                lifecycle_module, "apply_invocation_lifecycle_command", real_lifecycle_conflict
            )
            with (
                consumption_scope(consumption),
                pytest.raises(ContinuationConflict, match="Real lifecycle fence conflict"),
            ):
                await original_admit(runtime_checkpoint_session_store(store), consumption, command)

            # And on a retired/excluded continuation, claim must still raise ContinuationConflict.
            monkeypatch.undo()
            corr_retired, reg_retired = await _park_and_deliver(
                adapter,
                waits,
                scope=scope,
                correlation_key="retired-conflict",
                session_id="race-retired-" + uuid4().hex,
            )
            await adapter.retire_execution(reg_retired, operation_key="retire-now", context=CONTEXT)
            assert (await waits.inspect(corr_retired, context=CONTEXT)).handoff == "excluded"
            retained_retired = await store._read_external_wait(
                corr_retired.request.scope, corr_retired.request.correlation_key
            )
            assert retained_retired is not None and retained_retired.continuation is not None
            native_retired = await store.load_continuation_ticket(
                retained_retired.continuation.intent.session_id,
                registration_key=retained_retired.continuation.intent.registration_key,
                session_instance_id=retained_retired.continuation.intent.session_instance_id,
            )
            assert native_retired is not None and native_retired.ticket.state == "RETIRED"
            # Attempting to claim a continuation with a different/excluded stage must conflict.
            retired_consumption = consumption.model_copy(
                update={
                    "ticket": native_retired.ticket.model_copy(
                        update={"state": "WAITING", "revision": native_retired.ticket.revision - 1}
                    ),
                    "latch": consumption.latch.model_copy(
                        update={
                            "ticket": native_retired.ticket.model_copy(
                                update={
                                    "state": "WAITING",
                                    "revision": native_retired.ticket.revision - 1,
                                }
                            )
                        }
                    ),
                }
            )
            with consumption_scope(retired_consumption), pytest.raises(ContinuationConflict):
                await store._claim_continuation_admission(retired_consumption)
            assert (await waits.inspect(corr, context=CONTEXT)).pending_handoff
        finally:
            await app.aclose()
            await waits.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_service_owned_replayed_admission_reports_dispatched_false(
    backend, tmp_path, request, monkeypatch
):
    """A worker replaying an in-flight admission via _service_owned gets dispatched=False."""
    from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
    from cayu.runtime._external_wait_settlement import settlement_scope
    from cayu.sessions._external_wait_records import elected_external_latch
    from cayu.sessions._session_continuation import ContinuationService
    from cayu.sessions.external_waits import external_wait_digest

    async def scenario():
        async with stores(backend, tmp_path, request, [datetime.now(UTC)]) as (store1, reopen):
            store2 = reopen()
            w1_in_model = asyncio.Event()
            release_w1_model = asyncio.Event()

            async def on_w1_stream(dispatch_num, _req):
                if dispatch_num == 2:
                    w1_in_model.set()
                    await asyncio.wait_for(release_w1_model.wait(), 30.0)

            provider1 = _CountingProvider(_stop_responses(4), on_stream=on_w1_stream)
            provider2 = _CountingProvider(_stop_responses(4))
            app1, waits1, adapter1 = _build_runtime(store1, provider1)
            app2, waits2, adapter2 = _build_runtime(store2, provider2)
            scope = reservation().scope

            w1_prepared = asyncio.Event()
            w2_prepared = asyncio.Event()
            w1_finalized = asyncio.Event()

            store_cls = type(store1)
            original_consume = store_cls.consume_continuation
            original_finalize = SessionStore._finalize_continuation_admission

            async def hooked_consume(self, consumption):
                if _WORKER.get() == "w1":
                    result = await original_consume(self, consumption)
                    w1_prepared.set()
                    await asyncio.wait_for(w2_prepared.wait(), 30.0)
                    return result
                if _WORKER.get() == "w2":
                    await asyncio.wait_for(w1_prepared.wait(), 30.0)
                    result = await original_consume(self, consumption)
                    w2_prepared.set()
                    await asyncio.wait_for(w1_finalized.wait(), 30.0)
                    return result
                return await original_consume(self, consumption)

            async def hooked_finalize(self, consumption, command=None):
                result = await original_finalize(self, consumption, command)
                if _WORKER.get() == "w1":
                    w1_finalized.set()
                return result

            monkeypatch.setattr(store_cls, "consume_continuation", hooked_consume)
            monkeypatch.setattr(SessionStore, "_finalize_continuation_admission", hooked_finalize)

            try:
                corr, reg = await _park_and_deliver(
                    adapter1,
                    waits1,
                    scope=scope,
                    correlation_key="replayed-dispatched-flag",
                    session_id="race-dispatched-" + uuid4().hex,
                )
                await waits1.project(reg, context=CONTEXT)
                retained = await store1._read_external_wait(
                    corr.request.scope, corr.request.correlation_key
                )
                assert retained is not None and retained.continuation is not None
                native = await store1.load_continuation_ticket(
                    retained.continuation.intent.session_id,
                    registration_key=retained.continuation.intent.registration_key,
                    session_instance_id=retained.continuation.intent.session_instance_id,
                )
                assert native is not None
                from cayu.runtime import _model_completion_publication

                checkpoint = await app1._session_engine.session_store.load_checkpoint(
                    retained.continuation.intent.session_id
                )
                pointer = _model_completion_publication.model_step_publication_from_checkpoint(
                    checkpoint
                )
                assert pointer is not None
                latch = elected_external_latch(retained)
                service = ContinuationService(
                    ticket=native.ticket,
                    latch=latch,
                    continuation_id="external-service:" + external_wait_digest(reg),
                    mode="inline",
                    accepted_at=latch.accepted_at,
                )
                cmd = waits1._command(
                    "prepare_service",
                    corr,
                    registration=reg,
                    continuation=retained.continuation,
                    service=service,
                    service_stage_id=pointer.stage_id,
                )
                with settlement_scope(cmd):
                    retained = await waits1._mutate(cmd)
                assert retained.service is not None

                boundary1 = _ExternalExecutionToWait(
                    waits1,
                    reg,
                    CONTEXT,
                    invocation_store=app1._session_engine.session_store,
                    continuation_owners=adapter1._continuation_owners,
                )
                boundary2 = _ExternalExecutionToWait(
                    waits2,
                    reg,
                    CONTEXT,
                    invocation_store=app2._session_engine.session_store,
                    continuation_owners=adapter2._continuation_owners,
                )
                await boundary1.owner.latch(retained.service.latch)
                req1 = await boundary1.service_request(retained, retained.service_stage_id)
                req2 = await boundary2.service_request(retained, retained.service_stage_id)

                t1 = asyncio.create_task(
                    _as_worker(
                        "w1",
                        boundary1.owner._service_owned(
                            app1, req1, retained.service, participant_context=None
                        ),
                    )
                )
                t2 = asyncio.create_task(
                    _as_worker(
                        "w2",
                        boundary2.owner._service_owned(
                            app2, req2, retained.service, participant_context=None
                        ),
                    )
                )

                # Wait until W1 is in-flight inside the model turn; W2 must return
                # promptly with dispatched=False while W1 is still running.
                await asyncio.wait_for(w1_in_model.wait(), 30.0)
                result2 = await asyncio.wait_for(t2, 30.0)
                assert result2.dispatched is False
                assert result2.record.ticket.state == "CONSUMED"
                assert not t1.done()

                release_w1_model.set()
                result1 = await asyncio.wait_for(t1, 30.0)
                assert result1.dispatched is True
                assert result1.record.ticket.state == "CONSUMED"
                assert provider1.dispatches == 2
                assert provider2.dispatches == 0
            finally:
                w1_prepared.set()
                w2_prepared.set()
                w1_finalized.set()
                release_w1_model.set()
                await app1.aclose()
                await app2.aclose()
                await waits1.aclose()
                await waits2.aclose()

    asyncio.run(scenario())


def test_shared_owners_observation_timeout_not_mutated():
    """Passing a shared _MutationOwners with an override must not mutate the shared timeout."""
    from cayu.collaboration._capabilities import CapabilityDescriptor
    from cayu.collaboration._contracts import OwnerRef
    from cayu.collaboration._ownership import _MutationOwners
    from cayu.runtime._external_wait_receiver import ExternalWaitLatchReceiver
    from cayu.runtime._session_continuation_owner import LATCH_FAMILY
    from cayu.vaults.redaction import SecretRedactor

    async def scenario():
        store = InMemorySessionStore()
        waits = ExternalEventWaits(store=store, access_policy=Policy())
        corr = await waits.reserve_correlation(reservation(), context=CONTEXT)
        reg = registration(corr)
        shared = _MutationOwners()
        shared.observation_timeout = 25.0
        owner_ref = OwnerRef(
            application_scope=corr.request.scope.application_scope,
            owner_id="runtime-owner",
            incarnation="1",
        )
        owner = SessionContinuationOwner(
            store=store,
            owner=owner_ref,
            receiver=ExternalWaitLatchReceiver(waits, reg, CONTEXT),
            receiver_capability=CapabilityDescriptor(
                owner=owner_ref, mutations=(), readbacks=(LATCH_FAMILY,)
            ),
            redactor=SecretRedactor(),
            owners=shared,
            observation_timeout=0.5,
        )
        assert owner.owners is shared
        assert shared.observation_timeout == 25.0
        assert owner._observation_timeout == 0.5
        await waits.aclose()

    asyncio.run(scenario())
