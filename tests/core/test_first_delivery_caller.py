"""Focused offline regression tests for distinct live caller policies on first delivery."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.evals.testing import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.resource_access import (
    ResourceAccessPolicy,
    admit_access,
    effective_bounds,
    execution_access,
)
from cayu.runtime import _first_delivery as first_delivery_mod
from cayu.runtime._first_delivery import (
    _deliver_first_text_run,
    _FirstDeliveryElection,
    _FirstDeliveryPin,
    _FirstDeliveryPreparation,
    _FirstDeliveryProbeStatus,
    _probe_first_text_delivery,
)
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope

_RULES = (SessionAccessRule(allow_all=True),)
_FULL_SCOPE = SessionAccessScope(
    read=_RULES, inspect_state=_RULES, create=_RULES, execute=_RULES, modify=_RULES
)


class _CountingPolicy(ResourceAccessPolicy):
    authority = "auth-first-caller"

    def __init__(self, grant: SessionAccessScope = _FULL_SCOPE) -> None:
        self.grant = grant
        self.resolves = 0
        self.on_resolve: Callable[[int], None] | None = None

    async def resolve(self, subject: str) -> SessionAccessScope:
        self.resolves += 1
        if self.on_resolve is not None:
            self.on_resolve(self.resolves)
        return self.grant if subject == "t-a" else SessionAccessScope()


class _MemoryFirstOwner:
    """In-memory durable owner exercising real election and preparation acknowledgement."""

    def __init__(
        self,
        *,
        on_elect: Callable[[], None] | None = None,
        on_ack: Callable[[], None] | None = None,
    ) -> None:
        self.on_elect = on_elect
        self.on_ack = on_ack
        self.reservation_id: str | None = None
        self.preparation: _FirstDeliveryPreparation | None = None

    async def elect_delivery(self, pin: _FirstDeliveryPin) -> _FirstDeliveryElection:
        if self.on_elect is not None:
            self.on_elect()
        if self.reservation_id is None:
            self.reservation_id = f"res-{uuid4().hex}"
            return _FirstDeliveryElection(
                elected=True, reservation_id=self.reservation_id, attempt_nonce=uuid4().hex
            )
        return _FirstDeliveryElection(
            elected=False, reservation_id=self.reservation_id, preparation=self.preparation
        )

    async def acknowledge_preparation(
        self, election: _FirstDeliveryElection, preparation: _FirstDeliveryPreparation
    ) -> _FirstDeliveryPreparation:
        self.preparation = preparation
        if self.on_ack is not None:
            self.on_ack()
        return preparation


def _make_app(
    store: InMemorySessionStore,
    calls: list[int],
    *,
    policy: ResourceAccessPolicy | None,
) -> CayuApp:
    def respond(_req: Any) -> list[ModelStreamEvent]:
        calls.append(len(calls) + 1)
        return [ModelStreamEvent.text_delta(f"ok-{len(calls)}"), ModelStreamEvent.completed()]

    app = CayuApp(
        session_store=store,
        resource_access_policy=policy,
        enable_logging=False,
    )
    app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
    app.register_agent(AgentSpec(name="plain", model="plain"))
    return app


async def _seed_binding(app: CayuApp, store: InMemorySessionStore, subject: str):
    scoped = await admit_access(app, subject)
    sid = f"seed-{subject}-{uuid4().hex}"
    events = [
        ev
        async for ev in scoped.run(
            RunRequest(agent_name="plain", session_id=sid, messages=[Message.text("user", "seed")])
        )
    ]
    assert events[-1].type is EventType.SESSION_COMPLETED
    seeded = await store.load(sid)
    assert seeded is not None and seeded.invocation.resource_access is not None
    return seeded.invocation.resource_access


@pytest.mark.parametrize(
    "revoked",
    [
        "caller_read",
        "caller_create",
        "caller_execute",
        "app_read",
        "app_create",
        "app_execute",
    ],
)
def test_first_delivery_revocation_on_acknowledgement_blocks_create(revoked: str) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        calls: list[int] = []
        app_policy = _CountingPolicy()
        caller_policy = _CountingPolicy()
        async with _make_app(store, calls, policy=app_policy) as app:
            binding = await _seed_binding(app, store, "t-a")
            assert len(calls) == 1
            sid = f"rev-{revoked}-{uuid4().hex}"
            pin = _FirstDeliveryPin(sid, "plain", "go")
            target_policy = caller_policy if revoked.startswith("caller_") else app_policy
            action = revoked.split("_", 1)[1]

            def withdraw() -> None:
                target_policy.grant = replace(_FULL_SCOPE, **{action: ()})

            owner = _MemoryFirstOwner(on_ack=withdraw)
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                with pytest.raises(ResourceAccessDenied):
                    await _deliver_first_text_run(app, owner, pin=pin)
            assert owner.preparation is not None
            assert await store.load(sid) is None
            assert len(calls) == 1

            # Uncertain repeat after restoring access probes read-only and returns UNKNOWN.
            target_policy.grant = _FULL_SCOPE
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                repeat = await _deliver_first_text_run(app, owner, pin=pin)
            assert repeat is not None and repeat.status is _FirstDeliveryProbeStatus.UNKNOWN
            assert repeat.proof is None and repeat.completion is None
            assert await store.load(sid) is None
            assert len(calls) == 1

    asyncio.run(scenario())


def test_first_delivery_distinct_caller_policy_success_inspection_withdrawal_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        calls: list[int] = []
        app_policy = _CountingPolicy()
        caller_policy = _CountingPolicy()
        async with _make_app(store, calls, policy=app_policy) as app:
            binding = await _seed_binding(app, store, "t-a")
            assert len(calls) == 1

            # 1. Legitimate first delivery succeeds under separate same-authority policies.
            sid = f"ok-{uuid4().hex}"
            pin = _FirstDeliveryPin(sid, "plain", "hello")
            owner = _MemoryFirstOwner()
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                first = await _deliver_first_text_run(app, owner, pin=pin)
            assert first is None and owner.preparation is not None and len(calls) == 2
            sess = await store.load(sid)
            assert sess is not None and sess.status is SessionStatus.COMPLETED
            tx_before = await store.load_transcript(sid)
            cp_before = await store.load_checkpoint(sid)

            # 2. Resolve once initially and once after each of the two terminal evidence reads.
            app_policy.resolves = 0
            async with execution_access(binding, app_policy, {}, store=store, session_id=sid):
                shared_probe = await _probe_first_text_delivery(
                    app, pin=pin, preparation=owner.preparation
                )
            assert shared_probe.status is _FirstDeliveryProbeStatus.ADMITTED
            assert shared_probe.completion is not None
            assert app_policy.resolves == 3 + 1  # +1 for execution_access.__aenter__

            # 3. Inspection does not require create permission.
            caller_policy.grant = replace(_FULL_SCOPE, create=())
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                no_create_direct = await _probe_first_text_delivery(
                    app, pin=pin, preparation=owner.preparation
                )
                no_create_dup = await _deliver_first_text_run(app, owner, pin=pin)
            assert no_create_direct.status is _FirstDeliveryProbeStatus.ADMITTED
            assert no_create_direct.completion is not None
            assert no_create_dup == no_create_direct
            assert len(calls) == 2

            # 4. Withdrawing inspect_state or read on caller policy denies direct & duplicate probes
            #    even while app_policy still allows full access.
            for action in ("inspect_state", "read"):
                caller_policy.grant = _FULL_SCOPE
                async with execution_access(
                    binding, caller_policy, {}, store=store, session_id=sid
                ):
                    caller_policy.grant = replace(_FULL_SCOPE, **{action: ()})
                    with pytest.raises(ResourceAccessDenied):
                        await _probe_first_text_delivery(
                            app, pin=pin, preparation=owner.preparation
                        )
                    with pytest.raises(ResourceAccessDenied):
                        await _deliver_first_text_run(app, owner, pin=pin)
            caller_policy.grant = _FULL_SCOPE

            # App policy withdrawal also denies even while caller policy stays full.
            app_policy.grant = replace(_FULL_SCOPE, inspect_state=())
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                with pytest.raises(ResourceAccessDenied):
                    await _probe_first_text_delivery(app, pin=pin, preparation=owner.preparation)
            app_policy.grant = _FULL_SCOPE

            # 5. When current_data_bounds is present, retain it without double-resolving the
            #    caller policy, while still resolving a distinct app_policy once per snapshot.
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                app_policy.resolves = 0
                caller_policy.resolves = 0
                caller_bounds = await effective_bounds(binding, caller_policy)
                assert caller_policy.resolves == 1

                async def fake_data_bounds():
                    return caller_bounds

                monkeypatch.setattr(first_delivery_mod, "current_data_bounds", fake_data_bounds)
                try:
                    data_probe = await _probe_first_text_delivery(
                        app, pin=pin, preparation=owner.preparation
                    )
                    assert data_probe.status is _FirstDeliveryProbeStatus.ADMITTED
                    assert data_probe.completion is not None
                    assert app_policy.resolves == 3  # initial snapshot and both rechecks
                    assert caller_policy.resolves == 1  # never re-resolved when active_bounds set

                    # Narrower active_bounds denies even when both live policies allow full access.
                    narrow_policy = _CountingPolicy(replace(_FULL_SCOPE, inspect_state=()))
                    narrow_bounds = await effective_bounds(binding, narrow_policy)

                    async def fake_narrow_bounds():
                        return narrow_bounds

                    monkeypatch.setattr(
                        first_delivery_mod, "current_data_bounds", fake_narrow_bounds
                    )
                    with pytest.raises(ResourceAccessDenied):
                        await _probe_first_text_delivery(
                            app, pin=pin, preparation=owner.preparation
                        )
                finally:
                    monkeypatch.undo()

            # Shared policy with active_bounds present does not resolve app_policy again.
            async with execution_access(binding, app_policy, {}, store=store, session_id=sid):
                shared_bounds = await effective_bounds(binding, app_policy)
                app_policy.resolves = 0

                async def fake_shared_bounds():
                    return shared_bounds

                monkeypatch.setattr(first_delivery_mod, "current_data_bounds", fake_shared_bounds)
                try:
                    shared_data_probe = await _probe_first_text_delivery(
                        app, pin=pin, preparation=owner.preparation
                    )
                    assert shared_data_probe.status is _FirstDeliveryProbeStatus.ADMITTED
                    assert app_policy.resolves == 0
                finally:
                    monkeypatch.undo()

            # 6. Mid-proof withdrawal on reread denies completion proof.
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                caller_policy.resolves = 0

                def drop_after_initial(count: int) -> None:
                    if count == 1:
                        caller_policy.grant = replace(_FULL_SCOPE, inspect_state=())

                caller_policy.on_resolve = drop_after_initial
                try:
                    with pytest.raises(ResourceAccessDenied):
                        await _probe_first_text_delivery(
                            app, pin=pin, preparation=owner.preparation
                        )
                finally:
                    caller_policy.on_resolve = None
                    caller_policy.grant = _FULL_SCOPE

            # 7. Recovery of caller inspection restores exact proof with zero writes or re-runs.
            async with execution_access(binding, caller_policy, {}, store=store, session_id=sid):
                recovered_direct = await _probe_first_text_delivery(
                    app, pin=pin, preparation=owner.preparation
                )
                recovered_dup = await _deliver_first_text_run(app, owner, pin=pin)
            assert recovered_direct.status is _FirstDeliveryProbeStatus.ADMITTED
            assert recovered_direct.completion == shared_probe.completion
            assert recovered_dup == recovered_direct
            assert await store.load_transcript(sid) == tx_before
            assert await store.load_checkpoint(sid) == cp_before
            assert len(calls) == 2

            # 8. Mid-proof session deletion + caller inspection loss still denies on prior_session.
            del_sid = f"del-{uuid4().hex}"
            del_pin = _FirstDeliveryPin(del_sid, "plain", "bye")
            del_owner = _MemoryFirstOwner()
            async with execution_access(
                binding, caller_policy, {}, store=store, session_id=del_sid
            ):
                assert await _deliver_first_text_run(app, del_owner, pin=del_pin) is None
                assert del_owner.preparation is not None
                caller_policy.resolves = 0

                def drop_and_delete(count: int) -> None:
                    if count == 2:
                        caller_policy.grant = replace(_FULL_SCOPE, inspect_state=())
                        store._sessions.pop(del_sid, None)

                caller_policy.on_resolve = drop_and_delete
                try:
                    with pytest.raises(ResourceAccessDenied):
                        await _probe_first_text_delivery(
                            app, pin=del_pin, preparation=del_owner.preparation
                        )
                finally:
                    caller_policy.on_resolve = None
                    caller_policy.grant = _FULL_SCOPE
                # Missing session with restored access returns UNKNOWN.
                missing = await _probe_first_text_delivery(
                    app, pin=del_pin, preparation=del_owner.preparation
                )
                assert missing.status is _FirstDeliveryProbeStatus.UNKNOWN

            # 9. Policy identity change across election is refused.
            switch_sid = f"switch-{uuid4().hex}"
            switch_pin = _FirstDeliveryPin(switch_sid, "plain", "swap")
            other_policy = _CountingPolicy()
            from cayu import resource_access as ra_mod

            saved_token: list[Any] = []

            def swap_policy() -> None:
                active = ra_mod._active.get()
                assert active is not None
                saved_token.append(ra_mod._active.set(replace(active, policy=other_policy)))

            swap_owner = _MemoryFirstOwner(on_elect=swap_policy)
            async with execution_access(
                binding, caller_policy, {}, store=store, session_id=switch_sid
            ):
                try:
                    with pytest.raises(ResourceAccessDenied):
                        await _deliver_first_text_run(app, swap_owner, pin=switch_pin)
                finally:
                    if saved_token:
                        ra_mod._active.reset(saved_token[0])
            assert await store.load(switch_sid) is None

            # 10. Replaced session incarnation returns UNKNOWN cleanly.
            rep_sid = f"rep-{uuid4().hex}"
            rep_pin = _FirstDeliveryPin(rep_sid, "plain", "v1")
            rep_owner = _MemoryFirstOwner()
            async with execution_access(
                binding, caller_policy, {}, store=store, session_id=rep_sid
            ):
                assert await _deliver_first_text_run(app, rep_owner, pin=rep_pin) is None
                assert rep_owner.preparation is not None
            await store.delete_session(rep_sid)
            scoped_a = await admit_access(app, "t-a")
            async for _ in scoped_a.run(
                RunRequest(
                    agent_name="plain",
                    session_id=rep_sid,
                    messages=[Message.text("user", "replacement")],
                )
            ):
                pass
            async with execution_access(
                binding, caller_policy, {}, store=store, session_id=rep_sid
            ):
                replaced = await _probe_first_text_delivery(
                    app, pin=rep_pin, preparation=rep_owner.preparation
                )
            assert replaced.status is _FirstDeliveryProbeStatus.UNKNOWN

    asyncio.run(scenario())


def test_first_delivery_unbound_preserved() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        calls: list[int] = []
        async with _make_app(store, calls, policy=None) as app:
            sid = f"unbound-{uuid4().hex}"
            pin = _FirstDeliveryPin(sid, "plain", "free")
            owner = _MemoryFirstOwner()
            assert await _deliver_first_text_run(app, owner, pin=pin) is None
            assert owner.preparation is not None and len(calls) == 1
            probe = await _probe_first_text_delivery(app, pin=pin, preparation=owner.preparation)
            assert probe.status is _FirstDeliveryProbeStatus.ADMITTED
            assert probe.completion is not None and len(calls) == 1

    asyncio.run(scenario())
