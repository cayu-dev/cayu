"""A live but incompatible deadline must leave the delivery available to its owner."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_settled_delivery import _make_app, _seed_completed

from cayu.deadlines import (
    ExecutionDeadline,
    bind_execution_deadline,
    default_run_deadline,
    task_event_deadline_scope,
)
from cayu.runtime._settled_delivery import (
    _deliver_settled_text_resume,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
    _SettledDeliveryPreparation,
    _SettledDeliveryProbeStatus,
)
from cayu.sessions import InMemorySessionStore


class _Owner:
    """One event for a single store, caller, access scope and immutable pin."""

    def __init__(self, pin: _SettledDeliveryPin):
        self.pin = pin
        self.elections = 0
        self.preparation: _SettledDeliveryPreparation | None = None

    async def lookup_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection | None:
        assert pin == self.pin
        if not self.elections:
            return None
        return _SettledDeliveryElection(False, "reservation", preparation=self.preparation)

    async def elect_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection:
        existing = await self.lookup_delivery(pin)
        self.elections += 1
        if existing is not None:
            return existing
        return _SettledDeliveryElection(True, "reservation", "attempt")

    async def acknowledge_preparation(self, election, preparation):
        assert self.preparation is None and election.elected
        self.preparation = preparation
        return preparation


def test_live_tighter_scope_leaves_same_event_available_and_duplicate_probeable():
    async def scenario():
        sessions, calls = InMemorySessionStore(), []
        async with _make_app(sessions, on_model=calls.append) as app:
            await _seed_completed(app, "thread")
            before = await sessions.load("thread")
            assert before is not None
            checkpoint = await sessions.load_checkpoint("thread")
            assert before.execution_deadline.expires_at is None
            pin = _SettledDeliveryPin(
                "thread", before.instance_id, before.run_epoch, "plain", "next"
            )
            owner = _Owner(pin)
            live = ExecutionDeadline.after(300)
            with bind_execution_deadline(live), pytest.raises(ValueError, match="Cannot tighten"):
                await _deliver_settled_text_resume(app, owner, pin=pin)
            assert not live.expired
            assert await owner.lookup_delivery(pin) is None
            assert owner.elections == 0 and owner.preparation is None
            assert await sessions.load("thread") == before
            assert await sessions.load_checkpoint("thread") == checkpoint
            assert calls == [1]

            assert await _deliver_settled_text_resume(app, owner, pin=pin) is None
            saved = await owner.lookup_delivery(pin)
            assert (
                saved is not None and not saved.elected and saved.preparation == owner.preparation
            )
            assert owner.elections == 1 and owner.preparation is not None
            after = await sessions.load("thread")
            assert after is not None
            assert after.run_epoch == before.run_epoch + 2
            with bind_execution_deadline(live):
                probe = await _deliver_settled_text_resume(app, owner, pin=pin)
            assert probe is not None and probe.status is _SettledDeliveryProbeStatus.ADMITTED
            assert probe.completion and probe.interaction_id == owner.preparation.interaction_id
            assert await sessions.load("thread") == after
            assert calls == [1, 2]

    asyncio.run(scenario())


def test_new_event_checks_the_restored_base_before_reserving():
    async def scenario():
        sessions, calls = InMemorySessionStore(), []
        async with _make_app(sessions, on_model=calls.append) as app:
            first = ExecutionDeadline.after(120, source="task_event")
            async with task_event_deadline_scope(first, event_id="old"):
                await _seed_completed(app, "thread")
            before = await sessions.load("thread")
            assert before is not None
            assert before.execution_deadline.expires_at == first.expires_at
            pin = _SettledDeliveryPin(
                "thread", before.instance_id, before.run_epoch, "plain", "next"
            )
            owner = _Owner(pin)
            second = ExecutionDeadline.after(600, source="task_event")
            # The old event fits this scope. The new event would outlive it.
            with bind_execution_deadline(ExecutionDeadline.after(300)):
                async with task_event_deadline_scope(second, event_id="new"):
                    with pytest.raises(ValueError, match="Cannot tighten"):
                        await _deliver_settled_text_resume(app, owner, pin=pin)
            assert owner.elections == 0 and await sessions.load("thread") == before
            async with task_event_deadline_scope(second, event_id="new"):
                assert await _deliver_settled_text_resume(app, owner, pin=pin) is None
            after = await sessions.load("thread")
            assert after is not None
            assert after.execution_deadline.expires_at == second.expires_at
            assert calls == [1, 2]

    asyncio.run(scenario())


@pytest.mark.parametrize("adapter", ["atomic", "separate", "unsupported"])
def test_event_can_bound_an_unbounded_resume_without_an_early_write(adapter, monkeypatch):
    from cayu.sessions.store import SessionStore

    async def scenario():
        sessions, calls = InMemorySessionStore(), []
        async with _make_app(sessions, on_model=calls.append) as app:
            await _seed_completed(app, "thread")
            before = await sessions.load("thread")
            assert before is not None
            if adapter == "separate":
                monkeypatch.setattr(
                    InMemorySessionStore, "_supports_atomic_resume_deadline_admission", False
                )
            elif adapter == "unsupported":
                monkeypatch.setattr(
                    InMemorySessionStore,
                    "replace_execution_deadline",
                    SessionStore.replace_execution_deadline,
                )
            pin = _SettledDeliveryPin(
                "thread", before.instance_id, before.run_epoch, "plain", "next"
            )

            class InspectingOwner(_Owner):
                async def elect_delivery(self, pin):
                    assert await sessions.load("thread") == before
                    return await super().elect_delivery(pin)

            owner = InspectingOwner(pin)
            event = ExecutionDeadline.after(300, source="task_event")
            async with task_event_deadline_scope(event, event_id="next"):
                if adapter == "unsupported":
                    with pytest.raises(ValueError, match="Cannot tighten"):
                        await _deliver_settled_text_resume(app, owner, pin=pin)
                    assert owner.elections == 0 and calls == [1]
                    assert await sessions.load("thread") == before
                    return
                with default_run_deadline(ExecutionDeadline.after(120, source="task_worker")):
                    assert await _deliver_settled_text_resume(app, owner, pin=pin) is None
            after = await sessions.load("thread")
            assert after is not None
            assert after.execution_deadline.expires_at == event.expires_at
            assert calls == [1, 2]

    asyncio.run(scenario())
