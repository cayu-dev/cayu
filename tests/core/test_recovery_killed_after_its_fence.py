"""A recovery whose process dies right after it fenced a run leaves no owner on record.

Its expired claim on exactly that run is then the evidence that lets others take over.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.session_store_conformance.support import (
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_held_tool_call_proposals import _identity
from tests.core.test_tool_call_subjects import _existing_store

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.runtime._recovery_ownership import RecoveryOwnership
from cayu.runtime._session_execution_presence import SessionExecutionPresence
from cayu.sessions import SessionStatus, execution
from cayu.sessions._process_liveness import execution_owner_is_live
from cayu.sessions.recovery import _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY as CLAIM
from cayu.storage import _session_execution

__all__ = ["conformance_postgres_dsn", "session_store_case"]


class _Provider(ModelProvider):
    name = "test"
    execution_profile_identity = _identity("test")

    def __init__(self, reached: asyncio.Event | None = None) -> None:
        self.reached = reached

    async def stream(self, request):
        if self.reached is not None:
            self.reached.set()
            await asyncio.Event().wait()
        yield ModelStreamEvent.text_delta("Hello.")
        yield ModelStreamEvent.completed()


def _app(store, reached: asyncio.Event | None = None) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Provider(reached), default=True)
    app.register_agent(AgentSpec(name="talker", model="test"))
    return app


async def _drain(stream) -> list:
    return [event async for event in stream]


def _lose_runs(monkeypatch) -> set[int]:
    """The run epochs whose owner's process is dead. All of them share this test's process."""

    lost: set[int] = set()

    def is_live(owner, now) -> bool:
        return owner.run_epoch not in lost and execution_owner_is_live(owner, now)

    monkeypatch.setattr(execution, "execution_owner_is_live", is_live)
    monkeypatch.setattr(_session_execution, "execution_owner_is_live", is_live)
    return lost


async def _set_claim(store, **changes) -> None:
    def change(_session, checkpoint, _now):
        return {**checkpoint, CLAIM: {**checkpoint[CLAIM], **changes}}

    assert await store.reserve_stalled_run_recovery(
        "talk", statuses=set(SessionStatus), inactive_for_seconds=None, checkpoint_transform=change
    )


async def _expire_claim(store) -> None:
    long_ago = datetime.now(UTC) - timedelta(hours=1)
    await _set_claim(
        store,
        claimed_at=long_ago.isoformat(),
        claim_expires_at=(long_ago + timedelta(minutes=5)).isoformat(),
    )


async def _stored(store) -> tuple:
    session = await store.load("talk")
    return (
        session.status,
        session.run_epoch,
        await store.load_checkpoint("talk"),
        [event.id for event in await store.load_events("talk")],
        await store.load_transcript("talk"),
    )


@pytest.fixture
def takeover(session_store_case, monkeypatch):
    """Lose a run in a model call, then its recovery between the fence and the owner's record."""

    lost = _lose_runs(monkeypatch)

    async def lose(check) -> None:
        store = await _open_store(session_store_case)
        durable = session_store_case[0] != "memory"
        reached = asyncio.Event()
        first = _app(store, reached)
        killed, later = (
            _app(_existing_store(session_store_case) if durable else store) for _ in range(2)
        )
        request = RunRequest(
            agent_name="talker", session_id="talk", messages=[Message.text("user", "Hi.")]
        )
        running = asyncio.create_task(_drain(first.run(request)))
        await asyncio.wait_for(reached.wait(), 30)
        lost.add((await store.load("talk")).run_epoch)

        fenced, go_on = asyncio.Event(), asyncio.Event()
        fence = RecoveryOwnership.reserve_and_fence_incomplete_recovery

        async def fence_and_hang(self, *args, **kwargs):
            monkeypatch.setattr(RecoveryOwnership, "reserve_and_fence_incomplete_recovery", fence)
            session = await fence(self, *args, **kwargs)
            fenced.set()
            await go_on.wait()
            return session

        monkeypatch.setattr(
            RecoveryOwnership, "reserve_and_fence_incomplete_recovery", fence_and_hang
        )
        taking = asyncio.create_task(killed.reconcile_orphaned_sessions())
        await asyncio.wait_for(fenced.wait(), 30)
        try:
            await check(store, later)
            after = await _stored(store)
            # It was only slow, and goes on now: it changes nothing any more.
            go_on.set()
            await asyncio.wait_for(asyncio.gather(taking, return_exceptions=True), 30)
            assert await _stored(store) == after
        finally:
            for task in (taking, running):
                task.cancel()
            await asyncio.gather(taking, running, return_exceptions=True)

    def run(check) -> None:
        asyncio.run(lose(check))

    run.lost = lost
    return run


def test_the_sweep_takes_over_once_the_claim_expired(takeover) -> None:
    async def check(store, later) -> None:
        before = await _stored(store)
        assert before[0] is SessionStatus.RUNNING
        # It may still be alive.
        assert await later.reconcile_orphaned_sessions() == ()
        assert await _stored(store) == before
        assert (await store.inspect_session_execution("talk")).state == "unknown"
        await _expire_claim(store)
        assert (await store.inspect_session_execution("talk")).state == "owner_lost"
        [result] = await later.reconcile_orphaned_sessions()
        assert result.status is SessionStatus.INTERRUPTED
        assert (await store.load("talk")).status is SessionStatus.INTERRUPTED

    takeover(check)


def test_the_next_message_takes_over_once_the_claim_expired(takeover) -> None:
    async def check(store, later) -> None:
        await _expire_claim(store)
        again = ResumeRequest(session_id="talk", messages=[Message.text("user", "Still there?")])
        assert (await _drain(later.resume(again)))[-1].type is EventType.SESSION_COMPLETED

    takeover(check)


@pytest.mark.parametrize("second", ["fails", "dies"])
def test_a_second_recovery_that_ends_before_its_fence_leaves_the_evidence(
    takeover, monkeypatch, second
) -> None:
    async def check(store, later) -> None:
        await _expire_claim(store)
        before = (await store.load("talk")).run_epoch
        reached = asyncio.Event()
        rebind = RecoveryOwnership.fence_or_rebind_active_invocation

        async def end(self, *args, **kwargs):
            monkeypatch.setattr(RecoveryOwnership, "fence_or_rebind_active_invocation", rebind)
            if second == "fails":
                raise RuntimeError("no connection")
            # The claim as it stood when the process died, with no cleanup after it.
            left.append((await store.load_checkpoint("talk"))[CLAIM])
            reached.set()
            raise RuntimeError("killed")

        left: list[dict] = []
        monkeypatch.setattr(RecoveryOwnership, "fence_or_rebind_active_invocation", end)
        await later.reconcile_orphaned_sessions()
        if second == "dies":
            assert reached.is_set()
            await _set_claim(store, **left[0])
            assert await later.reconcile_orphaned_sessions() == ()
            await _expire_claim(store)
        assert (await store.load("talk")).run_epoch == before
        [result] = await later.reconcile_orphaned_sessions()
        assert result.status is SessionStatus.INTERRUPTED

    takeover(check)


def _fail_once(monkeypatch, name: str, *, committed: bool = False, answer=ConnectionError) -> None:
    """Let the next call of a step fail, before it did anything or after it was stored."""

    owner = SessionExecutionPresence if name == "ensure" else RecoveryOwnership
    real = getattr(owner, name)

    async def fail(self, *args, **kwargs):
        monkeypatch.setattr(owner, name, real)
        if committed:
            await real(self, *args, **kwargs)
        if answer is not None:
            raise answer("no connection")

    monkeypatch.setattr(owner, name, fail)


@pytest.mark.parametrize(
    "step",
    [
        "fence answer lost",
        "fence answer and check lost",
        "renewal fails",
        "renewal answer lost",
        "renewal refused",
        "owner not stored",
        "owner answer lost",
    ],
)
def test_a_recovery_that_fails_after_its_fence_leaves_the_evidence(
    takeover, monkeypatch, step
) -> None:
    async def check(store, later) -> None:
        await _expire_claim(store)
        before = (await store.load("talk")).run_epoch
        if step.startswith("fence"):
            _fail_once(monkeypatch, "fence_or_rebind_active_invocation", committed=True)
        if step == "fence answer and check lost":
            _fail_once(monkeypatch, "load_owned_incomplete_recovery_claim")
        if step.startswith("renewal"):
            _fail_once(
                monkeypatch,
                "renew_claim",
                committed=step == "renewal answer lost",
                answer=None if step == "renewal refused" else ConnectionError,
            )
        if step.startswith("owner"):
            _fail_once(monkeypatch, "ensure", committed=step == "owner answer lost")
        await later.reconcile_orphaned_sessions()
        session = await store.load("talk")
        assert (session.status, session.run_epoch) == (SessionStatus.RUNNING, before + 1)
        if step == "fence answer and check lost":
            # It doesn't know that it fenced the run, so its claim has to expire.
            assert await later.reconcile_orphaned_sessions() == ()
            await _expire_claim(store)
        # Any other gave up knowingly, and nobody has to wait.
        [result] = await later.reconcile_orphaned_sessions()
        assert result.status is SessionStatus.INTERRUPTED

    takeover(check)


def test_a_recovery_that_can_store_no_owner_leaves_its_claim(takeover, monkeypatch) -> None:
    async def check(store, later) -> None:
        await _expire_claim(store)

        async def fail(self, *_args, **_kwargs):
            raise ConnectionError("no connection")

        with monkeypatch.context() as patch:
            patch.setattr(type(store), "_claim_session_execution", fail)
            _fail_once(patch, "renew_claim")
            await later.reconcile_orphaned_sessions()
        assert await later.reconcile_orphaned_sessions() == ()
        await _expire_claim(store)
        [result] = await later.reconcile_orphaned_sessions()
        assert result.status is SessionStatus.INTERRUPTED

    takeover(check)


@pytest.mark.parametrize("gives_up", ["renewal fails", "cancelled while it stores its owner"])
def test_whatever_write_fails_no_heartbeat_goes_on_and_the_loss_can_be_shown(
    takeover, monkeypatch, gives_up
) -> None:
    async def check(store, later) -> None:
        kind = type(store)
        presence = later._session_control.execution_presence

        async def show_the_loss() -> None:
            """Let whatever is left expire. It has to show that the run is lost."""

            takeover.lost.add((await store.load("talk")).run_epoch)
            if CLAIM in await store.load_checkpoint("talk"):
                await _expire_claim(store)
            assert (await store._inspect_session_execution_owner("talk")).state == "owner_lost"

        async def give_up(broken: str, always: bool, committed: bool) -> None:
            stuck = asyncio.Event()
            with monkeypatch.context() as patch:

                def break_down() -> None:
                    real = getattr(kind, broken)
                    failed = []

                    async def fail(self, *args, **kwargs):
                        if failed and not always:
                            return await real(self, *args, **kwargs)
                        failed.append(broken)
                        if committed:
                            await real(self, *args, **kwargs)
                        raise ConnectionError("no connection")

                    patch.setattr(kind, broken, fail)

                if gives_up == "renewal fails":

                    async def renew(self, *_args):
                        break_down()
                        raise ConnectionError("no connection")

                    patch.setattr(RecoveryOwnership, "renew_claim", renew)
                else:
                    claim = kind._claim_session_execution

                    async def hang(self, *args, **kwargs):
                        patch.setattr(kind, "_claim_session_execution", claim)
                        await claim(self, *args, **kwargs)
                        break_down()
                        stuck.set()
                        await asyncio.Event().wait()

                    patch.setattr(kind, "_claim_session_execution", hang)
                sweep = asyncio.create_task(later.reconcile_orphaned_sessions())
                if gives_up != "renewal fails":
                    await asyncio.wait_for(stuck.wait(), 30)
                    sweep.cancel()
                await asyncio.wait_for(asyncio.gather(sweep, return_exceptions=True), 60)
                assert presence.groups == {}, (broken, always, committed)

        await show_the_loss()
        epoch = (await store.load("talk")).run_epoch
        for broken in (
            "_claim_session_execution",
            "_release_session_execution",
            "transform_checkpoint",
            "load",
            "load_checkpoint",
        ):
            for always in (False, True):
                for committed in (False, True):
                    await give_up(broken, always, committed)
                    epoch += 1
                    session = await store.load("talk")
                    assert (session.status, session.run_epoch) == (SessionStatus.RUNNING, epoch)
                    await show_the_loss()
        [result] = await later.reconcile_orphaned_sessions()
        assert result.status is SessionStatus.INTERRUPTED

    takeover(check)


def test_two_sweeps_at_once_take_it_over_once(takeover) -> None:
    async def check(store, later) -> None:
        await _expire_claim(store)
        epoch = (await store.load("talk")).run_epoch
        found = await asyncio.gather(
            later.reconcile_orphaned_sessions(), _app(store).reconcile_orphaned_sessions()
        )
        ended = [r for results in found for r in results if r.status is SessionStatus.INTERRUPTED]
        assert len(ended) == 1
        # Its fence and its release, and no other run between them.
        assert (await store.load("talk")).run_epoch == epoch + 2

    takeover(check)


@pytest.mark.parametrize("claimed", [-1, 1, None], ids=["earlier", "never fenced", "unnamed"])
def test_an_expired_claim_on_another_run_proves_nothing(takeover, claimed) -> None:
    async def check(store, later) -> None:
        epoch = (await store.load("talk")).run_epoch
        await _set_claim(store, run_epoch=None if claimed is None else epoch + claimed)
        await _expire_claim(store)
        assert (await store._inspect_session_execution_owner("talk")).state == "unknown"
        assert await later.reconcile_orphaned_sessions() == ()
        # Let the slow recovery find that somebody else ended the run.
        await _set_claim(store, run_epoch=epoch)
        assert await later.reconcile_orphaned_sessions()

    takeover(check)
