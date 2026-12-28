"""A run whose own tool, hook or task stops it moves on while that stop still holds a claim."""

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, EventType
from cayu.evals import ScriptedModelProvider
from cayu.messages import Message
from cayu.providers import ModelRequest
from cayu.runtime._recovery_ownership import RecoveryOwnership
from cayu.sessions import SessionRunFenced
from cayu.sessions._invocation_scope import _activate_owned_session_run_fence
from cayu.sessions.recovery import _INCOMPLETE_RECOVERY_CLAIM_CHECKPOINT_KEY as CLAIM
from cayu.sessions.requests import InterruptSessionRequest, RunRequest
from cayu.storage import SQLiteSessionStore

SESSION = "stopped-from-inside"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _StopsItsRun(ScriptedModelProvider):
    """Starts the stop in the run's own context, as a tool or a hook would."""

    def __init__(self) -> None:
        super().__init__([])
        self.stop = None
        self.stopping = asyncio.get_running_loop().create_future()

    async def stream(self, request: ModelRequest):
        self.stopping.set_result(asyncio.create_task(self.stop()))
        await asyncio.Event().wait()
        yield  # pragma: no cover


async def _stopped_from_inside(
    path, monkeypatch, before_release, *, after_stop=lambda: None, owners=None
):
    """What the stop returned. ``before_release`` runs in it, right before it lets go of its
    claim: outside the run's context, as another worker would. With ``owners`` the stop shares
    its epoch with an owner that can retire it, as one from a hook in a recovery does."""

    store = SQLiteSessionStore(path / "sessions.db")
    app = CayuApp(session_store=store)
    provider = _StopsItsRun()
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="worker", model="scripted"))
    release = RecoveryOwnership.release_claim
    outside = asyncio.Queue()

    async def held(self, session_id, claim_id):
        done = asyncio.get_running_loop().create_future()
        outside.put_nowait((claim_id, done))
        await done
        return await release(self, session_id, claim_id)

    async def stop():
        if owners is not None:
            owners.append(_activate_owned_session_run_fence(await store.load(SESSION)))
        request = InterruptSessionRequest(session_id=SESSION)
        return [event async for event in app.interrupt_session(request)]

    async def run() -> None:
        async for _ in app.run(
            RunRequest(
                agent_name="worker", session_id=SESSION, messages=[Message.text("user", "Go.")]
            )
        ):
            pass

    monkeypatch.setattr(RecoveryOwnership, "release_claim", held)
    provider.stop = stop
    running = asyncio.create_task(run())
    try:
        async with asyncio.timeout(60):
            stopping = await provider.stopping
            claim_id, done = await outside.get()
            await before_release(store, claim_id, running)
            monkeypatch.setattr(RecoveryOwnership, "release_claim", release)
            done.set_result(None)
            return store, await stopping
    finally:
        after_stop()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


async def _run_moved_on(store, _claim_id, running) -> None:
    await running
    assert (await store.load(SESSION)).run_epoch == 2
    assert CLAIM not in await store.load_checkpoint(SESSION)


async def _run_moved_on_and_left_the_claim(store, claim_id, running) -> None:
    await _run_moved_on(store, claim_id, running)
    await _claimed(store, claim_id)


async def _somebody_else_claimed_it(store, claim_id, running) -> None:
    await _run_moved_on(store, claim_id, running)
    await _claimed(store, "another")


async def _claimed(store, claim_id) -> None:
    def claim(_session, checkpoint):
        return {
            **checkpoint,
            CLAIM: {
                "version": 1,
                "claim_id": claim_id,
                "claimed_at": "2020-01-01T00:00:00+00:00",
                "claim_expires_at": "2100-01-01T00:00:00+00:00",
            },
        }

    await store.transform_checkpoint(SESSION, claim)


@pytest.mark.parametrize(
    ("before_release", "left"),
    [
        (_run_moved_on, None),
        (_run_moved_on_and_left_the_claim, None),
        (_somebody_else_claimed_it, "another"),
    ],
)
async def test_the_stop_returns_its_event_and_leaves_no_claim(
    tmp_path, monkeypatch, before_release, left
) -> None:
    store, events = await _stopped_from_inside(tmp_path, monkeypatch, before_release)
    assert [event.type for event in events] == [EventType.SESSION_INTERRUPTED]
    assert (await store.load_checkpoint(SESSION)).get(CLAIM, {}).get("claim_id") == left


async def test_an_epoch_retired_during_the_refused_release_still_counts(
    tmp_path, monkeypatch
) -> None:
    owners, transform = [], SQLiteSessionStore.transform_checkpoint

    async def refused(self, *arguments):
        try:
            await transform(self, *arguments)
        except SessionRunFenced:
            assert owners[0].retire()
            raise

    async def before_release(store, claim_id, running) -> None:
        await _run_moved_on(store, claim_id, running)
        monkeypatch.setattr(SQLiteSessionStore, "transform_checkpoint", refused)

    _store, events = await _stopped_from_inside(
        tmp_path, monkeypatch, before_release, owners=owners
    )
    assert [event.type for event in events] == [EventType.SESSION_INTERRUPTED]
    assert owners[0].retired


@pytest.mark.parametrize(
    "failure",
    [
        SessionRunFenced("Refused."),
        OSError("The store can't be reached."),
        ValueError("The stored claim is invalid."),
    ],
)
async def test_another_failure_of_the_release_is_raised(tmp_path, monkeypatch, failure) -> None:
    """The refusal alone doesn't excuse it: here the run hasn't moved on."""

    releases, transform = asyncio.Event(), SQLiteSessionStore.transform_checkpoint
    release_run = SQLiteSessionStore.release_session_invocation

    async def run_holds_on(self, command):
        await releases.wait()
        return await release_run(self, command)

    async def fails(self, *arguments):
        monkeypatch.setattr(SQLiteSessionStore, "transform_checkpoint", transform)
        raise failure

    async def before_release(store, _claim_id, _running) -> None:
        assert (await store.load(SESSION)).run_epoch == 1
        monkeypatch.setattr(SQLiteSessionStore, "transform_checkpoint", fails)

    monkeypatch.setattr(SQLiteSessionStore, "release_session_invocation", run_holds_on)
    with pytest.raises(type(failure)) as raised:
        await _stopped_from_inside(tmp_path, monkeypatch, before_release, after_stop=releases.set)
    assert raised.value is failure
