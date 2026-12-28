"""A stopped run cancelled while it releases its session, after its stop is published."""

import asyncio

import pytest

from cayu import AgentSpec, CayuApp
from cayu.evals import ScriptedModelProvider
from cayu.messages import Message
from cayu.providers import ModelRequest
from cayu.runtime import _environment_lifecycle
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import InterruptSessionRequest, RunRequest
from cayu.storage import SQLiteSessionStore

SESSION = "cancelled-while-releasing"
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _released(store) -> bool:
    session = await store.load(SESSION)
    profile = active_invocation_execution_profile_from_checkpoint(
        await store.load_checkpoint(SESSION)
    )
    return active_invocation_execution_profile_is_released(
        profile, session_id=SESSION, run_epoch=session.run_epoch
    )


class _NeverAnswers(ScriptedModelProvider):
    def __init__(self) -> None:
        super().__init__([])
        self.asked = asyncio.Event()

    async def stream(self, request: ModelRequest):
        self.asked.set()
        await asyncio.Event().wait()
        yield  # pragma: no cover


async def _releasing(path, monkeypatch):
    """An app, its store, a run that was stopped and is releasing its session, and what
    lets the release go on."""

    releasing, go = asyncio.Event(), asyncio.Event()
    release = SQLiteSessionStore.release_session_invocation

    async def held(self, command):
        releasing.set()
        await go.wait()
        return await release(self, command)

    monkeypatch.setattr(SQLiteSessionStore, "release_session_invocation", held)
    store = SQLiteSessionStore(path / "sessions.db")
    app = CayuApp(session_store=store)
    provider = _NeverAnswers()
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="worker", model="scripted"))

    async def run() -> None:
        async for _ in app.run(
            RunRequest(
                agent_name="worker", session_id=SESSION, messages=[Message.text("user", "Go.")]
            )
        ):
            pass

    running = asyncio.create_task(run())
    async with asyncio.timeout(60):
        await provider.asked.wait()
        async for _ in app.interrupt_session(InterruptSessionRequest(session_id=SESSION)):
            pass
    reached = asyncio.create_task(releasing.wait())
    await asyncio.wait({running, reached}, timeout=60, return_when=asyncio.FIRST_COMPLETED)
    if running.done():
        raise AssertionError("The run ended without a release.") from running.exception()
    assert reached.done()
    return app, store, running, go


async def test_a_cancelled_run_finishes_its_release_first(tmp_path, monkeypatch) -> None:
    app, store, running, go = await _releasing(tmp_path, monkeypatch)
    running.cancel("enough")
    asyncio.get_running_loop().call_soon(go.set)
    with pytest.raises(asyncio.CancelledError):
        await running
    assert running.cancelled()
    assert await _released(store)
    assert (await store.load(SESSION)).status is SessionStatus.INTERRUPTED
    await store.delete_session(SESSION)
    await app.aclose()


async def test_a_release_that_outlasts_the_wait_goes_on_without_the_run(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        _environment_lifecycle, "DEFAULT_RECOVERY_CLEANUP_STEP_TIMEOUT_SECONDS", 0.0
    )
    app, store, running, go = await _releasing(tmp_path, monkeypatch)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert not await _released(store)
    # The app still owns it, and says so until it has ended.
    assert not await app.drain_environment_cleanups(timeout_s=0.1)
    go.set()
    assert await app.drain_environment_cleanups(timeout_s=60)
    assert await _released(store)
    await store.delete_session(SESSION)
    await app.aclose()
