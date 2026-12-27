"""Two identical forks at once, where the faster one's child has already run."""

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_session_rollover import _app, _compacted_source, _drain
from tests.core.test_session_rollover_seed import _close, _provider, store_factory

from cayu import EventType, Message
from cayu.sessions import ForkSessionRequest, ResumeRequest
from cayu.sessions.forks import ForkRequestConflict

__all__ = ["store_factory"]


async def _resume(app, session_id: str) -> None:
    message = Message.text("user", "thursday")
    await _drain(app.resume(ResumeRequest(session_id=session_id, messages=[message])))


async def _fork(app, source: str, child: str | None, **options) -> str:
    request = ForkSessionRequest(source_session_id=source, session_id=child, **options)
    events = await _drain(app.fork_session(request))
    return next(event.session_id for event in events if event.type is EventType.SESSION_FORKED)


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("since", ["untouched", "child ran", "source ran", "another request"])
def test_the_loser_of_a_fork_race_gets_the_child_its_own_request_made(
    store_factory, monkeypatch: pytest.MonkeyPatch, since: str, named: bool
) -> None:
    async def scenario() -> None:
        stores = store_factory(), store_factory()
        winner, loser = (_app(_provider("thu ok"), session_store=store) for store in stores)
        source = await _compacted_source(winner)
        create = type(stores[1]).create_profiled_fork
        won: list[str] = []
        after = []

        async def after_the_winner(self, **arguments):
            if not won:
                won.append("")
                options = {"metadata": {"by": "another"}} if since == "another request" else {}
                won[0] = await _fork(winner, source, "child" if named else None, **options)
                if since in ("child ran", "another request"):
                    await _resume(winner, won[0])
                elif since == "source ran":
                    await _resume(winner, source)
                after.append(await self.load(won[0]))
            return await create(self, **arguments)

        with monkeypatch.context() as patched:
            patched.setattr(type(stores[1]), "create_profiled_fork", after_the_winner)
            if since == "another request" and named:
                # The same answer as when it had come later.
                with pytest.raises(ForkRequestConflict, match="conflicts with the exact"):
                    await _fork(loser, source, "child")
            else:
                lost = await _fork(loser, source, "child" if named else None)
                assert (lost == won[0]) is (since != "another request")
        assert await stores[1].load(won[0]) == after[0]
        await _close(*stores)

    asyncio.run(scenario())
