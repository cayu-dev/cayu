"""The write that ends a session for a close names what the close still owes below it."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from tests.core.test_abandoned_session_resume import (
    _child,
    _crash_child,
    _Proposal,
    _proposal_app,
)
from tests.core.test_session_execution_presence import _stores
from tests.core.test_tool_call_subjects import FIRST, SECOND, Pay, PayV2, _app, _ask
from tests.runtime.runtime_provider_support import VersionedFakeProvider

from cayu import Message, RunRequest, SessionStatus, ToolEffect
from cayu.runtime import _session_abandonment
from cayu.sessions.records import SessionIdentity

REASON = "No longer needed."


@pytest.mark.parametrize("by", ["a repeated close", "the sweep"])
@pytest.mark.parametrize("provider", ["registered", "gone"])
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_what_is_below_a_lost_run_is_closed_later(
    backend, provider, by, monkeypatch, request, sqlite_resources, tmp_path
):
    async def scenario():
        async with _stores(backend, request, sqlite_resources) as (store, reopen):
            receipt, root = tmp_path / "receipt", "lost-" + uuid4().hex
            await _crash_child(
                _child(store, backend, request, receipt, root, ToolEffect.EXTERNAL, "crash")
            )
            sessions = reopen()
            model = VersionedFakeProvider([])
            if provider == "gone":
                model.name = "another"
            app = _proposal_app(
                sessions, _Proposal(ToolEffect.EXTERNAL, receipt), model, lease_seconds=1.5
            )

            async def below(name, parent, *steps):
                await sessions.create(
                    RunRequest(
                        agent_name="assistant",
                        session_id=name,
                        parent_session_id=parent,
                        messages=[Message.text("user", "go on")],
                    ),
                    identity=SessionIdentity(provider_name="fake", model="fake-model"),
                )
                status = SessionStatus.PENDING
                for following in steps:
                    await sessions.transition_status(
                        name, from_statuses={status}, to_status=following
                    )
                    status = following
                return name

            finished = await below(
                f"{root}-finished", root, SessionStatus.RUNNING, SessionStatus.COMPLETED
            )
            owed = [await below(f"{root}-below", finished)]
            if provider == "registered":
                owed.append(await below(f"{root}-child", root))

            async def is_gone(*_arguments, **_options):
                raise ConnectionError("The process is gone.")

            async def of(name):
                return (await sessions.load(name)).status

            with monkeypatch.context() as stopping:
                # Right after the write that ended the session, whatever comes next.
                for step in ("_close_below", "_finish"):
                    stopping.setattr(_session_abandonment.SessionAbandonment, step, is_gone)
                with pytest.raises(ConnectionError):
                    await app.close_session(root, reason=REASON)
            assert await of(root) is SessionStatus.FAILED
            assert [await of(name) for name in owed] == [SessionStatus.PENDING] * len(owed)

            later = await below(f"{root}-later", finished)
            if by == "the sweep":
                await app.recover_abandoned_sessions(inactive_for_seconds=0)
            else:
                await app.close_session(root, reason="Again.")
            assert [await of(name) for name in owed] == [SessionStatus.FAILED] * len(owed)
            # Started after the close began, so it isn't part of it.
            assert await of(later) is SessionStatus.PENDING
            for name in owed:
                record = (await sessions.load_checkpoint(name))["abandoned_session"]
                assert record["metadata"]["reason"] == REASON

    asyncio.run(scenario())


async def _below_a_proposal(old, status):
    await old.session_store.create(
        RunRequest(
            agent_name="payer",
            session_id="below",
            parent_session_id=FIRST,
            messages=[Message.text("user", "go on")],
        ),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )
    if status is SessionStatus.RUNNING:
        await old.session_store.transition_status(
            "below", from_statuses={SessionStatus.PENDING}, to_status=status
        )


def test_a_proposal_that_is_replaced_owes_what_is_below_it_from_its_ending_write(monkeypatch):
    async def scenario():
        old = _app(Pay())
        await _ask(old)
        await _below_a_proposal(old, SessionStatus.PENDING)
        app = _app(PayV2(), old.session_store)

        async def is_gone(*_arguments, **_options):
            raise ConnectionError("The process is gone.")

        with monkeypatch.context() as stopping:
            stopping.setattr(_session_abandonment.SessionAbandonment, "_close_below", is_gone)
            with pytest.raises(ConnectionError):
                await _ask(app)
        assert (await app.session_store.load(FIRST)).status is SessionStatus.FAILED
        assert (await app.session_store.load("below")).status is SessionStatus.PENDING
        assert (await _ask(app)).session_id == SECOND
        await app.recover_abandoned_sessions(inactive_for_seconds=0)
        assert (await app.session_store.load("below")).status is SessionStatus.FAILED
        await old.aclose()
        await app.aclose()

    asyncio.run(scenario())


def test_a_proposal_with_a_running_session_below_it_is_not_replaced():
    async def scenario():
        old = _app(Pay())
        await _ask(old)
        await _below_a_proposal(old, SessionStatus.RUNNING)
        app = _app(PayV2(), old.session_store)
        assert (await _ask(app)).session_id == FIRST
        assert (await app.session_store.load(FIRST)).status is SessionStatus.INTERRUPTED
        await old.aclose()
        await app.aclose()

    asyncio.run(scenario())
