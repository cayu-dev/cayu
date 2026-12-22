"""Recover a worker lost while carrying out an answer across a runtime upgrade."""

import asyncio
import os

import pytest
from tests.runtime.test_orphaned_session_fast_reconciliation import _foreground_application
from tests.runtime.test_orphaned_session_reconciliation import _orphan, _request

from cayu import EventType, SessionStatus
from cayu.approvals.user_input import UserInputResponse
from cayu.runtime import _execution_profile_continuation
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.sessions.queries import SessionQuery
from cayu.storage import open_application_stores


def _die_after_answer():
    async def run():
        stores = open_application_stores(
            os.environ["CAYU_ORPHAN_TEST_DATABASE_URL"],
            sqlite_path=os.environ["CAYU_ORPHAN_TEST_STORE"],
            event_watchers=False,
        )
        runtime = _execution_profile_continuation._runtime_version
        if os.environ["CAYU_ORPHAN_TEST_CRASH"] == "upgrade":
            _execution_profile_continuation._runtime_version = lambda: "0.15.0"
        first = _foreground_application(stores, register_environment=True, gated="input")
        async for _ in first.run(_request("parent")):
            pass
        [child] = (
            await stores.session_store.list_sessions(SessionQuery(parent_session_id="parent"))
        ).sessions
        question = (await stores.session_store.load_checkpoint(child.id))["pending_user_input"]
        await first.aclose()
        _execution_profile_continuation._runtime_version = runtime
        second = _foreground_application(stores, register_environment=True, gated="input")
        async for _ in second.resolve_user_input(
            UserInputResponse(session_id=child.id, input_id=question["input_id"], answer="continue")
        ):
            pass
        raise AssertionError("The worker never reached the crashing external tool")

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["control", "upgrade"])
def test_reconcile_accepted_question_after_runtime_adoption_without_environment(tmp_path, mode):
    path = tmp_path / "cayu.db"
    url = f"sqlite:///{path}"
    _orphan(
        path, "parent", database_url=url, crash=mode, entry="_die_after_answer", module=__name__
    )

    async def scenario():
        stores = open_application_stores(url, sqlite_path=path, event_watchers=False)
        store = stores.session_store
        app = _foreground_application(stores, register_environment=False, gated="input")
        try:
            [child] = (await store.list_sessions(SessionQuery(parent_session_id="parent"))).sessions
            assert child.status is SessionStatus.RUNNING
            assert (await store._inspect_session_execution_owner(child.id)).state == "owner_lost"
            gate = (await store.load_checkpoint(child.id))["pending_user_input"]
            assert any(
                e.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                and e.payload.get("decision") == "adopted"
                for e in await store.load_events(child.id)
            ) == (mode == "upgrade")
            outcomes = [await app.reconcile_orphaned_sessions() for _ in range(2)]
            current = await store.load(child.id)
            assert current.status is SessionStatus.INTERRUPTED, [
                [result.message for result in sweep] for sweep in outcomes
            ]
            assert (await store.load_checkpoint(child.id))["pending_user_input"] == gate
            effect = await ToolEffectStateOwner(store).resolve_call(
                current, tool_round_id=gate["tool_round_id"], tool_call_id="call-1"
            )
            assert effect.state == "outcome_unknown"
        finally:
            await app.aclose()
            await stores.close()

    asyncio.run(scenario())
