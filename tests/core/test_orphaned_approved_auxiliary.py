"""An approved tool can lose its worker while waiting on nested inference."""

import asyncio
import os

import pytest
from tests.runtime.test_orphaned_model_work_reconciliation import (
    _budget,
    _budget_settled_once,
    _Provider,
    _Summarize,
    _unfinished,
)
from tests.runtime.test_orphaned_session_reconciliation import _orphan, _request, _slot, _stores

from cayu import AgentSpec, CayuApp, EventType, SessionStatus
from cayu.approvals import ToolApprovalRequest
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy


def _app(store, *, registered, crash=False):
    app = CayuApp(session_store=store, budget_policy=_budget(), enable_logging=False)
    app.register_provider(_Provider("auxiliary", crash=crash), default=True)
    app.register_agent(
        AgentSpec(name="scanner", model="fake-model"),
        tools=[_Summarize()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["summarize"]),
    )
    if registered:
        slot = _slot()
        app.register_environment_factory(slot.environment.spec, slot)
    return app


def _run_worker():
    async def run():
        stores = _stores(
            os.environ["CAYU_ORPHAN_TEST_DATABASE_URL"], os.environ["CAYU_ORPHAN_TEST_STORE"]
        )
        app = _app(stores.session_store, registered=True, crash=True)
        async for _ in app.run(_request("scan")):
            pass
        approval = (await stores.session_store.load_checkpoint("scan"))["pending_tool_approval"]
        async for _ in app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id="scan",
                approval_id=approval["approval_id"],
                tool_call_id=approval["tool_call_id"],
                tool_round_id=approval["tool_round_id"],
                decision="approve",
            )
        ):
            pass
        raise AssertionError("Worker never reached nested inference")

    asyncio.run(run())


@pytest.mark.parametrize("registered", [True, False])
def test_reconcile_approved_call_lost_in_nested_inference(tmp_path, registered):
    path = tmp_path / "sessions.sqlite"
    url = f"sqlite:///{path}"
    _orphan(path, "scan", database_url=url, module=__name__)

    async def scenario():
        stores = _stores(url, path)
        store = stores.session_store
        app = _app(store, registered=registered)
        try:
            stage = await _unfinished(store, "auxiliary")
            assert (await store._inspect_session_execution_owner("scan")).state == "owner_lost"
            intent = (await store.load_checkpoint("scan"))["approval_resolution_intent"]
            results = [await app.reconcile_orphaned_sessions() for _ in range(2)]
            session = await store.load("scan")
            assert session.status is SessionStatus.INTERRUPTED, [
                r.message for page in results for r in page
            ]
            assert (await store.load_checkpoint("scan"))["approval_resolution_intent"] == intent
            assert await store.load_active_model_completion_stage("scan") is None
            await _budget_settled_once(stores, stage, conservative=True)
            events = await store.load_events("scan")
            assert sum(e.type is EventType.TOOL_CALL_STARTED for e in events) == 1
        finally:
            await app.aclose()
            await stores.close()

    asyncio.run(scenario())
