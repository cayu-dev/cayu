"""A published assistant step can still owe its recorded budget settlement."""

import asyncio
import os

import pytest
from tests.runtime.test_orphaned_model_work_reconciliation import (
    _application,
    _budget_settled_once,
    _slot,
    _stores,
)
from tests.runtime.test_orphaned_session_reconciliation import _orphan, _request

from cayu import EventType, SessionStatus
from cayu.sessions._model_completion_publication import model_step_publication_from_checkpoint


def _die_after_publication():
    async def worker():
        stores = _stores(
            os.environ["CAYU_ORPHAN_TEST_DATABASE_URL"], os.environ["CAYU_ORPHAN_TEST_STORE"]
        )
        store = stores.session_store
        app = _application(store, "answered_tools", environment=_slot(), crash=True)
        publish = type(store).promote_model_completion_stage

        async def die(self, session_id, **kwargs):
            await publish(self, session_id, **kwargs)
            os._exit(137)

        type(store).promote_model_completion_stage = die
        async for _ in app.run(_request("scan")):
            pass

    asyncio.run(worker())


@pytest.mark.parametrize("registered", [True, False])
def test_reconcile_spend_on_published_step_even_without_environment(tmp_path, registered):
    path = tmp_path / "cayu.db"
    url = f"sqlite:///{path}"
    _orphan(path, "scan", database_url=url, module=__name__, entry="_die_after_publication")

    async def scenario():
        stores = _stores(url, path)
        store = stores.session_store
        app = _application(store, "answered_tools", environment=_slot() if registered else None)
        try:
            assert await store.load_active_model_completion_stage("scan") is None
            pointer = model_step_publication_from_checkpoint(await store.load_checkpoint("scan"))
            step = await store.load_model_completion_stage("scan", pointer.stage_id)
            assert step.reservation_ids
            for reservation_id in step.reservation_ids:
                reservation = await stores.budget_ledger.load_reservation(reservation_id)
                assert reservation.status == "active" and reservation.dispatch_id is not None
            assert any(e.type is EventType.MODEL_COMPLETED for e in await store.load_events("scan"))
            [recovered] = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            expected = SessionStatus.INTERRUPTED if registered else SessionStatus.FAILED
            assert recovered.status is expected, recovered.message
            assert not await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            await _budget_settled_once(stores, step, conservative=False)
        finally:
            await app.aclose()
            await stores.close()

    asyncio.run(scenario())
