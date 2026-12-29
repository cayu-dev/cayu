"""An answer that arrives while the asking run still pauses is a 409 that says to retry."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi.testclient import TestClient
from tests.core._run_once_process import identity
from tests.server.test_provider_setup_errors import _app
from tests.server.test_server_inbox import _as, _authenticate, _items, _respond, _settle

from cayu import Message, RunRequest, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.server import ServerConfig, create_server
from cayu.sessions import PendingActionQuery
from cayu.sessions.memory import InMemorySessionStore


class _Provider(ScriptedModelProvider):
    execution_profile_identity = identity("provider")


def test_an_answer_to_a_run_that_still_ends_is_a_409_and_then_accepted() -> None:
    store = InMemorySessionStore()

    async def ask() -> None:
        async with _app(_Provider(response_factory=_respond), store) as app:
            request = RunRequest(
                agent_name="asker", session_id="asked", messages=[Message.text("user", "go")]
            )
            async for _event in app.run(request):
                pass

    asyncio.run(ask())
    let_go = store._execution_owners["asked"]
    assert let_go.released
    # As it was before that: another process still has the session.
    store._execution_owners["asked"] = let_go.model_copy(
        update={
            "released": False,
            # Letting go raised the session's epoch.
            "run_epoch": store._sessions["asked"].run_epoch,
            "owner_id": "another-process",
            "process_identity": None,
            "lease_expires_at": datetime.now(UTC) + timedelta(hours=1),
        }
    )
    app = _app(_Provider(response_factory=_respond), store)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        [item] = _items(client, "signer")
        refused = _settle(client, item["id"], "signer", decision="answer", answer="staging")
        assert refused.status_code == 409, refused.text
        assert "send the same call again shortly" in str(refused.json()["detail"])
        assert [found["id"] for found in _items(client, "signer")] == [item["id"]]
        # The same through the route that takes the answer to a question by its id.
        paused = store._sessions["asked"]
        [question] = asyncio.run(
            store.query_pending_actions(PendingActionQuery(session_id="asked"))
        ).actions
        early = {"session_id": "asked", "input_id": question.input_id, "answer": "staging"}
        for status in (SessionStatus.RUNNING, SessionStatus.INTERRUPTED):
            store._sessions["asked"] = paused.model_copy(update={"status": status})
            refused = client.post("/api/user-input/resolve", json=early, headers=_as("signer"))
            assert refused.status_code == 409, refused.text
            assert "send the same call again shortly" in str(refused.json()["detail"])
        store._sessions["asked"] = paused

        store._execution_owners["asked"] = let_go
        accepted = _settle(client, item["id"], "signer", decision="answer", answer="staging")
        assert accepted.status_code == 200, accepted.text
