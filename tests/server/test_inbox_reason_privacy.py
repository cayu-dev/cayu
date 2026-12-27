"""What a person writes with a decision is published under every secret scope."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from tests.server.test_server_inbox import (
    _as,
    _authenticate,
    _durable_app,
    _items,
    _pause,
    _portal,
    _settle,
    _supervision,
    _wait_for_status,
)

from cayu.server import ServerConfig, create_server

REASON = "The amount is wrong"


def configure_scope(app, scope):
    if scope == "dynamic":
        from cayu.environments import Environment, EnvironmentSpec
        from cayu.vaults.static import StaticVault

        app.register_environment(
            Environment(
                EnvironmentSpec(name="dynamic"), vault=StaticVault({"unused": "different-secret"})
            ),
            default=True,
        )


async def retain_unknown_scope(app, session_id):
    checkpoint = await app.session_store.load_checkpoint(session_id)

    def withhold(value):
        if isinstance(value, dict):
            return {
                k: "unknown" if k == "secret_resolution_scope" else withhold(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [withhold(v) for v in value]
        return value

    await app.session_store.checkpoint(session_id, withhold(checkpoint))


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("scope", ["static", "dynamic", "unknown"])
@pytest.mark.parametrize("decision", ["approve", "deny", "answer"])
def test_an_inbox_reason_is_published_under_every_secret_scope(backend, scope, decision, tmp_path):
    app = _durable_app(backend, tmp_path)
    configure_scope(app, scope)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "reason-scope", "asker" if decision == "answer" else "approver")
        if scope == "unknown":
            _portal(client).call(retain_unknown_scope, app, "reason-scope")
        [item] = _items(client, "signer")
        body = {"decision": decision, "reason": REASON}
        if decision == "answer":
            body["answer"] = "staging"
        response = _settle(client, item["id"], "signer", **body)
        assert response.status_code == 200, response.text
        _wait_for_status(client, app, "reason-scope")
        assert response.json()["item"]["settlement"]["reason"] == REASON
        state = client.get(f"/api/inbox/{item['id']}", headers=_as("signer"))
        assert state.json()["settlement"]["reason"] == REASON
        replay = _settle(client, item["id"], "signer", **body)
        assert replay.status_code == 200 and replay.json()["replayed"]
        assert replay.json()["item"]["settlement"]["reason"] == REASON
        changed = _settle(client, item["id"], "signer", **{**body, "reason": "different"})
        assert changed.status_code == 409
        durable = _portal(client).call(app.session_store.load_events, "reason-scope")
        events = client.get("/api/sessions/reason-scope/events", headers=_as("signer"))
        from cayu.server.contracts import SESSION_FOLLOW_PATH

        follow = client.get(
            "/api" + SESSION_FOLLOW_PATH.replace("{session_id}", "reason-scope"),
            headers=_as("signer"),
        )
        assert events.status_code == follow.status_code == 200
        supervision = _supervision(client, "signer")
        assert any(touch["reason"] == REASON for touch in supervision)
        for view in (repr(durable), events.text, follow.text):
            assert REASON in view


@pytest.mark.parametrize("scope", ["static", "dynamic", "unknown"])
def test_direct_denial_projects_operator_metadata_without_altering_private_request(scope, tmp_path):
    from cayu.events import EventType

    app = _durable_app("memory", tmp_path)
    configure_scope(app, scope)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "direct-denial", "approver")
        if scope == "unknown":
            _portal(client).call(retain_unknown_scope, app, "direct-denial")
        [action] = client.get("/api/pending-actions", headers=_as("signer")).json()["actions"]
        response = client.post(
            "/api/tool-approvals/resolve",
            headers=_as("signer"),
            json={
                "session_id": action["session"]["id"],
                "approval_id": action["approval_id"],
                "tool_round_id": action["round_id"],
                "tool_call_id": action["tool_call_id"],
                "decision": "deny",
                "reason": REASON,
                "metadata": {"provided": REASON},
            },
        )
        assert response.status_code == 200, response.text
        events = _portal(client).call(app.session_store.load_events, "direct-denial")
        denied = next(
            event for event in events if event.type == EventType.TOOL_CALL_APPROVAL_DENIED
        )
        assert denied.payload["reason"] == REASON
        assert denied.payload["metadata"] == {"provided": REASON}
        # The model reads why, too.
        assert denied.payload["result"]["content"].endswith(REASON)
