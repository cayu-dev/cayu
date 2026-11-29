"""Notices in the inbox: listed after session items, acknowledged once, resolved by the app."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from tests.server.test_server_inbox import _app, _as, _pause, _settle

from cayu.notices import InMemoryNoticeStore
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.server.inbox import InboxItemScope

# Neutral callers; `_as(name)` sends `<name>-token`.
_CALLERS = {"operator-a-token": "operator-a", "operator-b-token": "operator-b"}


def _authenticate(request: Request) -> AuthContext:
    token = request.headers.get("Authorization", "").removeprefix("Bearer ")
    if token not in _CALLERS:
        raise HTTPException(status_code=401, detail="Missing or invalid credentials.")
    return AuthContext(subject=_CALLERS[token])


def _client(app, **options) -> TestClient:
    return TestClient(create_server(app, config=ServerConfig.protected(_authenticate), **options))


def _items(client: TestClient, person: str, **params) -> list[dict]:
    """Every page: notices, like knowledge proposals, start a page of their own."""

    items, cursor = [], None
    for _ in range(20):
        page = client.get(
            "/api/inbox",
            params={**params, **({"cursor": cursor} if cursor else {})},
            headers=_as(person),
        )
        assert page.status_code == 200, page.text
        items += page.json()["items"]
        cursor = page.json()["next_cursor"]
        if cursor is None:
            return items
    raise AssertionError("The inbox did not end.")


def _call(client: TestClient, coroutine_function, *args, **kwargs):
    portal = client.portal
    assert portal is not None
    return portal.call(lambda: coroutine_function(*args, **kwargs))


def test_notices_are_listed_counted_and_acknowledged_once() -> None:
    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app) as client:
        _pause(client, app, "deploy-question", "asker")
        _call(client, app.raise_notice, "scan", "Scans are failing", text="disk full")
        _call(client, app.raise_notice, "quota", "Quota nearly used", severity="info")

        items = _items(client, "operator-a")
        assert [item["kind"] for item in items] == ["question", "notice", "notice"]
        quota, scan = items[1], items[2]
        assert scan["title"] == "Scans are failing" and scan["detail"] == "disk full"
        assert scan["notice"] == {"key": "scan", "occurrence": 1, "severity": "warning"}
        assert scan["decisions"] == ["acknowledge"] and scan["session_id"] is None
        assert quota["notice"]["severity"] == "info"

        # One item a page still reaches every item, then ends.
        seen, cursor = [], None
        for _ in range(5):
            params = {"limit": 1, **({"cursor": cursor} if cursor else {})}
            page = client.get("/api/inbox", params=params, headers=_as("operator-a")).json()
            seen += [item["id"] for item in page["items"]]
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert seen == [item["id"] for item in items]
        only = _items(client, "operator-a", kind="notice")
        assert [item["id"] for item in only] == [quota["id"], scan["id"]]
        by_session = _items(client, "operator-a", session_id="deploy-question")
        assert [item["kind"] for item in by_session] == ["question"]
        counts = client.get("/api/inbox/counts", headers=_as("operator-a")).json()
        assert counts["counts"]["notice"] == 2 and counts["total_count"] == 3

        assert (
            _settle(client, scan["id"], "operator-a", decision="answer", answer="x").status_code
            == 422
        )
        settled = _settle(client, scan["id"], "operator-a", decision="acknowledge", reason="On it.")
        assert settled.status_code == 200, settled.text
        body = settled.json()
        assert body["replayed"] is False
        assert body["item"]["settlement"]["decision"] == "acknowledge"
        assert body["item"]["settlement"]["decided_by"]["subject"] == "operator-a"
        assert body["item"]["settlement"]["reason"] == "On it."
        again = _settle(client, scan["id"], "operator-b", decision="acknowledge")
        assert again.status_code == 200 and again.json()["replayed"] is True
        assert [item["id"] for item in _items(client, "operator-b")][1:] == [quota["id"]]


def test_a_resolved_notice_settles_and_a_new_occurrence_is_a_new_item() -> None:
    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app) as client:
        _call(client, app.raise_notice, "scan", "Scans are failing")
        [first] = _items(client, "operator-a")
        _call(client, app.resolve_notice, "scan")
        assert _items(client, "operator-a") == []
        state = client.get(f"/api/inbox/{first['id']}", headers=_as("operator-a")).json()
        assert state["status"] == "settled" and state["settlement"]["decision"] == "resolve"
        refused = _settle(client, first["id"], "operator-a", decision="acknowledge")
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "already_settled"

        _call(client, app.raise_notice, "scan", "Scans are failing again")
        [second] = _items(client, "operator-a")
        assert second["id"] != first["id"] and second["notice"]["occurrence"] == 2
        old = client.get(f"/api/inbox/{first['id']}", headers=_as("operator-a")).json()
        assert old["status"] == "superseded"


def test_an_access_rule_decides_who_sees_notices() -> None:
    async def only_operator_a(person, scope: InboxItemScope) -> bool:
        return scope.kind != "notice" or person.subject == "operator-a"

    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app, inbox_access=only_operator_a) as client:
        _call(client, app.raise_notice, "scan", "Scans are failing")
        [item] = _items(client, "operator-a")
        assert _items(client, "operator-b") == []
        assert client.get(f"/api/inbox/{item['id']}", headers=_as("operator-b")).status_code == 404
        hidden = _settle(client, item["id"], "operator-b", decision="acknowledge")
        assert hidden.status_code == 404


def test_without_a_notice_store_the_inbox_lists_none() -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "deploy-question", "asker")
        assert [item["kind"] for item in _items(client, "operator-a")] == ["question"]
        counts = client.get("/api/inbox/counts", headers=_as("operator-a")).json()
        assert counts["counts"]["notice"] == 0


def test_a_notice_is_listed_and_read_with_its_whole_text() -> None:
    app = _app(notice_store=InMemoryNoticeStore())
    text = "".join(f"frame {n}: scan step failed\n" for n in range(400))
    with _client(app) as client:
        _call(client, app.raise_notice, "scan", "Scans are failing", text=text)
        [item] = _items(client, "operator-a")
        assert item["detail"] == text
        state = client.get(f"/api/inbox/{item['id']}", headers=_as("operator-a")).json()
        assert state["item"]["detail"] == text
