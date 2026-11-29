"""Notices in the inbox: listed after session items, acknowledged once, resolved by the app."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from tests.server.test_server_inbox import _app, _as, _authenticate, _pause, _settle

from cayu.notices import InMemoryNoticeStore
from cayu.server import ServerConfig, create_server
from cayu.server.inbox import InboxItemScope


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

        items = _items(client, "priya")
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
            page = client.get("/api/inbox", params=params, headers=_as("priya")).json()
            seen += [item["id"] for item in page["items"]]
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert seen == [item["id"] for item in items]
        only = _items(client, "priya", kind="notice")
        assert [item["id"] for item in only] == [quota["id"], scan["id"]]
        by_session = _items(client, "priya", session_id="deploy-question")
        assert [item["kind"] for item in by_session] == ["question"]
        counts = client.get("/api/inbox/counts", headers=_as("priya")).json()
        assert counts["counts"]["notice"] == 2 and counts["total_count"] == 3

        assert (
            _settle(client, scan["id"], "priya", decision="answer", answer="x").status_code == 422
        )
        settled = _settle(client, scan["id"], "priya", decision="acknowledge", reason="On it.")
        assert settled.status_code == 200, settled.text
        body = settled.json()
        assert body["replayed"] is False
        assert body["item"]["settlement"]["decision"] == "acknowledge"
        assert body["item"]["settlement"]["decided_by"]["subject"] == "priya"
        assert body["item"]["settlement"]["reason"] == "On it."
        again = _settle(client, scan["id"], "tom", decision="acknowledge")
        assert again.status_code == 200 and again.json()["replayed"] is True
        assert [item["id"] for item in _items(client, "tom")][1:] == [quota["id"]]


def test_a_resolved_notice_settles_and_a_new_occurrence_is_a_new_item() -> None:
    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app) as client:
        _call(client, app.raise_notice, "scan", "Scans are failing")
        [first] = _items(client, "priya")
        _call(client, app.resolve_notice, "scan")
        assert _items(client, "priya") == []
        state = client.get(f"/api/inbox/{first['id']}", headers=_as("priya")).json()
        assert state["status"] == "settled" and state["settlement"]["decision"] == "resolve"
        refused = _settle(client, first["id"], "priya", decision="acknowledge")
        assert refused.status_code == 409
        assert refused.json()["detail"]["code"] == "already_settled"

        _call(client, app.raise_notice, "scan", "Scans are failing again")
        [second] = _items(client, "priya")
        assert second["id"] != first["id"] and second["notice"]["occurrence"] == 2
        old = client.get(f"/api/inbox/{first['id']}", headers=_as("priya")).json()
        assert old["status"] == "superseded"


def test_an_access_rule_decides_who_sees_notices() -> None:
    async def only_priya(person, scope: InboxItemScope) -> bool:
        return scope.kind != "notice" or person.subject == "priya"

    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app, inbox_access=only_priya) as client:
        _call(client, app.raise_notice, "scan", "Scans are failing")
        [item] = _items(client, "priya")
        assert _items(client, "tom") == []
        assert client.get(f"/api/inbox/{item['id']}", headers=_as("tom")).status_code == 404
        hidden = _settle(client, item["id"], "tom", decision="acknowledge")
        assert hidden.status_code == 404


def test_without_a_notice_store_the_inbox_lists_none() -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "deploy-question", "asker")
        assert [item["kind"] for item in _items(client, "priya")] == ["question"]
        counts = client.get("/api/inbox/counts", headers=_as("priya")).json()
        assert counts["counts"]["notice"] == 0
