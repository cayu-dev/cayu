"""Notices in the inbox: listed after session items, acknowledged once, resolved by the app."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from tests.core.test_notices import _receiver
from tests.server.test_server_inbox import _app, _as, _pause, _settle

from cayu.human_attention_handoff import HumanAttentionHandoff
from cayu.notices import InMemoryNoticeStore, NoticeAmount, NoticeQuestion
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.server.inbox import InboxItemScope
from cayu.vaults.redaction import SecretRedactor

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
        assert scan["notice"] == {
            "key": "scan",
            "occurrence": 1,
            "severity": "warning",
            "role": None,
            "agent": None,
            "link": None,
            "fields": [],
        }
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


def test_a_role_lists_only_what_the_caller_may_see_and_reveals_nothing_else() -> None:
    async def not_hidden(person, scope: InboxItemScope) -> bool:
        assert scope.notice is not None and scope.notice.role == "analyst"
        return person.subject == "operator-a" and not scope.notice.key.startswith("hidden")

    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app, inbox_access=not_hidden) as client:
        for n in range(30):
            _call(client, app.raise_notice, f"hidden-{n:02d}", "Hidden", role="analyst")
        _call(client, app.raise_notice, "shown", "Shown", role="analyst")
        _call(client, app.raise_notice, "other", "Other", role="trader")

        def page(person: str, **params) -> dict:
            return client.get(
                "/api/inbox", params={"role": "analyst", "limit": 1, **params}, headers=_as(person)
            ).json()

        # Thirty hidden notices, read one a page, leave no empty page behind.
        first = page("operator-a")
        assert [item["notice"]["key"] for item in first["items"]] == ["shown"]
        assert page("operator-a", cursor=first["next_cursor"]) == {
            "items": [],
            "next_cursor": None,
            "has_more": False,
            "issues": [],
        }
        nobody = page("operator-b")
        assert nobody["items"] == [] and nobody["next_cursor"] is None
        counts = client.get(
            "/api/inbox/counts", params={"role": "analyst"}, headers=_as("operator-a")
        ).json()
        assert counts["counts"] is None and counts["unavailable_reason"] == "access_limited"
        # A cursor belongs to the role it was given for.
        moved = client.get(
            "/api/inbox",
            params={"role": "trader", "cursor": first["next_cursor"]},
            headers=_as("operator-a"),
        )
        assert moved.status_code == 422


def test_a_notice_is_listed_by_role_with_its_details() -> None:
    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app) as client:
        _pause(client, app, "deploy-question", "asker")
        _call(
            client,
            app.raise_notice,
            "claim",
            "Ready",
            role="analyst",
            agent="claims",
            link="/claims/1",
            fields={"claimed": NoticeAmount(Decimal("1250.10"), "USD")},
        )
        _call(client, app.raise_notice, "scan", "Scans are failing")
        [item] = _items(client, "operator-a", role="analyst")
        assert item["notice"] == {
            "key": "claim",
            "occurrence": 1,
            "severity": "warning",
            "role": "analyst",
            "agent": "claims",
            "link": "/claims/1",
            "fields": [
                {"name": "claimed", "type": "amount", "value": "1250.10", "currency": "USD"}
            ],
        }
        assert _items(client, "operator-a", role="analyst", kind="approval") == []
        assert len(_items(client, "operator-a")) == 3
        counts = client.get(
            "/api/inbox/counts", params={"role": "analyst"}, headers=_as("operator-a")
        ).json()
        assert counts["total_count"] == counts["counts"]["notice"] == 1
        # A role notice can name is refused.
        too_long = client.get("/api/inbox", params={"role": "x" * 700}, headers=_as("operator-a"))
        assert too_long.status_code == 422


def test_an_access_rule_that_reads_the_role_decides_about_a_notice_without_one() -> None:
    seen = []

    async def own_role_or_nobodys(person, scope: InboxItemScope) -> bool:
        assert scope.notice is not None
        seen.append((scope.notice.key, scope.notice.role))
        role = {"operator-a": "analyst", "operator-b": "trader"}[person.subject]
        return scope.notice.role in (None, role)

    app = _app(notice_store=InMemoryNoticeStore())
    with _client(app, inbox_access=own_role_or_nobodys) as client:
        _call(client, app.raise_notice, "claim", "Ready", role="analyst")
        _call(client, app.raise_notice, "scan", "Scans are failing")
        for person, keys in (("operator-a", ["claim", "scan"]), ("operator-b", ["scan"])):
            assert [item["notice"]["key"] for item in _items(client, person)] == keys
        assert set(seen) == {("claim", "analyst"), ("scan", None)}


def test_no_path_serves_a_secret_in_a_notices_details() -> None:
    secret = "fake-test-secret-" + "0" * 12
    posted: list[dict] = []
    state = {"notices": True, "notice_pages": True, "notice_details": True}
    handoff = HumanAttentionHandoff(_receiver(posted, [], state))
    store = InMemoryNoticeStore()
    app = _app(
        notice_store=store,
        secret_redactor=SecretRedactor(secret),
        human_attention_handoff=handoff,
    )
    with _client(app) as client:
        # Stored before the secret was configured, so only what is served can hide it.
        for key, role in (("claim", f"analyst {secret}"), ("scan", "analyst")):
            _call(
                client,
                store.raise_notice,
                key,
                f"Ready {secret}",
                text=f"See {secret}",
                role=role,
                agent=f"claims {secret}",
                link=f"/claims/{secret}",
                fields={f"by {secret}": secret, "note": f"key {secret}"},
            )
        headers = _as("operator-a")
        listed = client.get("/api/inbox", headers=headers)
        ids = [item["id"] for item in listed.json()["items"]]
        assert len(ids) == 2
        assert [item["notice"]["link"] for item in listed.json()["items"]] == [None, None]
        answers = [
            listed.text,
            client.get("/api/inbox", params={"role": "analyst"}, headers=headers).text,
            client.get("/api/inbox", params={"q": "claims"}, headers=headers).text,
            *(client.get(f"/api/inbox/{item_id}", headers=headers).text for item_id in ids),
        ]
        _call(client, handoff.reconcile_once)
        assert len(posted[-1]["notices"]) == 2
        answers.append(json.dumps(posted))
        settled = _settle(client, ids[0], "operator-a", decision="acknowledge")
        assert settled.status_code == 200, settled.text
        answers += [settled.text, client.get(f"/api/inbox/{ids[0]}", headers=headers).text]
        assert all(secret not in answer for answer in answers)
        # Nor does a search tell that an item holds it.
        assert client.get("/api/inbox", params={"q": secret}, headers=headers).json()["items"] == []


def test_a_question_is_shown_until_it_is_answered_or_expires(monkeypatch) -> None:
    now = datetime(2030, 1, 5, tzinfo=UTC)
    monkeypatch.setattr("cayu.notices._now", lambda: now)
    app = _app(notice_store=InMemoryNoticeStore())
    question = NoticeQuestion(choices=("Yes", "No"), answer_by=now + timedelta(hours=1))
    with _client(app) as client:
        for key in ("answered", "expired"):
            _call(client, app.raise_notice, key, "Go on?", question=question)
        items = _items(client, "operator-a")
        assert [item["notice"]["key"] for item in items] == ["answered", "expired"]
        # The application takes the answer; seeing the question settles nothing.
        assert all(item["decisions"] == [] for item in items)
        path = f"/api/inbox/{items[0]['id']}"
        acknowledged = _settle(client, items[0]["id"], "operator-a", decision="acknowledge")
        assert acknowledged.status_code == 409
        # Trying again wouldn't help, so it doesn't say so.
        refused = acknowledged.json()["detail"]
        assert refused["code"] == "not_settleable" and "takes an answer" in refused["message"]
        assert client.get(path, headers=_as("operator-a")).json()["status"] == "pending"

        _call(client, app.answer_notice, "answered", 1, "Yes", by="person")
        settlement = client.get(path, headers=_as("operator-a")).json()["settlement"]
        assert (settlement["decision"], settlement["decided_by"]["subject"]) == ("answer", "person")
        now += timedelta(hours=1)
        assert _items(client, "operator-a") == []
        counts = client.get("/api/inbox/counts", headers=_as("operator-a")).json()
        assert counts["counts"]["notice"] == 0
        # Whoever kept the item's id learns that it ended, also once it is resolved.
        for _read in range(2):
            path = f"/api/inbox/{items[1]['id']}"
            state = client.get(path, headers=_as("operator-a")).json()
            assert (state["status"], state["settlement"]["decision"]) == ("settled", "expire")
            late = _settle(client, items[1]["id"], "operator-a", decision="acknowledge")
            assert late.status_code == 409 and late.json()["detail"]["code"] == "expired"
            _call(client, app.resolve_notice, "expired")


def test_every_inbox_read_agrees_around_a_questions_deadline(monkeypatch) -> None:
    clock = [datetime(2030, 1, 5, tzinfo=UTC)]
    monkeypatch.setattr("cayu.notices._now", lambda: clock[0])
    answer_by = clock[0] + timedelta(hours=1)
    app = _app(notice_store=InMemoryNoticeStore())
    question = NoticeQuestion(answer_by=answer_by)
    with _client(app) as client:
        for key in ("a", "b", "c"):
            _call(client, app.raise_notice, key, "Go on?", question=question)
        ids = [item["id"] for item in _items(client, "operator-a")]

        def read() -> tuple:
            counts = client.get("/api/inbox/counts", headers=_as("operator-a")).json()
            states = [
                client.get(f"/api/inbox/{i}", headers=_as("operator-a")).json()["status"]
                for i in ids
            ]
            listed = [item["id"] for item in _items(client, "operator-a", kind="notice")]
            return counts["counts"]["notice"], listed, states

        for now, waits in (
            (answer_by - timedelta(microseconds=1), True),
            (answer_by, False),
            (answer_by + timedelta(days=1), False),
        ):
            clock[0] = now
            expected = (3, ids, ["pending"] * 3) if waits else (0, [], ["settled"] * 3)
            assert read() == expected

        # Asked again, it is a new item and the old one is replaced.
        later = NoticeQuestion(answer_by=clock[0] + timedelta(hours=1))
        _call(client, app.raise_notice, "b", "Go on?", question=later, reopen=1)
        count, [again], states = read()
        assert count == 1 and again not in ids and states == ["settled", "superseded", "settled"]


def test_a_question_that_expires_between_two_pages_or_after_the_count_is_not_listed(
    monkeypatch,
) -> None:
    clock = [datetime(2030, 1, 5, tzinfo=UTC)]
    monkeypatch.setattr("cayu.notices._now", lambda: clock[0])
    app = _app(notice_store=InMemoryNoticeStore())
    question = NoticeQuestion(answer_by=clock[0] + timedelta(hours=1))
    with _client(app) as client:
        for key in ("a", "b", "c", "d"):
            asks = question if key in "bc" else None
            _call(client, app.raise_notice, key, "Go on?", question=asks)
        counts = client.get("/api/inbox/counts", headers=_as("operator-a")).json()
        assert counts["counts"]["notice"] == 4
        params: dict = {"kind": "notice", "limit": 1}
        keys = []
        for _ in range(10):
            page = client.get("/api/inbox", params=params, headers=_as("operator-a")).json()
            keys += [item["notice"]["key"] for item in page["items"]]
            clock[0] = question.answer_by
            if page["next_cursor"] is None:
                break
            params["cursor"] = page["next_cursor"]
        assert keys == ["a", "d"]
        counts = client.get("/api/inbox/counts", headers=_as("operator-a")).json()
        assert counts["counts"]["notice"] == 2
