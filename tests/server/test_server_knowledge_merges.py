"""Merges in the inbox and the knowledge routes: listed with what a decision does, settled by
their maintenance decision, and hidden from whoever may not see one of their notes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from tests.core.test_knowledge_maintenance_persistence import (
    _PRIVILEGED,
    _decision,
    rejections_leave_the_replacement_pending,
)
from tests.core.test_knowledge_merge_review import _change, _erase, _merge, _now, _recreate
from tests.server.test_inbox_notices import _authenticate
from tests.server.test_server_inbox import _as

from cayu import CayuApp
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus, KnowledgeVisibility
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.server import ServerConfig, create_server
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

_ACTIVE, _ARCHIVED = KnowledgeStatus.ACTIVE, KnowledgeStatus.ARCHIVED
_PENDING = KnowledgeStatus.PENDING


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryKnowledgeStore()
    elif request.param == "sqlite":
        opened = SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite")
        yield opened
        asyncio.run(opened.close())
    else:
        # Its connections belong to one event loop, so the server and ``_run`` open their own.
        yield request.getfixturevalue("postgres_test_dsn")


def _postgres(dsn: str) -> Any:
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
    from cayu.storage.migrations import SchemaMode

    return PostgresKnowledgeStore(dsn, min_size=1, max_size=4, schema_mode=SchemaMode.CREATE)


def _run(store: Any, call: Callable[..., Awaitable[Any]], *args: Any) -> Any:
    async def run() -> Any:
        opened = _postgres(store) if isinstance(store, str) else store
        try:
            return await call(opened, *args)
        finally:
            if opened is not store:
                await opened.close()

    return asyncio.run(run())


@contextmanager
def _client(store: Any, inbox_access: Any = None, scope: Any = _PRIVILEGED) -> Iterator[TestClient]:
    opened = _postgres(store) if isinstance(store, str) else store
    app = CayuApp(knowledge_store=opened, knowledge_access_scope=scope, enable_logging=False)
    config = ServerConfig.protected(_authenticate)
    with TestClient(create_server(app, config=config, inbox_access=inbox_access)) as client:
        yield client
        if opened is not store:
            assert client.portal is not None
            client.portal.call(opened.close)


async def _reject_as_before(store: Any, merge: Any) -> None:
    """Turned down by a release that left the replacement pending."""

    with rejections_leave_the_replacement_pending(store):
        await KnowledgeReviewWorkflow(store, access_scope=_PRIVILEGED).decide_maintenance(
            merge.proposal,
            _decision(
                merge.proposal,
                kind=KnowledgeMaintenanceDecisionKind.REJECT,
                suffix=merge.replacement.id,
            ),
        )


async def _propose(store: Any, *entry_ids: str) -> None:
    for entry_id in entry_ids:
        await store.create_entry(
            KnowledgeEntry(id=entry_id, text="An ordinary proposal.", status=_PENDING),
            access_scope=_PRIVILEGED,
        )


def _get(client: TestClient, path: str, person: str = "operator-a", **params: Any) -> Any:
    found = client.get(path, params=params, headers=_as(person))
    assert found.status_code == 200, found.text
    return found.json()


def _items(client: TestClient, person: str = "operator-a") -> list[dict[str, Any]]:
    return _get(client, "/api/inbox", person, kind="knowledge")["items"]


def _counts(client: TestClient, person: str = "operator-a") -> tuple[int, int, int]:
    """What the inbox and the list of pending knowledge count, and how many the list has."""

    pending = _get(client, "/api/knowledge/pending", person)
    return (
        _get(client, "/api/inbox/counts", person)["counts"]["knowledge"],
        pending["total_entries_known"],
        len(pending["entries"]),
    )


def _settle(client, item_id: str, person: str = "operator-a", key: str = "", **body: Any) -> Any:
    headers = {**_as(person), **({"Idempotency-Key": key} if key else {})}
    return client.post(f"/api/inbox/{item_id}/settle", json=body, headers=headers)


def test_an_item_says_what_a_decision_does_and_shows_the_notes(store) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:
        [listed] = _items(client)
        assert listed["decisions"] == ["keep", "drop"]
        item = _get(client, f"/api/inbox/{listed['id']}")["item"]
        assert item["decisions"] == listed["decisions"]
        assert listed["detail"].startswith("Merges 2 notes into one. Keep: ")
        assert "Open it to read them." in listed["detail"]
        assert "Exact reviewed source content" not in listed["detail"]
        assert "Merges 2 notes into one. Keep: " in item["detail"]
        assert "2 of them are archived. Drop: they all stay as they are." in item["detail"]
        assert merge.replacement.text in item["detail"]
        for ref in merge.proposal.sources:
            assert f"{ref.entry_id}, revision 1 (archived by a keep)" in item["detail"]
            assert f"Exact reviewed source content for {ref.entry_id}." in item["detail"]
        # None of what the proposal records beside the text.
        assert merge.proposal.fingerprint not in str(item)


def test_a_keep_in_the_inbox_is_the_maintenance_decision(store) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:
        [item] = _items(client)
        kept = _settle(client, item["id"], decision="keep", reason="The same rule.")
        assert kept.status_code == 200, kept.text
        settlement = kept.json()["item"]["settlement"]
        assert settlement["decision"] == "keep" and settlement["reason"] == "The same rule."
        assert settlement["decided_by"]["subject"] == "operator-a"
        assert _run(store, _now, merge) == (_ACTIVE, [_ARCHIVED, _ARCHIVED])
        assert _items(client) == [] and _counts(client) == (0, 0, 0)
        later = _settle(client, item["id"], "operator-b", decision="drop")
        assert later.status_code == 409
        assert later.json()["detail"]["code"] == "already_settled"
        state = _get(client, f"/api/inbox/{item['id']}")
        assert state["settlement"] == settlement


def test_a_drop_in_the_inbox_archives_the_replacement(store) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:
        [item] = _items(client)
        dropped = _settle(client, item["id"], decision="drop", reason="Two different rules.")
        assert dropped.status_code == 200, dropped.text
        settlement = dropped.json()["item"]["settlement"]
        assert (settlement["decision"], settlement["reason"]) == ("drop", "Two different rules.")
        assert settlement["decided_by"]["subject"] == "operator-a"
        assert _run(store, _now, merge) == (_ARCHIVED, [_ACTIVE, _ACTIVE])
        assert _items(client) == [] and _counts(client) == (0, 0, 0)


@pytest.mark.parametrize(("action", "status"), [("approve", "active"), ("reject", "archived")])
def test_the_knowledge_routes_decide_and_replay(store, action, status) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:

        def decide(reason: str = "Read both.", key: str = "once") -> Any:
            return client.post(
                f"/api/knowledge/{merge.replacement.id}/{action}",
                headers={**_as("operator-a"), "Idempotency-Key": key},
                json={"reason": reason},
            )

        first = decide()
        assert first.status_code == 200, first.text
        assert first.json()["status"] == status and first.json()["reason"] == "Read both."
        again = decide()
        assert (again.status_code, again.json()) == (200, first.json())
        assert decide(reason="Another.").status_code == 409
        assert decide(key="twice").status_code == 409


async def _replace_note(store: Any, merge: Any) -> None:
    await _recreate(store, merge.proposal.sources[0].entry_id, text="Something else entirely.")


def test_a_note_created_again_leaves_only_a_drop_and_is_not_shown(store) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:
        [before] = _items(client)
        _run(store, _replace_note, merge)
        [listed] = _items(client)
        shown = _get(client, f"/api/inbox/{listed['id']}")["item"]
        assert before["decisions"] == ["keep", "drop"]
        assert listed["decisions"] == shown["decisions"] == ["drop"]
        assert "changed or deleted" in shown["detail"]
        assert "Something else entirely." not in shown["detail"]
        refused = _settle(client, before["id"], decision="keep")
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"]["code"] == "superseded"
        assert _items(client) == []
        assert _run(store, _now, merge) == (_ARCHIVED, [_ACTIVE, _ACTIVE])


def test_a_keep_after_a_note_changed_says_so_and_closes_the_item(store) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:
        [item] = _items(client)
        _run(store, _change, merge)
        shown = _get(client, f"/api/inbox/{item['id']}")["item"]
        [listed] = _items(client)
        assert shown["decisions"] == listed["decisions"] == ["drop"]
        assert "it can't be kept any more: drop it." in shown["detail"]
        assert "(now revision 2, active)" in shown["detail"]
        refused = _settle(client, item["id"], decision="keep")
        assert refused.status_code == 409, refused.text
        detail = refused.json()["detail"]
        assert detail["code"] == "superseded"
        assert "nothing was merged and the proposal is closed" in str(detail)
        assert _items(client) == [] and _counts(client) == (0, 0, 0)
        assert _get(client, f"/api/inbox/{item['id']}")["status"] == "superseded"
        assert _run(store, _now, merge) == (_ARCHIVED, [_ACTIVE, _ACTIVE])


@pytest.mark.parametrize("settled", [None, "keep", "drop"])
def test_an_erased_merge_is_gone_from_every_route(store, settled) -> None:
    merge = _run(store, _merge)
    with _client(store) as client:
        [item] = _items(client)
        if settled is not None:
            assert _settle(client, item["id"], decision=settled).status_code == 200
        _run(store, _erase, merge)
        assert _items(client) == [] and _counts(client) == (0, 0, 0)
        archived = _get(client, "/api/knowledge/archived")["entries"]
        assert merge.replacement.id not in [entry["entry_id"] for entry in archived]
        for path in (
            f"/api/inbox/{item['id']}",
            f"/api/knowledge/pending/{merge.replacement.id}",
            f"/api/knowledge/archived/{merge.replacement.id}",
        ):
            answer = client.get(path, headers=_as("operator-a"))
            assert answer.status_code == 404, answer.text
            assert merge.replacement.text not in answer.text
        for decision in ("keep", "drop"):
            answer = _settle(client, item["id"], decision=decision)
            assert answer.status_code == 404, answer.text


def test_one_rejected_before_is_neither_listed_nor_counted(store) -> None:
    merge = _run(store, _merge)
    _run(store, _propose, "other")
    _run(store, _reject_as_before, merge)
    with _client(store) as client:
        [item] = _items(client)
        assert "ordinary" in item["detail"] and _counts(client) == (1, 1, 1)
        # An operator who wants it gone from the store as well drops it by its id.
        gone = client.post(
            f"/api/knowledge/{merge.replacement.id}/reject", headers=_as("operator-a")
        )
        assert gone.status_code == 200, gone.text
        assert _run(store, _now, merge)[0] is _ARCHIVED


def test_who_may_not_see_one_note_learns_nothing_of_the_merge(store) -> None:
    merge = _run(store, _merge)
    hidden = merge.proposal.sources[1].entry_id

    async def rule(person, scope) -> bool:
        return (
            person.subject == "operator-a"
            or scope.knowledge is None
            or scope.knowledge.entry_id != hidden
        )

    with _client(store, rule) as client:
        [item] = _items(client)
        assert _items(client, "operator-b") == []
        for person, count in (("operator-a", 1), ("operator-b", 0)):
            pending = _get(client, "/api/knowledge/pending", person)
            assert (pending["total_entries_known"], len(pending["entries"])) == (count, count)
        assert merge.replacement.id not in str(
            _get(client, "/api/knowledge/pending/clusters", "operator-b")
        )
        replacement = merge.replacement.id
        for path, body in (
            (f"/api/inbox/{item['id']}/settle", {"decision": "keep"}),
            (f"/api/inbox/{item['id']}/settle", {"decision": "drop"}),
            (f"/api/knowledge/{replacement}/approve", {}),
            (f"/api/knowledge/{replacement}/reject", {}),
        ):
            refused = client.post(path, json=body, headers=_as("operator-b"))
            assert refused.status_code == 404, (path, refused.text)
            assert hidden not in refused.text
        for action in ("approve", "reject"):
            asked = client.post(f"/api/knowledge/{replacement}/{action}", headers=_as("operator-b"))
            absent = client.post(f"/api/knowledge/absent/{action}", headers=_as("operator-b"))
            assert asked.json() == {
                "detail": absent.json()["detail"].replace("absent", replacement)
            }
        for path in (f"/api/inbox/{item['id']}", f"/api/knowledge/pending/{replacement}"):
            assert client.get(path, headers=_as("operator-b")).status_code == 404, path
            assert client.get(path, headers=_as("operator-a")).status_code == 200, path
        assert _run(store, _now, merge) == (_PENDING, [_ACTIVE, _ACTIVE])
        # A dropped one still repeats what the note says.
        assert _settle(client, item["id"], decision="drop").status_code == 200
        for person, seen in (("operator-a", 1), ("operator-b", 0)):
            assert len(_get(client, "/api/knowledge/archived", person)["entries"]) == seen
            path = f"/api/knowledge/archived/{replacement}"
            found = client.get(path, headers=_as(person))
            assert found.status_code == (200 if seen else 404)


def _without(merge: Any, *, archived: bool) -> KnowledgeAccessScope:
    """A scope that has everything but the second note."""

    return KnowledgeAccessScope.for_namespace(
        "project:cayu",
        required_labels={"project": "cayu"},
        allowed_visibilities=list(KnowledgeVisibility),
        allowed_statuses=[_ACTIVE, _PENDING, *([_ARCHIVED] if archived else [])],
        allowed_source_ids=[
            merge.replacement.source_id,
            f"artifact:{merge.proposal.sources[0].entry_id}",
        ],
        include_expired=True,
    )


def _asked(client: TestClient, item_id: str, replacement: str, person: str) -> dict[str, int]:
    """What every route that shows or decides the item answers ``person``."""

    headers = _as(person)
    routes = {
        "item": client.get(f"/api/inbox/{item_id}", headers=headers),
        "pending": client.get(f"/api/knowledge/pending/{replacement}", headers=headers),
        "archived": client.get(f"/api/knowledge/archived/{replacement}", headers=headers),
        "keep": _settle(client, item_id, person, decision="keep"),
        "drop": _settle(client, item_id, person, decision="drop"),
        "approve": client.post(
            f"/api/knowledge/{replacement}/approve",
            headers={**headers, "Idempotency-Key": "again"},
        ),
        "reject": client.post(
            f"/api/knowledge/{replacement}/reject", headers={**headers, "Idempotency-Key": "again"}
        ),
    }
    return {name: answer.status_code for name, answer in routes.items()}


@pytest.mark.parametrize("denied_by", ["rule", "scope", "scope without archived"])
@pytest.mark.parametrize("became", ["pending", "kept", "dropped", "rejected before", "erased"])
def test_whoever_may_not_see_one_note_is_answered_as_if_it_were_absent(
    store, became, denied_by
) -> None:
    """Whatever became of the merge, and also for someone who could see it until now and
    repeats their own decision."""

    merge = _run(store, _merge)
    replacement, hidden = merge.replacement.id, merge.proposal.sources[1].entry_id
    revoked = False

    async def rule(person, scope) -> bool:
        return not (revoked and scope.knowledge is not None and scope.knowledge.entry_id == hidden)

    decision = {"kept": "keep", "dropped": "drop"}.get(became)
    with _client(store, rule) as client:
        [item] = _items(client)
        if decision is not None:
            first = _settle(client, item["id"], decision=decision)
            assert first.status_code == 200, first.text
            again = _settle(client, item["id"], decision=decision)
            assert again.status_code == 200 and again.json()["replayed"] is True
        elif became == "rejected before":
            _run(store, _reject_as_before, merge)
        elif became == "erased":
            _run(store, _erase, merge)
        if became != "erased":
            assert _get(client, f"/api/inbox/{item['id']}")["id"] == item["id"]
        if denied_by == "rule":
            revoked = True
            asked = _asked(client, item["id"], replacement, "operator-a")
            seen = str([_items(client), _get(client, "/api/knowledge/archived")])
    if denied_by != "rule":
        scope = _without(merge, archived=denied_by == "scope")
        with _client(store, scope=scope) as client:
            asked = _asked(client, item["id"], replacement, "operator-a")
            seen = str([_items(client), _get(client, "/api/knowledge/archived")])
    assert asked == dict.fromkeys(asked, 404)
    assert replacement not in seen and hidden not in seen


def test_each_page_of_the_pending_list_counts_what_is_left_of_it(store) -> None:
    for prefix in ("one", "two"):
        _run(store, _reject_as_before, _run(store, _merge, prefix))
    _run(store, _merge, "waits")
    _run(store, _propose, "a", "b")
    with _client(store) as client:
        left, cursor, seen = 3, None, []
        while True:
            page = _get(
                client,
                "/api/knowledge/pending",
                limit=1,
                **({} if cursor is None else {"cursor": cursor}),
            )
            assert page["total_entries_known"] == left, (seen, page)
            seen += [entry["entry_id"] for entry in page["entries"]]
            left -= len(page["entries"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert len(seen) == 3 and left == 0


def test_no_count_says_how_many_merges_are_left_out(store, monkeypatch) -> None:
    """With more merges than one page has, the list counts what it shows."""

    monkeypatch.setattr("cayu.server._inbox_merges._COUNT_PAGE", 1)
    for prefix in ("one", "two"):
        _run(store, _reject_as_before, _run(store, _merge, prefix))
    _run(store, _propose, "other")
    with _client(store) as client:
        assert _counts(client) == (1, 1, 1)


def test_the_list_reads_the_notes_of_all_its_merges_together(store, monkeypatch) -> None:
    for prefix in ("one", "two", "three"):
        _run(store, _merge, prefix)
    _run(store, _propose, "other")
    batches: list[int] = []
    read = KnowledgeReviewWorkflow.get_review_entries

    async def counted(self: Any, entry_ids: Any) -> Any:
        batches.append(len(entry_ids))
        return await read(self, entry_ids)

    monkeypatch.setattr(KnowledgeReviewWorkflow, "get_review_entries", counted)
    with _client(store) as client:
        assert len(_items(client)) == 4
        assert [size for size in batches if size] == [6]


def test_one_rejected_before_can_be_dropped_again_by_its_id(store) -> None:
    merge = _run(store, _merge)
    _run(store, _reject_as_before, merge)
    with _client(store) as client:

        def drop(key: str) -> Any:
            headers = {**_as("operator-a"), "Idempotency-Key": key}
            return client.post(f"/api/knowledge/{merge.replacement.id}/reject", headers=headers)

        first, again = drop("once"), drop("once")
        assert first.status_code == 200, first.text
        assert (again.status_code, again.json()) == (200, first.json())
        assert drop("twice").status_code == 409
