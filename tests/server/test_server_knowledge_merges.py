"""Merges in the inbox and the knowledge routes: listed with what a decision does, settled by
their maintenance decision, and hidden from whoever may not see one of their notes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi import Request  # noqa: TC002 - FastAPI reads the annotation
from fastapi.testclient import TestClient
from tests.core.test_knowledge_maintenance_persistence import (
    _PRIVILEGED,
    _decision,
    rejections_leave_the_replacement_pending,
)
from tests.core.test_knowledge_merge_review import _change, _erase, _merge, _now, _recreate
from tests.server.test_inbox_notices import _authenticate as _authenticate_person
from tests.server.test_server_inbox import _as

from cayu import CayuApp
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus, KnowledgeVisibility
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.server import AuthContext, ControlPlaneRoles, ServerConfig, create_server
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.vaults.redaction import SecretRedactor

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


def _authenticate(request: Request) -> AuthContext:
    """``operator-a`` has full access; ``operator-b`` may only read and decide."""

    person = _authenticate_person(request)
    role = "admin" if person.subject == "operator-a" else "member"
    return AuthContext(subject=person.subject, claims={"role": role})


_authenticate.control_plane_roles = ControlPlaneRoles()  # type: ignore[attr-defined]


@contextmanager
def _client(
    store: Any,
    inbox_access: Any = None,
    scope: Any = _PRIVILEGED,
    redact: str | None = None,
    opened: Any = None,
) -> Iterator[TestClient]:
    served = opened
    opened = _postgres(store) if isinstance(store, str) else store
    if served is not None:
        served.append(opened)
    app = CayuApp(
        knowledge_store=opened,
        knowledge_access_scope=scope,
        enable_logging=False,
        secret_redactor=None if redact is None else SecretRedactor(redact),
    )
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
        shown = [
            {
                "entry_id": ref.entry_id,
                "revision": 1,
                "kept": "archives",
                "changed": False,
                "withheld": False,
                "current_revision": 1,
                "status": "active",
                "kind": "fact",
                "title": None,
                "text": f"Exact reviewed source content for {ref.entry_id}.",
            }
            for ref in merge.proposal.sources
        ]
        # Every note whole, by these fields alone; a list leaves them out.
        assert item["knowledge"]["merges"] == shown
        assert listed["knowledge"]["merges"] is None
        assert merge.proposal.fingerprint not in str(item)
        detail = _get(client, f"/api/knowledge/pending/{merge.replacement.id}")
        assert detail["merges"] == shown


def test_the_notes_are_shown_whole_and_redacted(store) -> None:
    merge = _run(store, _merge)
    ref = merge.proposal.sources[0]
    long = "It says more now. " * 200 + "The key is made-up-key-value."
    _run(store, _edit, ref.entry_id, long)
    with _client(store, redact="made-up-key-value") as client:
        [listed] = _items(client)
        [changed, same] = _get(client, f"/api/inbox/{listed['id']}")["item"]["knowledge"]["merges"]
        assert len(changed["text"]) > 3000 and "made-up-key-value" not in changed["text"]
        assert changed["changed"] and not same["changed"]
        assert (changed["revision"], changed["current_revision"]) == (1, 2)


async def _edit(store: Any, entry_id: str, text: str) -> None:
    current = await store.get_entry(entry_id, access_scope=_PRIVILEGED)
    await store.append_entry_revision(
        current.model_copy(update={"revision": 2, "text": text, "metadata": {"private": "no"}}),
        expected_revision=1,
        access_scope=_PRIVILEGED,
    )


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
        assert "Something else entirely." not in str(shown)
        [gone, same] = shown["knowledge"]["merges"]
        assert (gone["changed"], gone["current_revision"], gone["text"]) == (True, None, None)
        assert same["changed"] is False and gone["withheld"] is False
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
        assert [note["changed"] for note in shown["knowledge"]["merges"]] == [True, False]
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


def _paths(client: TestClient, merge: Any) -> tuple[str, str]:
    """The two routes that show the notes."""

    [item] = _items(client)
    return f"/api/inbox/{item['id']}", f"/api/knowledge/pending/{merge.replacement.id}"


def _notes(answer: dict[str, Any]) -> list[dict[str, Any]]:
    return (answer["item"]["knowledge"] if "item" in answer else answer)["merges"]


#: Whether a member reads a merged note that has this status by now.
_MEMBER_READS = {
    KnowledgeStatus.ACTIVE: True,
    KnowledgeStatus.PENDING: True,
    KnowledgeStatus.ARCHIVED: False,
    KnowledgeStatus.DELETED: False,
}


async def _become(store: Any, merge: Any, status: KnowledgeStatus) -> None:
    """The first note, no longer the one that was merged, with ``status``."""

    ref = merge.proposal.sources[0]
    if status is KnowledgeStatus.ACTIVE:
        await _change(store, merge)
        return
    await store.transition_entry_status(
        ref.entry_id,
        expected_revision=ref.revision,
        access_scope=_PRIVILEGED,
        from_status=KnowledgeStatus.ACTIVE,
        to_status=status,
    )


@pytest.mark.parametrize("status", list(KnowledgeStatus))
def test_who_reads_a_merged_note_of_each_status(store, status) -> None:
    # A new status needs a line of its own here.
    member = _MEMBER_READS[status]
    merge = _run(store, _merge)
    with _client(store) as client:
        paths = _paths(client, merge)
        _run(store, _become, merge, status)
        for path in paths:
            for person, reads in (("operator-a", True), ("operator-b", member)):
                [note, _] = _notes(_get(client, path, person))
                assert note["changed"] and note["withheld"] is not reads
                assert note["status"] == (status.value if reads else None)
                assert (note["text"] is not None) is reads


async def _delete_archived(store: Any, merge: Any) -> None:
    entry_id = merge.proposal.sources[0].entry_id
    await store.delete_entry(entry_id, expected_revision=2, access_scope=_PRIVILEGED)


@pytest.mark.parametrize("status", ["archived", "deleted", "archived, then deleted"])
@pytest.mark.parametrize("dropped_before", [False, True])
def test_a_note_archived_or_deleted_since_is_withheld_without_full_access(
    store, monkeypatch, dropped_before, status
) -> None:
    merge = _run(store, _merge)
    ref = merge.proposal.sources[0]
    if dropped_before:
        _show_an_earlier_drop(monkeypatch)
    with _client(store) as client:
        paths = _paths(client, merge)
        _run(store, _change, merge, status.partition(",")[0])
        if "then" in status:
            _run(store, _delete_archived, merge)
        for path in paths:
            [withheld, same] = _notes(_get(client, path, "operator-b"))
            assert withheld == {
                "entry_id": ref.entry_id,
                "revision": 1,
                "kept": "archives",
                "changed": True,
                "withheld": True,
                **dict.fromkeys(("current_revision", "status", "kind", "title", "text")),
            }
            assert same["withheld"] is False and same["text"]
            [read, _] = _notes(_get(client, path, "operator-a"))
            assert (read["status"], read["withheld"]) == (status.split()[-1], False)
            assert read["text"]
        shown = _get(client, paths[0], "operator-b")["item"]
        assert shown["decisions"] == ["drop"] and "drop it." in shown["detail"]
        assert (shown["knowledge"]["dropped_before"] is not None) is dropped_before
        dropped = _settle(client, shown["id"], "operator-b", decision="drop")
        assert dropped.status_code == 200, dropped.text


def _show_an_earlier_drop(monkeypatch) -> None:
    async def earlier(*_: Any) -> dict[str, Any]:
        return {
            "revision": 1,
            "decided_by": None,
            "decided_at": "2026-01-01T00:00:00Z",
            "reason": "Not yet.",
        }

    monkeypatch.setattr("cayu.server._inbox_routes.earlier_drop", earlier)
    monkeypatch.setattr("cayu.server._kept_knowledge.earlier_drop", earlier)


@pytest.mark.parametrize("dropped_before", [False, True])
@pytest.mark.parametrize("route", [0, 1])
def test_only_a_note_that_was_checked_is_shown(store, monkeypatch, route, dropped_before) -> None:
    """A note is written again right after the rule was asked about it. The answer has the
    revision that the rule allowed, and the next one is refused."""

    merge = _run(store, _merge)
    first = merge.proposal.sources[0].entry_id
    asked: list[int] = []
    writing = False

    async def rule(person, scope) -> bool:
        note = scope.knowledge
        if person.subject != "operator-b" or note is None or note.entry_id != first:
            return True
        if writing and not asked:
            asked.append(note.revision)
            current = await opened[0].get_entry(first, access_scope=_PRIVILEGED)
            await opened[0].append_entry_revision(
                current.model_copy(update={"revision": 2, "text": "Not for operator-b."}),
                expected_revision=1,
                access_scope=_PRIVILEGED,
            )
        return note.revision == 1

    opened: list[Any] = []
    if dropped_before:
        _show_an_earlier_drop(monkeypatch)
    with _client(store, rule, opened=opened) as client:
        path = _paths(client, merge)[route]
        writing = True
        answer = client.get(path, headers=_as("operator-b"))
        assert asked == [1]
        assert answer.status_code == 200, answer.text
        assert "Not for operator-b." not in answer.text
        [note, _] = _notes(answer.json())
        assert (note["current_revision"], note["changed"]) == (1, False)
        refused = client.get(path, headers=_as("operator-b"))
        assert refused.status_code == 404, refused.text
        assert "Not for operator-b." in client.get(path, headers=_as("operator-a")).text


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
