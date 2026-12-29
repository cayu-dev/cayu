"""Erasing a knowledge entry over HTTP: what is shown, who may, and what is refused."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient
from tests.core.test_knowledge_maintenance_persistence import _accepted, _publisher
from tests.core.test_recall_delivery_erasure import _stage

from cayu import CayuApp
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.storage.memory import InMemoryKnowledgeStore
from cayu.work_context import InMemoryAgentWorkContextStore

_ALL = KnowledgeAccessScope.privileged()
_GONE = {"expected_revision": 1, "expected_sha256": "gone-1"}


def _client(
    store: Any,
    *,
    notices: Any = None,
    config: Any = None,
    inbox_access: Any = None,
    **app_options: Any,
):
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_ALL,
        notice_store=notices or InMemoryNoticeStore(),
        enable_logging=False,
        **app_options,
    )
    client = TestClient(
        create_server(
            app, config=config or ServerConfig.local_development(), inbox_access=inbox_access
        )
    )
    return client


def test_an_approved_entry_is_shown_and_erased_with_its_flags_and_recall() -> None:
    store = InMemoryKnowledgeStore(
        [KnowledgeEntry(id="note", text="A secret.", status=KnowledgeStatus.PENDING)],
        access_scope=_ALL,
    )
    notices = InMemoryNoticeStore()
    recall = InMemoryAgentWorkContextStore()
    for name, entry_ids in (("both", ("note", "other")), ("one", ("note",)), ("not", ("other",))):
        asyncio.run(_stage(recall, name, *entry_ids))
    with _client(store, notices=notices, work_context_store=recall) as client:
        assert (
            client.post(
                "/api/knowledge/note/approve", headers={"Idempotency-Key": "keep"}
            ).status_code
            == 200
        )
        asyncio.run(
            raise_knowledge_flag(
                notices,
                KnowledgeRevisionRef(entry_id="note", revision=2),
                "old",
                "Look",
            )
        )
        shown = client.get("/api/knowledge/erasure", params={"entry_id": "note"}).json()
        assert (shown["revision"], shown["erased"]) == (2, False)
        assert (shown["removes"]["revisions"], shown["removes"]["flags"]) == (2, 1)
        assert shown["removes"]["recall_deliveries"] == {
            "acknowledged": 0,
            "waiting": 2,
            "waiting_with_other_entries": 1,
        }
        assert "secret" not in str(shown)

        digest = {"entry_id": "note", "expected_sha256": shown["sha256"]}
        old = client.post(
            "/api/knowledge/erase", json={"entry_id": "note", "expected_revision": 1, **digest}
        )
        assert old.status_code == 409 and "nothing was erased" in old.json()["detail"]
        assert client.post("/api/knowledge/erase", json={"entry_id": "note"}).status_code == 422
        # Without the digest it could be another entry under the same id.
        assert (
            client.post(
                "/api/knowledge/erase", json={"entry_id": "note", "expected_revision": 2}
            ).status_code
            == 422
        )
        other = {"entry_id": "note", "expected_revision": 2, "expected_sha256": "0" * 64}
        assert client.post("/api/knowledge/erase", json=other).status_code == 409
        body = {"expected_revision": 2, "reason": "They asked", **digest}
        erased = client.post("/api/knowledge/erase", json=body).json()
        assert erased == {
            "entry_id": "note",
            "entry_erased": True,
            "flags_erased": 1,
            "deliveries_erased": 2,
            "proposals": [],
            "old_copies_may_remain": False,
        }
        again = client.post("/api/knowledge/erase", json=body)
        assert again.status_code == 200 and again.json()["entry_erased"] is False
        after = client.get("/api/knowledge/erasure", params={"entry_id": "note"}).json()
        assert after["erased"] and after["entry"] is None
        assert after["removals"][-1]["reason"] == "They asked"
        assert after["removals"][-1]["erased_by"] == "cayu:trusted-local-development"


@pytest.mark.parametrize("entry_id", ["team/fees", "kept", "a/../b", "50% off? #1"])
def test_every_id_can_be_erased(entry_id: str) -> None:
    store = InMemoryKnowledgeStore([KnowledgeEntry(id=entry_id, text="A fact.")], access_scope=_ALL)
    with _client(store) as client:
        shown = client.get("/api/knowledge/erasure", params={"entry_id": entry_id}).json()
        assert shown["entry_id"] == entry_id
        body = {"entry_id": entry_id, "expected_revision": 1, "expected_sha256": shown["sha256"]}
        assert client.post("/api/knowledge/erase", json=body).json()["entry_erased"] is True
    assert asyncio.run(store.get_entry(entry_id)) is None


def test_an_entry_outside_what_is_reviewed_reads_like_one_that_is_not_there() -> None:
    def note(entry_id: str, namespace: str, team: str) -> KnowledgeEntry:
        return KnowledgeEntry(
            id=entry_id, text="A fact.", namespace=namespace, labels={"team": team}
        )

    store = InMemoryKnowledgeStore(
        [
            note("theirs", "theirs", "ours"),
            note("gone", "theirs", "ours"),
            note("other-team", "ours", "theirs"),
            note("other-team-gone", "ours", "theirs"),
            note("mine", "ours", "ours"),
        ],
        access_scope=_ALL,
    )
    for entry_id in ("gone", "other-team-gone"):
        asyncio.run(store.delete_entry(entry_id, expected_revision=1, hard=True))
    with _client(
        store, knowledge_review_namespace="ours", knowledge_review_labels={"team": "ours"}
    ) as client:
        answers = [
            (response.status_code, response.json())
            for entry_id in ("theirs", "gone", "other-team", "other-team-gone", "missing")
            for response in (
                client.get("/api/knowledge/erasure", params={"entry_id": entry_id}),
                client.post("/api/knowledge/erase", json={"entry_id": entry_id, **_GONE}),
            )
        ]
        assert answers == [(404, {"detail": "Knowledge entry not found."})] * 10
        for _ in range(2):
            shown = client.get("/api/knowledge/erasure", params={"entry_id": "mine"}).json()
            body = {"entry_id": "mine", "expected_revision": 1, "expected_sha256": shown["sha256"]}
            mine = client.post("/api/knowledge/erase", json=body)
            assert mine.status_code == 200
    assert asyncio.run(store.get_entry("theirs")) is not None


def test_the_deletion_itself_is_held_to_what_is_reviewed(monkeypatch) -> None:
    """Another entry can take the id after the route looked."""

    from cayu.knowledge.records import knowledge_revision_sha256

    theirs = KnowledgeEntry(id="note", text="A fact.", namespace="theirs")
    store = InMemoryKnowledgeStore([theirs], access_scope=_ALL)

    async def looked(*_args, **_kwargs) -> dict[str, object]:
        return {}

    monkeypatch.setattr("cayu.server._knowledge_erasure.knowledge_erasure_view", looked)
    body = {
        "entry_id": "note",
        "expected_revision": 1,
        "expected_sha256": knowledge_revision_sha256(theirs),
    }
    for limit in ({"knowledge_review_namespace": "ours"}, {"knowledge_review_labels": {"a": "b"}}):
        with _client(store, **limit) as client:
            assert client.post("/api/knowledge/erase", json=body).status_code == 404
    assert asyncio.run(store.get_entry("note")) is not None


def test_a_proposal_goes_with_its_replacement() -> None:
    store = InMemoryKnowledgeStore()

    async def publish() -> Any:
        request, routing, planning = await _accepted(store, "http")
        return (await _publisher(store).publish(request, routing, planning)).proposal

    proposal = asyncio.run(publish())
    entry_id = proposal.replacement.entry_id
    with _client(store) as client:
        shown = client.get("/api/knowledge/erasure", params={"entry_id": entry_id}).json()
        body = {"entry_id": entry_id, "expected_revision": 1, "expected_sha256": shown["sha256"]}
        erased = client.post("/api/knowledge/erase", json=body)
        again = client.get("/api/knowledge/erasure", params={"entry_id": entry_id}).json()
    sources = sorted(source.entry_id for source in proposal.sources)
    assert shown["removes"]["maintenance_proposals"] == [proposal.id]
    assert (shown["leaves"]["replaced_entries"], shown["erased_proposals"]) == (sources, [])
    assert erased.status_code == 200
    assert erased.json()["proposals"] == again["erased_proposals"]
    assert [one["proposal_id"] for one in again["erased_proposals"]] == [proposal.id]
    assert again["removes"]["maintenance_proposals"] == []
    assert again["leaves"]["replaced_entries"] == sources


def test_a_caller_whose_view_is_limited_is_refused() -> None:
    store = InMemoryKnowledgeStore([KnowledgeEntry(id="note", text="A fact.")], access_scope=_ALL)

    async def person(_request: Any) -> AuthContext:
        return AuthContext(subject="ana")

    async def everything(_person: Any, _item: Any) -> bool:
        return True

    config = ServerConfig.protected(person)
    with _client(store, config=config, inbox_access=everything) as client:
        for response in (
            client.get("/api/knowledge/erasure", params={"entry_id": "note"}),
            client.post("/api/knowledge/erase", json={"entry_id": "note", **_GONE}),
        ):
            assert response.status_code == 403
    assert asyncio.run(store.get_entry("note", access_scope=_ALL)) is not None
