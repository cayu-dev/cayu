"""A knowledge entry's evidence through its detail routes, for each kind of caller."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cryptography")

from fastapi.testclient import TestClient
from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token

from cayu.applications import CayuApp
from cayu.knowledge.records import KnowledgeEntry, KnowledgeEvidence, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.storage.memory import InMemoryKnowledgeStore

SCOPE = KnowledgeAccessScope.privileged()


def _entry(entry_id: str, **fields) -> KnowledgeEntry:
    return KnowledgeEntry(id=entry_id, text=f"What {entry_id} says.", **fields)


def _against(entry_id: str, evidence_id: str, source_type: str, source_id: str):
    return KnowledgeEvidence(
        id=evidence_id,
        entry_id=entry_id,
        role="contradicting",
        source_type=source_type,
        source_id=source_id,
        source_revision="1",
        metadata={"quote": "private words"},
    )


@pytest.fixture
def store() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore()

    async def seed() -> None:
        for entry_id in ("visible", "hidden", "retired"):
            await store.create_entry(_entry(entry_id), access_scope=SCOPE)
        await store.transition_entry_status(
            "retired",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=SCOPE,
        )
        for entry_id, status in (
            ("kept", KnowledgeStatus.ACTIVE),
            ("pending", KnowledgeStatus.PENDING),
        ):
            await store.create_entry(
                _entry(entry_id, status=status),
                evidence=[
                    _against(entry_id, f"{entry_id}-{named}", "knowledge_revision", named)
                    for named in ("visible", "hidden", "retired", "gone")
                ]
                + [_against(entry_id, f"{entry_id}-z", "tool", "session-private")],
                access_scope=SCOPE,
            )

    asyncio.run(seed())
    return store


def _app(store) -> CayuApp:
    return CayuApp(knowledge_store=store, knowledge_access_scope=SCOPE, enable_logging=False)


def _named(response) -> list[str | None]:
    assert response.status_code == 200, response.text
    assert "session-private" not in response.text and "private words" not in response.text
    assert "gone" not in response.text
    evidence = response.json()["evidence"]
    assert {item["role"] for item in evidence} == {"contradicting"}
    return sorted(item["source_id"] or "a session" for item in evidence)


def test_a_member_sees_no_archived_entry_and_an_operator_does(store) -> None:
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    with TestClient(
        create_server(_app(store), config=ServerConfig.protected(_auth(FakeJwks(key))))
    ) as client:
        for path in ("kept/kept", "pending/pending"):
            operator = client.get(f"/api/knowledge/{path}", headers=_as(_token(key)))
            assert _named(operator) == ["a session", "hidden", "retired", "visible"]
        member = client.get("/api/knowledge/kept/kept", headers=_as(_token(key, role="member")))
        assert _named(member) == ["a session", "hidden", "visible"]
        assert "retired" not in member.text
        assert client.get("/api/knowledge/kept/kept").status_code == 401


def test_evidence_naming_an_entry_the_inbox_rule_hides_is_left_out(store) -> None:
    async def access(_person, item):
        return item.knowledge.entry_id != "hidden"

    with TestClient(
        create_server(
            _app(store),
            config=ServerConfig.protected(lambda _request: AuthContext(subject="reader")),
            inbox_access=access,
        )
    ) as client:
        response = client.get("/api/knowledge/kept/kept")
        assert "visible" in _named(response)
        assert "hidden" not in response.text


def test_no_evidence_is_told_from_a_store_that_cannot_say(store, monkeypatch) -> None:
    with TestClient(create_server(_app(store), config=ServerConfig.local_development())) as client:
        assert client.get("/api/knowledge/kept/visible").json()["evidence"] == []
        assert client.get("/api/knowledge/archived/retired").json()["evidence"] == []

        async def unsupported(*_args, **_kwargs):
            raise NotImplementedError

        monkeypatch.setattr(store, "read_evidence", unsupported)
        assert client.get("/api/knowledge/kept/visible").json()["evidence"] is None
