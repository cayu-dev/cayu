"""A knowledge entry's evidence through its detail routes, for each kind of caller."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cryptography")

from fastapi.testclient import TestClient
from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token

from cayu.applications import CayuApp
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_METADATA_KEY,
    knowledge_correction_id,
)
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    knowledge_revision_sha256,
)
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


LOWERED = {"requested": 0.9, "highest": 0.3, "supporting": 1, "contradicting": 1}


@pytest.mark.parametrize(
    ("confidence", "recorded", "asked"),
    [
        (0.3, LOWERED, 0.9),
        # Nothing lowered these.
        (0.9, LOWERED, None),
        (0.3, None, None),
        (None, LOWERED, None),
        # A record that isn't Cayu's own says nothing.
        (0.3, "high", None),
        (0.3, {"requested": 90}, None),
        (0.3, {"requested": "0.9"}, None),
    ],
)
def test_the_routes_say_which_confidence_the_evidence_lowered(confidence, recorded, asked) -> None:
    metadata = {} if recorded is None else {"cayu:confidence": recorded}
    store = InMemoryKnowledgeStore(
        [
            _entry(f"entry-{status.value}", status=status, confidence=confidence, metadata=metadata)
            for status in (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING)
        ]
    )
    with TestClient(create_server(_app(store), config=ServerConfig.local_development())) as client:
        read = [
            client.get("/api/knowledge/kept/entry-active").json(),
            client.get("/api/knowledge/pending/entry-pending").json(),
            client.get("/api/knowledge").json()["entries"][0],
            client.get("/api/knowledge/pending").json()["entries"][0],
            client.get("/api/knowledge/pending/clusters").json()["clusters"][0]["members"][0],
        ]
    for entry in read:
        shown = [entry["confidence"], entry["confidence_asked_for"]]
        assert [None if one is None else float(one) for one in shown] == [confidence, asked]


def _change_of(entry_id: str, sha256: str | None = None) -> KnowledgeEntry:
    ref = KnowledgeRevisionRef(entry_id=entry_id, revision=1)
    recorded = {"entry_id": entry_id, "revision": 1, "reason": "It moved."}
    if sha256 is not None:
        recorded["revision_sha256"] = sha256
    return KnowledgeEntry(
        id=knowledge_correction_id(ref, "It moved."),
        text="What it says now.",
        status=KnowledgeStatus.PENDING,
        metadata={KNOWLEDGE_CORRECTION_METADATA_KEY: recorded},
    )


def test_a_proposed_change_shows_what_the_entry_it_changes_rests_on(store) -> None:
    from cryptography.hazmat.primitives.asymmetric import ec

    async def propose() -> dict[str, str]:
        await store.create_entry(
            _entry("rated", confidence=0.3, metadata={"cayu:confidence": LOWERED}),
            evidence=[
                _against("rated", "rated-page", "web", "page").model_copy(
                    update={"role": "supporting"}
                ),
                _against("rated", "rated-visible", "knowledge_revision", "visible"),
                _against("rated", "rated-gone", "knowledge_revision", "gone"),
            ],
            access_scope=SCOPE,
        )
        changes = {named: _change_of(named) for named in ("rated", "retired", "gone")}
        for change in changes.values():
            await store.create_entry(change, access_scope=SCOPE)
        return {named: change.id for named, change in changes.items()}

    proposals = asyncio.run(propose())
    key = ec.generate_private_key(ec.SECP256R1())
    with TestClient(
        create_server(_app(store), config=ServerConfig.protected(_auth(FakeJwks(key))))
    ) as client:

        def changes(entry_id: str, **who) -> dict | None:
            read = client.get(f"/api/knowledge/pending/{entry_id}", headers=_as(_token(key, **who)))
            assert read.status_code == 200, read.text
            return read.json()["changes"]

        rated = changes(proposals["rated"], role="member")
        assert rated is not None
        assert (rated["entry_id"], rated["revision"]) == ("rated", 1)
        assert [float(rated[name]) for name in ("confidence", "confidence_asked_for")] == [0.3, 0.9]
        assert [(item["role"], item["source_id"]) for item in rated["evidence"]] == [
            ("contradicting", "visible"),
            ("supporting", "page"),
        ]
        # An entry that is gone, or that the caller may not read, is left out.
        assert changes(proposals["gone"]) is None
        assert changes(proposals["retired"], role="member") is None
        retired = changes(proposals["retired"])
        assert retired is not None and (retired["confidence"], retired["evidence"]) == (None, [])
        # Any other proposal changes nothing.
        assert changes("pending") is None


def test_a_kept_entry_whose_id_has_a_slash_is_read_by_its_id(store) -> None:
    from cryptography.hazmat.primitives.asymmetric import ec

    asyncio.run(store.create_entry(_entry("team/fees"), access_scope=SCOPE))
    key = ec.generate_private_key(ec.SECP256R1())
    with TestClient(
        create_server(_app(store), config=ServerConfig.protected(_auth(FakeJwks(key))))
    ) as client:
        for role in ("admin", "member"):
            read = client.get(
                "/api/knowledge/kept/team%2Ffees", headers=_as(_token(key, role=role))
            )
            assert (read.status_code, read.json().get("entry_id")) == (200, "team/fees")


ACTIVE, ARCHIVED = KnowledgeStatus.ACTIVE, KnowledgeStatus.ARCHIVED

#: What became of an entry, and what is shown where another one names it: to an operator and
#: to a member, whether it is called kept, or None where nothing says that it exists.
STATES = {
    "active": (True, True),
    "edited": (True, True),
    "archived": (False, None),
    "deleted": (False, None),
    "waiting": (False, False),
    "erased": (None, None),
    "created again": (False, False),
    "hidden": (None, None),
}


async def _become(store: InMemoryKnowledgeStore, entry: KnowledgeEntry, state: str) -> None:
    if state == "edited":
        edited = entry.model_copy(update={"revision": 2, "text": "Another text."})
        chunk = KnowledgeChunk(
            id="named-2", entry_id=entry.id, entry_revision=2, text=edited.text, chunk_index=0
        )
        await store.publish_entry_revision(
            edited, [chunk], access_scope=SCOPE, operation_id="edit", expected_revision=1
        )
    elif state == "archived":
        await store.transition_entry_status(
            entry.id,
            expected_revision=1,
            from_status=ACTIVE,
            to_status=ARCHIVED,
            access_scope=SCOPE,
        )
    elif state in ("deleted", "erased", "created again"):
        await store.delete_entry(
            entry.id, expected_revision=1, hard=state != "deleted", access_scope=SCOPE
        )
    if state == "created again":
        await store.create_entry(
            _entry(entry.id, title="Another entry", confidence=0.7),
            evidence=[_against(entry.id, "other-evidence", "web", "other-page")],
            access_scope=SCOPE,
        )


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("narrow", [False, True], ids=["privileged", "no archived in scope"])
def test_what_is_shown_of_an_entry_by_what_became_of_it(state, narrow) -> None:
    from cryptography.hazmat.primitives.asymmetric import ec

    store = InMemoryKnowledgeStore()
    named = _entry(
        "named",
        title="Its title",
        confidence=0.4,
        status=KnowledgeStatus.PENDING if state == "waiting" else ACTIVE,
    )
    change = _change_of("named", knowledge_revision_sha256(named))

    async def seed() -> None:
        await store.create_entry(
            named, evidence=[_against("named", "own", "web", "own-page")], access_scope=SCOPE
        )
        for entry in (_entry("kept"), change):
            await store.create_entry(
                entry,
                evidence=[_against(entry.id, f"by-{entry.id}", "knowledge_revision", "named")],
                access_scope=SCOPE,
            )
        await _become(store, named, state)

    asyncio.run(seed())

    async def access(_person, item):
        return state != "hidden" or item.knowledge.entry_id != "named"

    scope = SCOPE
    if narrow:
        scope = KnowledgeAccessScope(
            allowed_namespaces=[named.namespace],
            allowed_statuses=[ACTIVE, KnowledgeStatus.PENDING],
        )
    app = CayuApp(knowledge_store=store, knowledge_access_scope=scope, enable_logging=False)
    key = ec.generate_private_key(ec.SECP256R1())
    with TestClient(
        create_server(app, config=ServerConfig.protected(_auth(FakeJwks(key))), inbox_access=access)
    ) as client:
        for role, kept in zip(("admin", "member"), STATES[state], strict=True):
            if state == "deleted" and narrow:
                kept = None  # A reviewer's scope adds archived entries only.
            who = _as(_token(key, role=role))
            page = client.get("/api/knowledge/kept/kept", headers=who)
            card = client.get(f"/api/knowledge/pending/{change.id}", headers=who)
            for read in (page, card):
                assert read.status_code == 200, read.text
                cited = [
                    (item["source_id"], item["source_kept"]) for item in read.json()["evidence"]
                ]
                assert cited == ([] if kept is None else [("named", kept)])
            # What is linked has a page, and nothing else is linked.
            link = client.get("/api/knowledge/kept/named", headers=who).status_code
            assert link == 200 if kept else link == 404 or state == "created again"
            changes = card.json()["changes"]
            if kept is None or state in ("created again", "waiting"):
                assert changes is None
                assert "other-page" not in card.text and "own-page" not in card.text
            else:
                assert (changes["entry_id"], changes["revision"]) == ("named", 1)
                assert (changes["kept"], float(changes["confidence"])) == (kept, 0.4)
                assert [item["source_id"] for item in changes["evidence"]] == ["own-page"]
            for read in (page, card):
                assert "Its title" not in read.text and "Another entry" not in read.text
            if kept is None:
                assert "named" not in page.text


def test_a_kept_entry_whose_id_has_a_dot_opens_on_its_own_page(tmp_path) -> None:
    from starlette.applications import Starlette

    from cayu.server.static import DashboardStaticFiles

    (tmp_path / "index.html").write_text("<html><head></head><body>dashboard</body></html>")
    app = Starlette()
    app.mount("/cayu", DashboardStaticFiles(directory=str(tmp_path), base_path="/cayu"))
    with TestClient(app) as client:
        for path in ("knowledge/fees.v2", "knowledge/team%2Ffees.v2"):
            assert "dashboard" in client.get(f"/cayu/{path}").text
        for path in ("assets/fees.js", "fees.v2"):
            assert client.get(f"/cayu/{path}").status_code == 404
