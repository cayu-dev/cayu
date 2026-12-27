"""Knowledge flags over HTTP: list, count, show, confirm, and settle by editing or archiving."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.knowledge.flags import raise_knowledge_flag, resolve_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import InMemoryNoticeStore
from cayu.server import ServerConfig, create_server
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope

_SCOPE = KnowledgeAccessScope.privileged()


def _client(notices: InMemoryNoticeStore | None) -> TestClient:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    return TestClient(create_server(app, config=ServerConfig.local_development()))


def _flag(notices, entry_id: str, revision: int, reason: str, title: str) -> None:
    asyncio.run(
        raise_knowledge_flag(
            notices,
            KnowledgeRevisionRef(entry_id=entry_id, revision=revision),
            reason,
            title,
            text=f"{entry_id} may be out of date.",
        )
    )


def _add(client: TestClient, text: str, title: str) -> str:
    added = client.post("/api/knowledge", json={"text": text, "title": title})
    assert added.status_code == 200, added.text
    return added.json()["entry_id"]


def _states(client: TestClient, **params) -> list[tuple[str, int, str, str]]:
    listed = client.get("/api/knowledge/flags", params=params)
    assert listed.status_code == 200, listed.text
    return [
        (row["entry_id"], row["revision"], row["reason"], row["state"])
        for row in listed.json()["flags"]
    ]


def test_confirming_a_flag_records_who_and_keeps_it_out_of_the_open_list():
    notices = InMemoryNoticeStore()
    with _client(notices) as client:
        entry = _add(client, "Returns are accepted within 30 days.", "Returns policy")
        _flag(notices, entry, 1, "sku_discontinued", "Returns policy names a retired product")

        listed = client.get("/api/knowledge/flags").json()
        (row,) = listed["flags"]
        assert row["state"] == "open"
        assert row["title"] == "Returns policy names a retired product"
        assert row["entry_title"] == "Returns policy"
        assert row["current_revision"] == 1
        summary = client.get("/api/knowledge/flags/summary").json()
        assert summary["open"] == 1
        assert summary["oldest_open_raised_at"] == row["raised_at"]
        assert summary["oldest_open_age_seconds"] >= 0

        missing = client.post(f"/api/knowledge/{entry}/confirm", json={"reasons": ["unused"]})
        assert missing.status_code == 404
        assert "unused" in missing.json()["detail"]
        stale = client.post(f"/api/knowledge/{entry}/confirm", json={"expected_revision": 2})
        assert stale.status_code == 409

        confirmed = client.post(
            f"/api/knowledge/{entry}/confirm", json={"reason": "Checked with the catalog team."}
        )
        assert confirmed.status_code == 200, confirmed.text
        body = confirmed.json()
        assert body["replayed"] is False
        (flag,) = body["flags"]
        assert flag["state"] == "confirmed"
        assert flag["confirmed_by"] == "cayu:trusted-local-development"
        assert flag["confirmed_reason"] == "Checked with the catalog team."

        assert _states(client) == []
        assert _states(client, include_confirmed="true") == [
            (entry, 1, "sku_discontinued", "confirmed")
        ]
        assert client.get("/api/knowledge/flags/summary").json()["confirmed"] == 1
        again = client.post(f"/api/knowledge/{entry}/confirm", json={})
        assert again.status_code == 200
        assert again.json()["replayed"] is True

        # Raising it again keeps the confirmation.
        _flag(notices, entry, 1, "sku_discontinued", "Returns policy names a retired product")
        assert _states(client) == []


def test_editing_settles_the_flags_on_the_old_revision_at_once():
    notices = InMemoryNoticeStore()
    with _client(notices) as client:
        entry = _add(client, "Returns are accepted within 30 days.", "Returns policy")
        _flag(notices, entry, 1, "sku_discontinued", "Names a retired product")
        _flag(notices, entry, 1, "unused", "Not used lately")

        edit = {"text": "Returns are accepted within 60 days.", "expected_revision": 1}
        revised = client.post(f"/api/knowledge/{entry}/revise", json=edit)
        assert revised.status_code == 200, revised.text
        assert revised.json()["revision"] == 2
        assert revised.json()["replayed"] is False
        assert revised.json()["changed"] is True
        assert revised.json()["title"] == "Returns policy"
        # The same edit again replays; another edit of revision 1 conflicts.
        replay = client.post(f"/api/knowledge/{entry}/revise", json=edit)
        assert replay.status_code == 200 and replay.json()["replayed"] is True
        assert replay.json()["changed"] is True
        # The same text on revision 2 is no edit: it answers unchanged and writes nothing.
        same = client.post(f"/api/knowledge/{entry}/revise", json={**edit, "expected_revision": 2})
        assert same.status_code == 200, same.text
        assert (same.json()["changed"], same.json()["revision"]) == (False, 2)
        conflict = client.post(
            f"/api/knowledge/{entry}/revise",
            json={"text": "Returns are never accepted.", "expected_revision": 1},
        )
        assert conflict.status_code == 409

        kept = client.get(f"/api/knowledge/kept/{entry}").json()
        assert kept["revision"] == 2
        assert kept["text"] == "Returns are accepted within 60 days."

        # The flags' notices are still open, but they are about revision 1.
        assert _states(client) == []
        assert sorted(_states(client, include_settled="true")) == [
            (entry, 1, "sku_discontinued", "edited"),
            (entry, 1, "unused", "edited"),
        ]
        summary = client.get("/api/knowledge/flags/summary").json()
        assert (summary["open"], summary["settled_unresolved"]) == (0, 2)
        assert summary["oldest_open_raised_at"] is None
        # Revision 2 has no flag; confirming it still records that it holds.
        unflagged = client.post(f"/api/knowledge/{entry}/confirm", json={"expected_revision": 2})
        assert unflagged.status_code == 200, unflagged.text
        assert (unflagged.json()["flags"], unflagged.json()["replayed"]) == ([], False)
        assert client.get(f"/api/knowledge/kept/{entry}").json()["last_confirmed_at"]

        detail = client.get(f"/api/knowledge/{entry}/flags").json()
        assert detail["current_revision"] == 2
        assert {row["state"] for row in detail["flags"]} == {"edited"}
        revisions = {view["revision"]: view for view in detail["revisions"]}
        assert revisions[1]["text"] == "Returns are accepted within 30 days."
        assert revisions[1]["current"] is False
        assert revisions[2]["text"] == "Returns are accepted within 60 days."
        assert revisions[2]["current"] is True

        # Whoever raised them resolves them later; they then read as resolved.
        asyncio.run(
            resolve_knowledge_flag(
                notices, KnowledgeRevisionRef(entry_id=entry, revision=1), "unused"
            )
        )
        assert ("unused", "resolved") in {
            (reason, state) for _, _, reason, state in _states(client, include_settled="true")
        }


def test_archiving_settles_a_flag_and_filters_narrow_the_list():
    notices = InMemoryNoticeStore()
    with _client(notices) as client:
        retired = _add(client, "Winter sale ends January 31.", "Winter sale")
        current = _add(client, "Shipping is free over 50.", "Shipping")
        _flag(notices, retired, 1, "expired", "Sale has ended")
        _flag(notices, current, 1, "unused", "Not used lately")

        assert {row[0] for row in _states(client)} == {retired, current}
        assert _states(client, reason="expired") == [(retired, 1, "expired", "open")]
        assert _states(client, entry_id=current) == [(current, 1, "unused", "open")]
        assert _states(client, namespace="default", limit=1)[0][3] == "open"

        archived = client.post(
            f"/api/knowledge/{retired}/retire", json={"reason": "The sale is over."}
        )
        assert archived.status_code == 200, archived.text
        assert _states(client) == [(current, 1, "unused", "open")]
        assert (retired, 1, "expired", "archived") in _states(client, include_settled="true")
        refused = client.post(f"/api/knowledge/{retired}/confirm", json={})
        assert refused.status_code == 409
        detail = client.get(f"/api/knowledge/{retired}/flags").json()
        assert detail["entry_status"] == "archived"
        archived_view = next(view for view in detail["revisions"] if view["current"])
        assert archived_view["status"] == "archived" and archived_view["text"] is None

        assert client.get("/api/knowledge/absent/flags").status_code == 404
        assert (
            client.get("/api/knowledge/flags", params={"reason": "Not A Code"}).status_code == 422
        )


def test_without_a_notice_store_the_routes_say_so():
    with _client(None) as client:
        response = client.get("/api/knowledge/flags/summary")
        assert response.status_code == 404
        assert "notice store" in response.json()["detail"]


@pytest.fixture
def people():
    """A server behind a sign-in proxy: headers for an admin and for a member."""

    from cryptography.hazmat.primitives.asymmetric import ec
    from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token

    key = ec.generate_private_key(ec.SECP256R1())
    return (
        _auth(FakeJwks(key)),
        _as(_token(key, sub="ada", role="admin")),
        _as(_token(key, sub="grace", role="member")),
    )


def test_members_read_no_replaced_or_retired_text(people):
    auth, admin, member = people
    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.protected(auth))) as client:

        def add(text: str, title: str) -> str:
            added = client.post(
                "/api/knowledge", headers=admin, json={"text": text, "title": title}
            )
            assert added.status_code == 200, added.text
            return added.json()["entry_id"]

        edited = add("Old returns window: 30 days.", "Returns")
        _flag(notices, edited, 1, "sku_discontinued", "Names a retired product")
        revised = client.post(
            f"/api/knowledge/{edited}/revise",
            headers=admin,
            json={"text": "Returns window: 60 days.", "expected_revision": 1},
        )
        assert revised.status_code == 200, revised.text
        assert (
            client.post(
                f"/api/knowledge/{edited}/revise",
                headers=member,
                json={"text": "Anything.", "expected_revision": 2},
            ).status_code
            == 403
        )

        retired = add("Secret retired text.", "Retired")
        _flag(notices, retired, 1, "expired", "Out of date")
        assert (
            client.post(
                f"/api/knowledge/{retired}/retire", headers=admin, json={"reason": "Gone."}
            ).status_code
            == 200
        )

        # A member reads the current text only: the replaced revision's text is withheld.
        shown = client.get(f"/api/knowledge/{edited}/flags", headers=member)
        assert shown.status_code == 200, shown.text
        views = {view["revision"]: view for view in shown.json()["revisions"]}
        assert views[1]["text"] is None and views[1]["text_withheld"] is True
        assert views[2]["text"] == "Returns window: 60 days."
        full = client.get(f"/api/knowledge/{edited}/flags", headers=admin).json()
        assert full["revisions"][0]["text"] == "Old returns window: 30 days."

        # A retired entry and its flags are hidden from a member, as archived entries are.
        assert client.get(f"/api/knowledge/{retired}/flags", headers=member).status_code == 404
        settled = client.get(
            "/api/knowledge/flags", headers=member, params={"include_settled": "true"}
        ).json()
        assert {row["entry_id"] for row in settled["flags"]} == {edited}
        summary = client.get("/api/knowledge/flags/summary", headers=member).json()
        assert summary["settled_unresolved"] == 1
        assert (
            client.get("/api/knowledge/flags/summary", headers=admin).json()["settled_unresolved"]
            == 2
        )
        admin_shown = client.get(f"/api/knowledge/{retired}/flags", headers=admin).json()
        assert admin_shown["revisions"][0]["text"] == "Secret retired text."


def test_flags_on_entries_outside_the_knowledge_scope_are_hidden():
    from cayu.knowledge.records import KnowledgeEntry

    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore()
    for entry_id, namespace in (("billing-terms", "billing"), ("returns", "support")):
        asyncio.run(
            store.create_entry(
                KnowledgeEntry(id=entry_id, namespace=namespace, text=f"{entry_id} text."),
                access_scope=_SCOPE,
            )
        )
        _flag(notices, entry_id, 1, "unused", f"{entry_id} flag")
    # And one on an entry no scope holds.
    _flag(notices, "never-written", 1, "unused", "No entry")
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=KnowledgeAccessScope.for_namespace("support"),
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        assert _states(client, include_settled="true") == [("returns", 1, "unused", "open")]
        summary = client.get("/api/knowledge/flags/summary").json()
        assert (summary["open"], summary["settled_unresolved"]) == (1, 0)
        assert client.get("/api/knowledge/billing-terms/flags").status_code == 404
        assert client.get("/api/knowledge/never-written/flags").status_code == 404


def test_an_edit_keeps_the_sources_but_not_the_fingerprints_or_confirmation():
    from cayu.knowledge.records import KnowledgeBasisItem

    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        added = client.post(
            "/api/knowledge",
            json={
                "text": "Orders over 500 ship free on the standard plan.",
                "basis": [
                    {
                        "kind": "reference_row",
                        "reference": "shipping_rates/free_threshold",
                        "fingerprint": "updated_at=2026-02-27T08:00:00Z",
                    }
                ],
                "valid_until": "2026-12-31T00:00:00Z",
            },
        )
        assert added.status_code == 200, added.text
        entry = added.json()["entry_id"]
        client.portal.call(
            lambda: store.confirm_entry(
                entry,
                expected_revision=1,
                basis=[
                    KnowledgeBasisItem(
                        kind="reference_row",
                        reference="shipping_rates/free_threshold",
                        fingerprint="updated_at=2026-03-02T08:00:00Z",
                        observed_at=datetime.now(UTC),
                    )
                ],
            )
        )
        _flag(notices, entry, 1, "rate_changed", "The free-shipping threshold changed")

        edit = {"text": "Orders over 750 ship free on the standard plan.", "expected_revision": 1}
        revised = client.post(f"/api/knowledge/{entry}/revise", json=edit)
        assert revised.status_code == 200, revised.text
        replay = client.post(f"/api/knowledge/{entry}/revise", json=edit)
        assert replay.status_code == 200 and replay.json()["replayed"] is True

        kept = client.get(f"/api/knowledge/kept/{entry}").json()
        assert kept["revision"] == 2
        # The same source until the same date; nobody has checked the new text against it.
        assert [(item["reference"], item["fingerprint"]) for item in kept["basis"]] == [
            ("shipping_rates/free_threshold", None)
        ]
        assert kept["valid_until"].startswith("2026-12-31T00:00:00")
        assert kept["last_confirmed_at"] is None
        assert client.portal.call(lambda: store.read_confirmation(entry)) is None
        # The old revision keeps its confirmation, and the flag views read both revisions.
        old = client.portal.call(lambda: store.read_confirmation(entry, revision=1))
        assert old is not None
        detail = client.get(f"/api/knowledge/{entry}/flags")
        assert detail.status_code == 200, detail.text
        assert {row["state"] for row in detail.json()["flags"]} == {"edited"}


def test_a_person_confirming_records_the_confirmation_without_refreshing_fingerprints():
    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        added = client.post(
            "/api/knowledge",
            json={
                "text": "Orders over 500 ship free.",
                "basis": [
                    {
                        "kind": "reference_row",
                        "reference": "shipping_rates/free_threshold",
                        "fingerprint": "updated_at=2026-02-27T08:00:00Z",
                    }
                ],
            },
        )
        assert added.status_code == 200, added.text
        entry = added.json()["entry_id"]
        _flag(notices, entry, 1, "rate_changed", "The free-shipping threshold changed")
        unconfirmed = client.get(f"/api/knowledge/kept/{entry}").json()
        assert unconfirmed["last_confirmed_at"] is None
        assert unconfirmed["last_confirmed_by"] is None

        before = datetime.now(UTC)
        confirmed = client.post(
            f"/api/knowledge/{entry}/confirm",
            json={"expected_revision": 1, "reason": "Checked the rate table."},
        )
        assert confirmed.status_code == 200, confirmed.text
        body = confirmed.json()
        assert body["confirmed_by"] == "cayu:trusted-local-development"
        assert datetime.fromisoformat(body["last_confirmed_at"]) >= before
        (flag,) = body["flags"]
        assert (flag["state"], flag["confirmed_by"]) == ("confirmed", body["confirmed_by"])

        kept = client.get(f"/api/knowledge/kept/{entry}").json()
        assert kept["last_confirmed_at"] == body["last_confirmed_at"]
        # The confirmation names the person, as their flag does.
        assert kept["last_confirmed_by"] == {
            "type": "user",
            "identity": body["confirmed_by"],
            "checks": [],
        }
        # A person hasn't re-read the source: the fingerprint is the one written.
        assert [item["fingerprint"] for item in kept["basis"]] == [
            "updated_at=2026-02-27T08:00:00Z"
        ]
        recorded = client.portal.call(lambda: store.read_confirmation(entry))
        assert (
            recorded is not None and recorded.confirmed_at.isoformat() == kept["last_confirmed_at"]
        )

        # A request naming a revision the entry has moved past changes nothing.
        stale = client.post(f"/api/knowledge/{entry}/confirm", json={"expected_revision": 2})
        assert stale.status_code == 409


def test_flags_name_the_registered_check_that_owns_their_reason():
    from cayu.knowledge.checks import (
        KnowledgeCheck,
        KnowledgeChecks,
        KnowledgeCheckVerdict,
    )
    from cayu.knowledge.flag_maintenance import KnowledgeFlagFinding
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

    async def still_listed(subject):
        return KnowledgeCheckVerdict.cannot_tell()

    check = KnowledgeCheck(
        id="catalog-rows",
        title="Catalog rows still listed",
        reasons=frozenset({"catalog_row_removed"}),
        run=still_listed,
    )
    notices = InMemoryNoticeStore()
    app = CayuApp(
        knowledge_store=InMemoryKnowledgeStore(access_scope=_SCOPE),
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        knowledge_checks=KnowledgeChecks([check]),
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        entry = _add(client, "Item 4411 ships in blue.", "Item 4411")
        ref = KnowledgeRevisionRef(entry_id=entry, revision=1)
        finding = KnowledgeFlagFinding(
            ref=ref,
            reason="catalog_row_removed",
            title="No longer matches what it rests on",
            kind="contradiction",
            evidence=KnowledgeContradictionEvidence(
                source="product-catalog", summary="4411: no longer listed."
            ),
        )
        asyncio.run(
            raise_knowledge_flag(
                notices, ref, finding.reason, finding.title, text=finding.flag_text
            )
        )
        _flag(notices, entry, 1, "unused", "Not used lately")

        detail = client.get(f"/api/knowledge/{entry}/flags").json()
        rows = {row["reason"]: row for row in detail["flags"]}
        assert rows["catalog_row_removed"]["check"] == {
            "id": "catalog-rows",
            "title": "Catalog rows still listed",
            "version": "1",
        }
        assert rows["catalog_row_removed"]["evidence"] == {
            "source": "product-catalog",
            "summary": "4411: no longer listed.",
        }
        # No registered check owns this reason, and its text cites no evidence.
        assert (rows["unused"]["check"], rows["unused"]["evidence"]) == (None, None)
        listed = client.get("/api/knowledge/flags").json()["flags"]
        assert {row["reason"]: row["check"] for row in listed}["catalog_row_removed"][
            "id"
        ] == "catalog-rows"


def test_a_flag_points_at_the_correction_a_check_proposed_and_keeping_it_settles_the_flag():
    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.knowledge.corrections import propose_knowledge_correction
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        entry = _add(client, "Refunds use compute_refund.", "Refunds")
        _flag(notices, entry, 1, "function_renamed", "Names a renamed function")
        evidence = KnowledgeContradictionEvidence(
            source="code-index", summary="compute_refund is now calculate_refund."
        )

        async def propose():
            current = await store.get_entry(entry, access_scope=_SCOPE)
            assert await propose_knowledge_correction(
                scoped_knowledge_reader(store, _SCOPE),
                current,
                KnowledgeCorrection(text="Refunds use calculate_refund."),
                reason="function_renamed",
                check_id="function-names",
                evidence=evidence,
                at=datetime.now(UTC),
            )

        asyncio.run(propose())
        (flag,) = client.get(f"/api/knowledge/{entry}/flags").json()["flags"]
        proposal = flag["correction"]["entry_id"]
        assert flag["correction"]["state"] == "pending"
        pending = client.get("/api/knowledge/pending").json()["entries"]
        assert [row["entry_id"] for row in pending] == [proposal]

        kept = client.post(
            f"/api/knowledge/{proposal}/approve", headers={"Idempotency-Key": "keep-correction"}
        )
        assert kept.status_code == 200, kept.text
        assert kept.json()["status"] == "active"
        detail = client.get(f"/api/knowledge/{entry}/flags").json()
        (flag,) = detail["flags"]
        assert flag["state"] == "edited" and flag["settled"]
        assert flag["correction"] == {"entry_id": proposal, "state": "kept"}
        assert detail["current_revision"] == 2
        assert [view["text"] for view in detail["revisions"] if view["current"]] == [
            "Refunds use calculate_refund."
        ]
        assert _states(client) == []


def test_keeping_a_correction_needs_the_entry_it_corrects_on_both_review_paths():
    from cryptography.hazmat.primitives.asymmetric import ec
    from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token

    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.knowledge.corrections import knowledge_correction_id, propose_knowledge_correction
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
    from cayu.knowledge.records import KnowledgeEntry

    store = InMemoryKnowledgeStore(access_scope=_SCOPE)

    async def seed() -> None:
        await store.create_entry(KnowledgeEntry(id="refunds", text="Refunds use compute_refund."))
        current = await store.get_entry("refunds", access_scope=_SCOPE)
        assert await propose_knowledge_correction(
            scoped_knowledge_reader(store, _SCOPE),
            current,
            KnowledgeCorrection(text="Refunds use calculate_refund."),
            reason="function_renamed",
            check_id="function-names",
            evidence=KnowledgeContradictionEvidence(
                source="code-index", summary="compute_refund is now calculate_refund."
            ),
            at=datetime.now(UTC),
        )

    asyncio.run(seed())
    proposal = knowledge_correction_id(
        KnowledgeRevisionRef(entry_id="refunds", revision=1), "function_renamed"
    )

    async def inbox_access(person, item):
        # The first member may decide proposals but not see the entry this one corrects.
        denied = item.knowledge is not None and item.knowledge.entry_id == "refunds"
        return not (person.subject == "person-1" and denied)

    key = ec.generate_private_key(ec.SECP256R1())
    limited, allowed = (
        _as(_token(key, role="member", sub=subject)) for subject in ("person-1", "person-2")
    )
    app = CayuApp(knowledge_store=store, knowledge_access_scope=_SCOPE, enable_logging=False)
    server = create_server(
        app, config=ServerConfig.protected(_auth(FakeJwks(key))), inbox_access=inbox_access
    )

    def current() -> KnowledgeEntry:
        return asyncio.run(store.get_entry("refunds", access_scope=_SCOPE))

    with TestClient(server) as client:
        keep = {"Idempotency-Key": "keep-correction"}
        # The keep route refuses the limited member, as editing the entry would.
        refused = client.post(f"/api/knowledge/{proposal}/approve", headers={**limited, **keep})
        assert refused.status_code == 404, refused.text
        # So does the inbox, where the member may see the proposal.
        (item,) = [
            item
            for item in client.get("/api/inbox", headers=limited).json()["items"]
            if item["kind"] == "knowledge"
        ]
        settled = client.post(
            f"/api/inbox/{item['id']}/settle", headers=limited, json={"decision": "keep"}
        )
        assert settled.status_code == 404, settled.text
        assert current().revision == 1

        # A member who may see both keeps it in the inbox: the entry's next revision is the
        # correction, and the inbox shows the proposal kept.
        settle = f"/api/inbox/{item['id']}/settle"
        kept = client.post(settle, headers=allowed, json={"decision": "keep"})
        assert kept.status_code == 200, kept.text
        assert kept.json()["item"]["settlement"]["decision"] == "keep"
        assert (current().revision, current().text) == (2, "Refunds use calculate_refund.")
        # Repeating the keep is checked alike, on both paths.
        assert client.post(settle, headers=limited, json={"decision": "keep"}).status_code == 404
        replay = client.post(f"/api/knowledge/{proposal}/approve", headers={**limited, **keep})
        assert replay.status_code == 404, replay.text
        again = client.post(settle, headers=allowed, json={"decision": "keep"})
        assert again.status_code == 200, again.text
        assert again.json()["replayed"] is True
        assert current().revision == 2


def test_an_edit_of_kind_or_metadata_meets_the_text_edits_guards():
    from cryptography.hazmat.primitives.asymmetric import ec
    from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token

    from cayu.knowledge.records import KnowledgeEntry

    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    asyncio.run(store.create_entry(KnowledgeEntry(id="returns", text="Returns within 30 days.")))

    async def inbox_access(person, item):
        # Admins act on any entry except one of the restricted kind.
        return item.knowledge is None or item.knowledge.kind != "restricted"

    key = ec.generate_private_key(ec.SECP256R1())
    admin, member = (
        _as(_token(key, sub=sub, role=role))
        for sub, role in (("ada", "admin"), ("grace", "member"))
    )
    app = CayuApp(knowledge_store=store, knowledge_access_scope=_SCOPE, enable_logging=False)
    server = create_server(
        app, config=ServerConfig.protected(_auth(FakeJwks(key))), inbox_access=inbox_access
    )

    def revise(headers, **body):
        return client.post(
            "/api/knowledge/returns/revise", headers=headers, json={"expected_revision": 1, **body}
        )

    with TestClient(server) as client:
        assert revise(member, kind="policy").status_code == 403  # Full access only.
        refused = revise(admin, kind="restricted")
        assert refused.status_code == 403, refused.text
        assert "kind" in refused.json()["detail"]
        for body in (
            {},
            {"metadata": {"cayu:revision_edit": None}},
            {"metadata": {"workspace_id": "w1"}},
            {"kind": " "},
            {"color": "blue"},
        ):
            answered = revise(admin, **body)
            assert answered.status_code == 422, (body, answered.text)
        assert asyncio.run(store.get_entry("returns", access_scope=_SCOPE)).revision == 1

        edited = revise(admin, kind="policy", metadata={"recheck": "never", "tier": 2})
        assert edited.status_code == 200, edited.text
        assert edited.json()["kind"] == "policy"
        assert edited.json()["metadata"] == {"recheck": "never", "tier": 2}
        stale = revise(admin, metadata={"tier": None})
        assert stale.status_code == 409, stale.text
        shown = client.get("/api/knowledge/kept/returns", headers=admin).json()
        assert (shown["kind"], shown["metadata"]["tier"]) == ("policy", 2)
        assert shown["checks"] == {
            "registered": 0,
            "exempt": False,
            "exempt_at_use": False,
            "applying": [],
            "undecided": [],
        }


def test_the_check_triggers_the_api_names_are_the_registrys():
    from typing import get_args

    from cayu.knowledge.checks import KnowledgeCheckTrigger
    from cayu.server.contracts import ApiKnowledgeCheckRef

    (listed,) = get_args(ApiKnowledgeCheckRef.model_fields["triggers"].annotation)
    assert get_args(listed) == get_args(KnowledgeCheckTrigger)


def test_an_edit_that_keeps_the_text_waits_for_an_open_flag():
    notices = InMemoryNoticeStore()
    with _client(notices) as client:
        kept, edited = _add(client, "Ships in blue.", "Colour"), _add(client, "Ships red.", "Red")
        for entry in (kept, edited):
            _flag(notices, entry, 1, "sku_discontinued", "Names a retired product")

        # An edit the revision already has succeeds unchanged and settles nothing.
        same = client.post(
            f"/api/knowledge/{kept}/revise", json={"title": "Colour", "expected_revision": 1}
        )
        assert same.status_code == 200, same.text
        assert (same.json()["changed"], same.json()["revision"]) == (False, 1)
        refused = client.post(
            f"/api/knowledge/{kept}/revise", json={"kind": "policy", "expected_revision": 1}
        )
        assert refused.status_code == 409, refused.text
        assert "open flag" in refused.json()["detail"]
        assert _states(client) == [
            (kept, 1, "sku_discontinued", "open"),
            (edited, 1, "sku_discontinued", "open"),
        ]
        # Confirmed still correct, it goes ahead.
        confirmed = client.post(f"/api/knowledge/{kept}/confirm", json={"expected_revision": 1})
        assert confirmed.status_code == 200, confirmed.text
        moved = client.post(
            f"/api/knowledge/{kept}/revise", json={"kind": "policy", "expected_revision": 1}
        )
        assert moved.status_code == 200, moved.text
        # New text goes ahead with the flag open, as before.
        rewritten = client.post(
            f"/api/knowledge/{edited}/revise",
            json={"text": "Ships in red.", "kind": "policy", "expected_revision": 1},
        )
        assert rewritten.status_code == 200, rewritten.text


@pytest.mark.parametrize("path", ["revise", "retire", "retire reviewed", "approve", "inbox", "off"])
def test_a_change_resolves_the_question_on_the_revision_it_leaves_through_the_app(
    path, monkeypatch
):
    from cayu.knowledge.checks import (
        RECHECK_CANNOT_TELL_REASON,
        KnowledgeChecks,
        KnowledgeCorrection,
        scoped_knowledge_reader,
    )
    from cayu.knowledge.corrections import knowledge_correction_id, propose_knowledge_correction
    from cayu.knowledge.flags import knowledge_flag_key
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        knowledge_checks=KnowledgeChecks(ask_on_cannot_tell=path != "off"),
        enable_logging=False,
    )
    resolved, resolve = [], app.resolve_notice

    async def through_app(key):
        resolved.append(key)
        return await resolve(key)

    monkeypatch.setattr(app, "resolve_notice", through_app)
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        entry = _add(client, "Refunds use compute_refund.", "Refunds")
        ref = KnowledgeRevisionRef(entry_id=entry, revision=1)
        _flag(notices, entry, 1, RECHECK_CANNOT_TELL_REASON, "Asked")
        _flag(notices, entry, 1, "function_renamed", "Names a renamed function")
        asyncio.run(
            propose_knowledge_correction(
                scoped_knowledge_reader(store, _SCOPE),
                asyncio.run(store.get_entry(entry, access_scope=_SCOPE)),
                KnowledgeCorrection(text="Refunds use calculate_refund."),
                reason="function_renamed",
                check_id="function-names",
                evidence=KnowledgeContradictionEvidence(source="code-index", summary="Renamed."),
                at=datetime.now(UTC),
            )
        )
        proposal = knowledge_correction_id(ref, "function_renamed")
        if path in ("revise", "off"):
            edit = {"text": "Refunds use calculate_refund.", "expected_revision": 1}
            done = client.post(f"/api/knowledge/{entry}/revise", json=edit)
        elif path.startswith("retire"):
            body = {"reason": "Gone."} if path == "retire reviewed" else {"expected_revision": 1}
            done = client.post(f"/api/knowledge/{entry}/retire", json=body)
        elif path == "approve":
            done = client.post(
                f"/api/knowledge/{proposal}/approve", headers={"Idempotency-Key": "k"}
            )
        else:
            (item,) = client.get("/api/inbox", params={"kind": "knowledge"}).json()["items"]
            done = client.post(f"/api/inbox/{item['id']}/settle", json={"decision": "keep"})
        assert done.status_code == 200, done.text

        def status(reason):
            return asyncio.run(notices.get_notice(knowledge_flag_key(ref, reason))).status

        asked = knowledge_flag_key(ref, RECHECK_CANNOT_TELL_REASON)
        # Off: nothing is read or resolved here; the flag maintenance pass settles it.
        assert resolved == ([] if path == "off" else [asked])
        assert status(RECHECK_CANNOT_TELL_REASON) == ("open" if path == "off" else "resolved")
        assert status("function_renamed") == "open"


def test_revise_takes_a_date_and_a_basis():
    source = {"kind": "file", "reference": "returns.md", "fingerprint": "3f2a"}
    with _client(InMemoryNoticeStore()) as client:
        entry = _add(client, "Returns within 30 days.", "Returns policy")

        def revise(revision: int, **body):
            return client.post(
                f"/api/knowledge/{entry}/revise", json={"expected_revision": revision, **body}
            )

        def shown() -> tuple:
            kept = client.get(f"/api/knowledge/kept/{entry}").json()
            return kept["valid_until"], [item["reference"] for item in kept["basis"]]

        dated = revise(1, valid_until="2099-01-01T02:00:00+02:00")
        assert dated.status_code == 200, dated.text
        assert dated.json()["valid_until"] == "2099-01-01T00:00:00+00:00"
        assert "basis" not in dated.json()
        sourced = revise(2, basis=[source])
        assert sourced.status_code == 200, sourced.text
        (item,) = sourced.json()["basis"]
        assert {key: item[key] for key in source} == source and item["observed_at"]
        assert "valid_until" not in sourced.json()
        # What is left out stays; so does a null basis, as a null title does.
        assert revise(3, title="Returns", basis=None).json()["revision"] == 4
        assert shown() == ("2099-01-01T00:00:00+00:00", ["returns.md"])

        for body in (
            {"valid_until": "soon"},
            {"valid_until": "2099-01-01T00:00:00"},
            {"valid_until": ["2099-01-01T00:00:00Z"]},
            {"valid_until": {}},
            {"basis": []},
            {"basis": "returns.md"},
            {"basis": [{"kind": "file"}]},
            {"basis": [{**source, "reference": 7}]},
            {"basis": [{**source, "reference": " "}]},
            {"basis": [source, source]},
            {"basis": [{**source, "observed_at": "2099-01-01T00:00:00Z"}]},
            {"basis": [{**source, "observed_at": "2020-01-01T00:00:00"}]},
            {"basis": None},
        ):
            refused = revise(4, **body)
            assert refused.status_code == 422, (body, refused.text)
        assert shown() == ("2099-01-01T00:00:00+00:00", ["returns.md"])

        # A null date keeps the one the entry has, as leaving it out does.
        assert revise(4, valid_until=None).status_code == 422
        for keeps in (None, False):
            assert revise(4, valid_until=None, remove_valid_until=keeps).status_code == 422
        kept = revise(4, title="Returns policy", valid_until=None, remove_valid_until=False)
        assert kept.status_code == 200, kept.text
        assert "valid_until" not in kept.json()
        assert shown() == ("2099-01-01T00:00:00+00:00", ["returns.md"])

        both = revise(5, valid_until="2099-02-01T00:00:00Z", remove_valid_until=True)
        assert both.status_code == 422
        assert both.json()["detail"] == "Give a new date or remove the date, not both."
        for value in ("true", 1):
            assert revise(5, remove_valid_until=value).status_code == 422, value
        assert shown() == ("2099-01-01T00:00:00+00:00", ["returns.md"])

        removed = revise(5, remove_valid_until=True)
        assert removed.status_code == 200, removed.text
        assert (removed.json()["revision"], removed.json()["valid_until"]) == (6, None)
        assert shown() == (None, ["returns.md"])


_NO_TIMEZONE = "valid_until must include a timezone, such as Z or +00:00."
_NO_TIME = "valid_until must be an ISO 8601 time."


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ("20270630", _NO_TIMEZONE),
        (20270630, _NO_TIMEZONE),
        ("2027-06-30", _NO_TIMEZONE),
        ("2027-06-30T00:00:00", _NO_TIMEZONE),
        ("1814313600", _NO_TIME),
        (1814313600, _NO_TIME),
        (1814313600.5, _NO_TIME),
        ("soon", _NO_TIME),
        ("", _NO_TIME),
        ("2027-06-30T00:00:00Z", None),
        ("2027-06-30T02:00:00+02:00", None),
    ],
)
def test_a_date_is_read_as_the_command_reads_it(given, said):
    from cayu.cli._control_plane_actions import knowledge_valid_until

    with _client(InMemoryNoticeStore()) as client:
        entry = _add(client, "Returns within 30 days.", "Returns policy")
        answered = client.post(
            f"/api/knowledge/{entry}/revise",
            json={"expected_revision": 1, "valid_until": given},
        )
        shown = client.get(f"/api/knowledge/kept/{entry}").json()["valid_until"]
    if said is None:
        assert answered.status_code == 200, answered.text
        assert shown == "2027-06-30T00:00:00+00:00"
        return
    assert (answered.status_code, answered.json()["detail"], shown) == (422, said, None)
    with pytest.raises(ValueError) as refused:
        knowledge_valid_until(str(given))
    assert str(refused.value) == said.replace("valid_until", "--valid-until")


def _edit(edit: dict) -> tuple[int, str, dict]:
    """The status and body of one edit, and the entry after it."""

    with _client(InMemoryNoticeStore()) as client:
        entry = _add(client, "Returns within 30 days.", "Returns policy")
        answered = client.post(
            f"/api/knowledge/{entry}/revise", json={"expected_revision": 1, **edit}
        )
        shown = client.get(f"/api/knowledge/kept/{entry}").json()
    return answered.status_code, answered.text, shown


def _observed(at: object) -> dict:
    return {"basis": [{"kind": "file", "reference": "returns.md", "observed_at": at}]}


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ("0001-01-01T00:00:00+05:00", "`observed_at` is out of range"),
        ("20260630", "observed_at must be an ISO 8601 time with a timezone."),
        (20260630, "observed_at must be an ISO 8601 time with a timezone."),
        (1782777600.5, "observed_at must be an ISO 8601 time with a timezone."),
        (4102444800, "observed_at must be an ISO 8601 time with a timezone."),
    ],
    ids=["first", "digits", "number", "float", "future_number"],
)
def test_an_edit_refuses_an_observation_past_the_calendar_or_a_number(given, said):
    status, body, shown = _edit(_observed(given))
    assert status == 422, body
    assert said in body
    assert (shown["revision"], shown["basis"]) == (1, [])


@pytest.mark.parametrize(
    "given",
    [
        "20260630120000Z",
        "20260630101500Z",
        "202606301200Z",
        "20260630120000+0000",
        "2026-06-30120000Z",
        "2026-06-30T00:00:00Z\x00junk",
        "20260630T13000Z",
        "20260630T100Z",
        "20260630T1015305Z",
    ],
    ids=["seconds", "quarter", "minutes", "offset", "extended", "nul", "five", "three", "seven"],
)
def test_an_edit_refuses_a_date_it_would_misread(given):
    status, body, shown = _edit({"valid_until": given})
    assert status == 422, body
    assert _NO_TIME in body
    assert (shown["revision"], shown["valid_until"]) == (1, None)


def test_an_edit_still_reads_every_other_date_as_before():
    for given, stored in {
        "20260630T130000Z": "2026-06-30T13:00:00+00:00",
        "20260630T1300Z": "2026-06-30T13:00:00+00:00",
        "20260630 1200Z": "2026-06-30T12:00:00+00:00",
        "2026-W27-2T12:00:00Z": "2026-06-30T12:00:00+00:00",
        "2026-06-30T12:00:00+02": "2026-06-30T10:00:00+00:00",
    }.items():
        status, body, shown = _edit({"valid_until": given})
        assert status == 200, body
        assert shown["valid_until"] == stored
    status, body, shown = _edit(_observed("2026-06-30T02:00:00+02:00"))
    assert status == 200, body
    observed = shown["basis"][0]["observed_at"].replace("Z", "+00:00")
    assert observed == "2026-06-30T00:00:00+00:00"
    status, body, shown = _edit(_observed("9999-12-31T23:59:59-05:00"))
    assert (status, shown["revision"]) == (422, 1), body


@pytest.mark.parametrize(
    "given",
    ["9999-12-31T23:59:59-05:00", "0001-01-01T00:00:00+05:00"],
    ids=["last", "first"],
)
def test_an_edit_says_a_date_is_past_the_calendar(given):
    status, body, shown = _edit({"valid_until": given})
    said = "`valid_until` is out of range: in UTC it must be in years 1 to 9999."
    assert (status, json.loads(body)["detail"]) == (422, said)
    assert (shown["revision"], shown["valid_until"]) == (1, None)


def test_null_in_every_optional_field_leaves_it_as_it_is():
    from cayu.server._knowledge_flags import ReviseKnowledgeRequest

    optional = set(ReviseKnowledgeRequest.model_fields) - {"expected_revision", "text"}
    with _client(InMemoryNoticeStore()) as client:
        entry = _add(client, "Returns within 30 days.", "Returns policy")
        source = {"kind": "file", "reference": "returns.md"}
        full = {
            "kind": "policy",
            "metadata": {"team": "ops"},
            "basis": [source],
            "valid_until": "2099-01-01T00:00:00Z",
        }
        url = f"/api/knowledge/{entry}/revise"
        assert client.post(url, json={"expected_revision": 1, **full}).status_code == 200

        def shown() -> dict:
            kept = client.get(f"/api/knowledge/kept/{entry}").json()
            return {name: kept[name] for name in ("title", "kind", "basis", "valid_until")}

        before = shown()
        answered = client.post(
            url,
            json={
                "expected_revision": 2,
                "text": "Returns within 60 days.",
                **dict.fromkeys(optional),
            },
        )
        assert answered.status_code == 200, answered.text
        assert answered.json()["revision"] == 3
        assert shown() == before
        kept = client.get(f"/api/knowledge/kept/{entry}").json()
        assert "60 days" in str(kept) and kept["metadata"]["team"] == "ops"


def test_a_secret_in_a_basis_is_redacted_in_the_receipt():
    from cayu.vaults.redaction import SecretRedactor

    secret = "sk-example-0123456789abcdef"
    app = CayuApp(
        knowledge_store=InMemoryKnowledgeStore(access_scope=_SCOPE),
        knowledge_access_scope=_SCOPE,
        secret_redactor=SecretRedactor(secret),
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        entry = _add(client, "Returns within 30 days.", "Returns policy")
        source = {"kind": "url", "reference": f"https://example.com/?key={secret}"}
        for expected_revision, changed in ((1, True), (1, True), (2, False)):
            answered = client.post(
                f"/api/knowledge/{entry}/revise",
                json={"expected_revision": expected_revision, "basis": [source]},
            )
            # Made, replayed, and asked for again.
            assert answered.status_code == 200, answered.text
            assert answered.json()["changed"] is changed
            assert len(answered.json()["basis"]) == 1
            assert secret not in answered.text


def test_an_edit_that_keeps_the_text_keeps_that_a_person_confirmed_it():
    from cayu.knowledge.flags import StoreFlags
    from cayu.tools._knowledge_change import confirmed_by_person

    notices = InMemoryNoticeStore()
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    app = CayuApp(
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
        enable_logging=False,
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        entry = _add(client, "Ships in blue.\nShips weekly.", "Colour")
        sent = "Ships in blue. \r\nShips weekly.\r\n"

        def revise(revision: int, **change):
            return client.post(
                f"/api/knowledge/{entry}/revise", json={"expected_revision": revision, **change}
            )

        async def confirmed(revision: int) -> bool:
            ref = KnowledgeRevisionRef(entry_id=entry, revision=revision)
            return await confirmed_by_person([await StoreFlags.of(notices, store)], store, ref)

        _flag(notices, entry, 1, "sku_discontinued", "Names a retired product")
        # Only line endings and trailing whitespace: the flag questions the same text.
        refused = revise(1, text=sent, title="Colours")
        assert refused.status_code == 409, refused.text
        same = revise(1, text=sent)
        assert (same.status_code, same.json()["changed"]) == (200, False)

        answered = client.post(f"/api/knowledge/{entry}/confirm", json={"expected_revision": 1})
        assert answered.status_code == 200, answered.text
        titled = revise(1, text=sent, title="Colours")
        assert (titled.status_code, titled.json()["revision"]) == (200, 2), titled.text
        assert client.portal.call(confirmed, 2)
        kept = client.get(f"/api/knowledge/kept/{entry}").json()
        assert kept["text"] == "Ships in blue.\nShips weekly."
        assert (kept["last_confirmed_at"], kept["last_confirmed_by"]) == (None, None)
        # The mark asks nobody anything and isn't listed as a flag.
        assert _states(client) == []

        assert revise(2, text="Ships in red.").json()["revision"] == 3
        assert not client.portal.call(confirmed, 3)
