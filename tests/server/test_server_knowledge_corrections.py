"""Keeping and dropping a correction a knowledge check proposed, on both review paths (the
keep and drop routes, and the inbox), for every store (memory, SQLite, PostgreSQL), bound to
its scope when built (as generated projects build it) or given the scope on each call, under
each scope an application can give its review: active entries only; active and pending;
active, pending and archived."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.knowledge._model_retirements import settle_model_knowledge_retirement
from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
from cayu.knowledge.corrections import (
    KNOWLEDGE_RETIREMENT,
    knowledge_correction_id,
    model_correction_author,
    propose_knowledge_correction,
)
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeBasisRequirement,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.scopes import knowledge_review_scope
from cayu.notices import InMemoryNoticeStore
from cayu.server import ServerConfig, create_server
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope

_PRIVILEGED = KnowledgeAccessScope.privileged()
_ACTIVE, _PENDING, _ARCHIVED = (
    KnowledgeStatus.ACTIVE,
    KnowledgeStatus.PENDING,
    KnowledgeStatus.ARCHIVED,
)
SCOPES = {
    "active": [_ACTIVE],
    "active+pending": [_ACTIVE, _PENDING],
    "active+pending+archived": [_ACTIVE, _PENDING, _ARCHIVED],
}
KEEPING = ["active+pending", "active+pending+archived"]
REASON = "function_renamed"
OLD, NEW = "Refunds use compute_refund.", "Refunds use calculate_refund."
WHY = "Refunds moved to another service."
_BASIS = [
    KnowledgeBasisItem(
        kind="function", reference="compute_refund", observed_at=datetime(2026, 1, 1, tzinfo=UTC)
    )
]


class Agent:
    """A running agent whose knowledge review has one scope, with one proposed correction
    of one entry and its open flag; two members who may review."""

    def __init__(
        self,
        request,
        tmp_path,
        *,
        backend: str,
        binding: str,
        scope: str,
        retires: bool = False,
        team: str | None = None,
        rule=None,
    ) -> None:
        from cryptography.hazmat.primitives.asymmetric import ec
        from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token

        self.backend = backend
        self.scope = KnowledgeAccessScope(allow_all_namespaces=True, allowed_statuses=SCOPES[scope])
        self.dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None
        self.path = tmp_path / f"knowledge-{uuid.uuid4().hex}.db"
        if backend == "memory" and binding == "bound" and _PENDING not in SCOPES[scope]:
            pytest.skip("a memory store shares nothing, so no other scope can propose into it")
        self.entry_id = f"refunds-{uuid.uuid4().hex[:8]}"
        self.ref = KnowledgeRevisionRef(entry_id=self.entry_id, revision=1)
        self.retires = retires
        self.labels = {} if team is None else {"team": team}
        self.proposal = knowledge_correction_id(
            self.ref, KNOWLEDGE_RETIREMENT if retires else REASON
        )
        bound = binding == "bound"
        requirement = KnowledgeBasisRequirement()
        self.store = self._open(self.scope if bound else None, requirement)
        self.notices = InMemoryNoticeStore()
        if backend == "memory":
            # One store object: seed it through its own scope, or a privileged one.
            asyncio.run(self._seed(self.store, self.scope if bound else _PRIVILEGED))
        else:
            seeder = self._open(None, requirement)
            asyncio.run(self._seed_and_close(seeder))
        key = ec.generate_private_key(ec.SECP256R1())
        self.first, self.second = (
            _as(_token(key, role="member", sub=subject)) for subject in ("person-1", "person-2")
        )
        app = CayuApp(
            knowledge_store=self.store,
            knowledge_access_scope=self.scope,
            knowledge_review_labels=self.labels or None,
            notice_store=self.notices,
            enable_logging=False,
        )
        self.client = TestClient(
            create_server(
                app,
                config=ServerConfig.protected(_auth(FakeJwks(key))),
                inbox_access=rule,
            )
        )

    def _open(self, scope, requirement):
        if self.backend == "memory":
            return InMemoryKnowledgeStore(access_scope=scope, basis_requirement=requirement)
        if self.backend == "sqlite":
            from cayu.storage import SQLiteKnowledgeStore

            return SQLiteKnowledgeStore(
                self.path, access_scope=scope, basis_requirement=requirement
            )
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.migrations import SchemaMode

        return PostgresKnowledgeStore(
            self.dsn,
            schema_mode=SchemaMode.CREATE,
            access_scope=scope,
            basis_requirement=requirement,
        )

    async def _seed_and_close(self, store) -> None:
        try:
            await self._seed(store, _PRIVILEGED)
        finally:
            await store.close()

    async def _seed(self, store, scope) -> None:
        await store.create_entry(
            KnowledgeEntry(id=self.entry_id, text=OLD, basis=_BASIS, labels=self.labels),
            access_scope=scope,
        )
        entry = await store.get_entry(self.entry_id, access_scope=scope)
        if self.retires:
            await self._propose_retirement(scoped_knowledge_reader(store, scope), entry)
            return
        await raise_knowledge_flag(self.notices, self.ref, REASON, "Names a renamed function")
        assert await propose_knowledge_correction(
            scoped_knowledge_reader(store, scope),
            entry,
            KnowledgeCorrection(text=NEW),
            reason=REASON,
            check_id="function-names",
            evidence=KnowledgeContradictionEvidence(
                source="code-index", summary="compute_refund is now calculate_refund."
            ),
            at=datetime.now(UTC),
        )

    async def _propose_retirement(self, knowledge, entry) -> None:
        async def retire(decision) -> bool:
            raise AssertionError("no rule decides here")

        outcome = await settle_model_knowledge_retirement(
            knowledge,
            entry,
            session_id="told",
            tool="retire_knowledge",
            evidence=KnowledgeContradictionEvidence(source="agent", summary=WHY),
            at=datetime.now(UTC),
            author=model_correction_author("support"),
            retire=retire,
        )
        assert outcome == "proposed"

    def read(self, entry_id: str) -> KnowledgeEntry | None:
        """``entry_id`` as it stands, read through a privileged store of its own (a bound
        memory store through its own review scope)."""

        return asyncio.run(
            self._privileged(lambda store, scope: store.get_entry(entry_id, access_scope=scope))
        )

    async def _privileged(self, call):
        if self.backend == "memory":
            bound = self.store.bound_access_scope()
            return await call(
                self.store, _PRIVILEGED if bound is None else knowledge_review_scope(bound)
            )
        store = self._open(None, None)
        try:
            return await call(store, _PRIVILEGED)
        finally:
            await store.close()

    def approve(self, person, key: str, reason: str | None = None):
        return self.client.post(
            f"/api/knowledge/{self.proposal}/approve",
            headers={**person, "Idempotency-Key": f"{self.entry_id}-{key}"},
            json=None if reason is None else {"reason": reason},
        )

    def reject(self, person, key: str):
        return self.client.post(
            f"/api/knowledge/{self.proposal}/reject",
            headers={**person, "Idempotency-Key": f"{self.entry_id}-{key}"},
            json={"reason": "Not renamed."},
        )

    def item(self, person) -> str | None:
        listed = self.client.get("/api/inbox", params={"kind": "knowledge"}, headers=person)
        found = [item["id"] for item in listed.json()["items"] if item["kind"] == "knowledge"]
        return found[0] if found else None

    def settle(self, person, item_id: str, decision: str, reason: str | None = None):
        body = {"decision": decision, **({} if reason is None else {"reason": reason})}
        return self.client.post(f"/api/inbox/{item_id}/settle", headers=person, json=body)

    def edit_meanwhile(self) -> None:
        """A person edits the entry, as `cayu knowledge edit` on the store does."""

        from cayu.knowledge._flag_settlement import revise_knowledge_entry

        async def edit(store, scope):
            bound = (
                scope if self.backend != "memory" else (self.store.bound_access_scope() or scope)
            )
            entry = await store.get_entry(self.entry_id, access_scope=bound)
            await revise_knowledge_entry(
                store,
                entry,
                text="Refunds use refund_total.",
                expected_revision=1,
                by="person-3",
                access_scope=bound,
            )

        asyncio.run(self._privileged(edit))

    def move_to(self, team: str) -> None:
        """The entry goes to another team, in use there."""

        async def move(store, scope):
            entry = await store.get_entry(self.entry_id, access_scope=scope)
            # A bound memory store writes through its own scope only.
            bound = store.bound_access_scope() if self.backend == "memory" else None
            if bound is not None and entry.status not in bound.allowed_statuses:
                pytest.skip("no other scope can write to a bound memory store")
            await store.append_entry_revision(
                entry.model_copy(
                    update={
                        "revision": entry.revision + 1,
                        "status": _ACTIVE,
                        "labels": {"team": team},
                    }
                ),
                expected_revision=entry.revision,
                access_scope=bound or scope,
            )

        asyncio.run(self._privileged(move))

    def flag_state(self) -> str:
        detail = self.client.get(f"/api/knowledge/{self.entry_id}/flags", headers=self.first)
        (flag,) = detail.json()["flags"]
        return flag["state"]

    def corrected(self) -> None:
        entry = self.read(self.entry_id)
        assert (entry.revision, entry.status, entry.text) == (2, _ACTIVE, NEW)
        assert self.read(self.proposal).status is _ARCHIVED

    def untouched(self) -> None:
        entry = self.read(self.entry_id)
        assert (entry.revision, entry.text) == (1, OLD)
        assert self.read(self.proposal).status is _PENDING

    def __enter__(self) -> Agent:
        self.client.__enter__()
        return self

    def __exit__(self, *exc_info) -> None:
        try:
            if self.backend != "memory":
                # Closed on the loop the server used it on.
                self.client.portal.call(self.store.close)
        finally:
            self.client.__exit__(*exc_info)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def backend(request):
    return request.param


@pytest.fixture(params=["bound", "unbound"])
def binding(request):
    return request.param


@pytest.fixture
def agent_for(request, tmp_path, backend, binding):
    def make(scope: str, **asked) -> Agent:
        return Agent(request, tmp_path, backend=backend, binding=binding, scope=scope, **asked)

    return make


@pytest.mark.parametrize("scope", KEEPING)
def test_the_keep_route_answers_the_corrected_entry_first_on_replay_and_to_others(
    agent_for, scope
) -> None:
    agent = agent_for(scope)
    with agent:
        first = agent.approve(agent.first, "keep-1", reason="Renamed in the billing module.")
        assert first.status_code == 200, first.text
        body = first.json()
        assert (body["entry_id"], body["revision"], body["status"]) == (agent.entry_id, 2, "active")
        assert body["kept_correction"] == agent.proposal
        assert body["reason"] == "Renamed in the billing module."
        agent.corrected()
        assert agent.flag_state() == "edited"
        replay = agent.approve(agent.first, "keep-1", reason="Renamed in the billing module.")
        assert replay.status_code == 200, replay.text
        assert replay.json() == body
        other = agent.approve(agent.second, "keep-2")
        assert other.status_code == 409, other.text
        assert f"revision 2 of '{agent.entry_id}'" in other.json()["detail"]
        same_key = agent.approve(agent.second, "keep-1")
        assert same_key.status_code == 409, same_key.text
        agent.corrected()


@pytest.mark.parametrize("scope", KEEPING)
def test_the_inbox_keep_answers_settled_first_on_replay_and_to_others(agent_for, scope) -> None:
    agent = agent_for(scope)
    with agent:
        item = agent.item(agent.first)
        assert item is not None
        first = agent.settle(agent.first, item, "keep", reason="Renamed.")
        assert first.status_code == 200, first.text
        settled = first.json()["item"]
        assert first.json()["replayed"] is False and settled["status"] == "settled"
        assert settled["settlement"]["decision"] == "keep"
        assert settled["settlement"]["reason"] == "Renamed."
        assert settled["settlement"]["decided_by"]["subject"] == "person-1"
        agent.corrected()
        replay = agent.settle(agent.first, item, "keep", reason="Renamed.")
        assert replay.status_code == 200, replay.text
        assert replay.json() == {"replayed": True, "item": settled}
        other = agent.settle(agent.second, item, "keep")
        assert other.status_code == 409, other.text
        assert agent.settle(agent.first, item, "drop").status_code == 409
        agent.corrected()


@pytest.mark.parametrize("scope", KEEPING)
def test_a_keep_after_the_entry_was_edited_is_refused_on_both_paths(agent_for, scope) -> None:
    agent = agent_for(scope)
    with agent:
        item = agent.item(agent.first)
        agent.edit_meanwhile()
        refused = agent.approve(agent.first, "keep-1")
        assert refused.status_code == 409, refused.text
        assert "no longer its current" in refused.json()["detail"]
        inbox = agent.settle(agent.first, item, "keep")
        assert inbox.status_code == 409, inbox.text
        assert inbox.json()["detail"]["item"]["status"] == "pending"
        entry = agent.read(agent.entry_id)
        assert (entry.revision, entry.text) == (2, "Refunds use refund_total.")
        assert agent.read(agent.proposal).status is _PENDING


@pytest.mark.parametrize("scope", KEEPING)
def test_a_drop_leaves_the_flag_on_both_paths_first_and_on_replay(agent_for, scope) -> None:
    agent = agent_for(scope)
    with agent:
        first = agent.reject(agent.first, "drop-1")
        assert first.status_code == 200, first.text
        assert (first.json()["entry_id"], first.json()["status"]) == (agent.proposal, "archived")
        replay = agent.reject(agent.first, "drop-1")
        assert replay.status_code == 200, replay.text
        assert agent.read(agent.entry_id).revision == 1
        assert agent.flag_state() == "open"
    other = agent_for(scope)
    with other:
        item = other.item(other.first)
        dropped = other.settle(other.first, item, "drop")
        assert dropped.status_code == 200, dropped.text
        again = other.settle(other.first, item, "drop")
        assert again.status_code == 200 and again.json()["replayed"] is True
        assert other.settle(other.second, item, "keep").status_code == 409
        assert other.read(other.entry_id).revision == 1
        assert other.flag_state() == "open"


def test_a_review_scope_without_pending_entries_sees_no_proposal(agent_for) -> None:
    agent = agent_for("active")
    with agent:
        assert agent.item(agent.first) is None
        assert agent.approve(agent.first, "keep-1").status_code == 404
        assert agent.reject(agent.first, "drop-1").status_code == 404
        agent.untouched()
        assert agent.flag_state() == "open"


@pytest.mark.parametrize("path", ["route", "inbox"])
@pytest.mark.parametrize("scope", KEEPING)
def test_keeping_a_proposed_retirement_archives_the_entry_on_both_paths(
    agent_for, scope, path
) -> None:
    agent = agent_for(scope, retires=True)
    with agent:
        item = agent.item(agent.first)
        assert item is not None
        listed = agent.client.get(
            "/api/inbox", params={"kind": "knowledge"}, headers=agent.first
        ).json()["items"]
        # What is asked and why come before the text that would go.
        assert listed[0]["detail"].startswith(f"Retire {agent.entry_id}, proposed by the agent")
        assert WHY in listed[0]["detail"] and OLD in listed[0]["detail"]

        def keep(person, key: str):
            if path == "inbox":
                return agent.settle(person, item, "keep", reason="Agreed.")
            return agent.approve(person, key, reason="Agreed.")

        first = keep(agent.first, "keep-1")
        assert first.status_code == 200, first.text
        if path == "route":
            body = first.json()
            assert (body["entry_id"], body["status"]) == (agent.entry_id, "archived")
            assert (body["kept_correction"], body["reason"]) == (agent.proposal, "Agreed.")
        else:
            settlement = first.json()["item"]["settlement"]
            assert (settlement["decision"], settlement["reason"]) == ("keep", "Agreed.")
        entry = agent.read(agent.entry_id)
        assert (entry.revision, entry.status, entry.text) == (2, _ARCHIVED, OLD)
        assert agent.read(agent.proposal).status is _ARCHIVED
        assert keep(agent.first, "keep-1").status_code == 200
        other = keep(agent.second, "keep-2")
        assert other.status_code == 409, other.text
        assert agent.read(agent.entry_id).revision == 2


async def _sees_every_item(person, scope) -> bool:
    return True


@pytest.mark.parametrize("rule", [None, _sees_every_item])
@pytest.mark.parametrize("path", ["route", "inbox"])
@pytest.mark.parametrize("scope", KEEPING)
@pytest.mark.parametrize("retires", [True, False])
def test_a_change_of_an_entry_that_moved_away_can_only_be_dropped(
    agent_for, scope, path, rule, retires
) -> None:
    agent = agent_for(scope, retires=retires, team="a", rule=rule)
    with agent:
        agent.move_to("secret-b")
        item = agent.item(agent.first)
        assert item is not None
        if path == "inbox":
            refused = agent.settle(agent.first, item, "keep")
            dropped = agent.settle(agent.first, item, "drop")
            again = agent.settle(agent.first, item, "drop")
        else:
            refused = agent.approve(agent.first, "keep-1")
            dropped = agent.reject(agent.first, "drop-1")
            again = agent.reject(agent.first, "drop-1")
        assert refused.status_code == 409, refused.text
        assert "isn't among the notes you review any more" in refused.text
        assert "drop the proposal" in refused.text
        assert (dropped.status_code, again.status_code) == (200, 200), dropped.text + again.text
        assert "secret-b" not in refused.text + dropped.text + again.text
        assert agent.item(agent.first) is None
        assert agent.read(agent.proposal).status is _ARCHIVED
        entry = agent.read(agent.entry_id)
        assert (entry.revision, entry.status) == (2, _ACTIVE)


@pytest.mark.parametrize("rule", [None, _sees_every_item])
@pytest.mark.parametrize("scope", KEEPING)
@pytest.mark.parametrize("retires", [True, False])
def test_a_kept_change_still_reads_as_kept_once_its_entry_moved_away(
    agent_for, scope, rule, retires
) -> None:
    agent = agent_for(scope, retires=retires, team="a", rule=rule)
    with agent:
        item = agent.item(agent.first)
        assert agent.settle(agent.first, item, "keep", reason="Agreed.").status_code == 200
        agent.move_to("secret-b")
        dropped = agent.settle(agent.second, item, "drop")
        assert dropped.status_code == 409, dropped.text
        settlement = dropped.json()["detail"]["item"]["settlement"]
        assert settlement["decision"] == "keep"
        assert "secret-b" not in dropped.text


class _Hides:
    """An inbox rule that hides nothing until told what to hide."""

    def __init__(self) -> None:
        self.entry_id: str | None = None
        self.kind: str | None = None

    async def __call__(self, person, scope) -> bool:
        note = scope.knowledge
        return note is None or (note.entry_id != self.entry_id and note.kind != self.kind)


@pytest.mark.parametrize("path", ["route", "inbox"])
@pytest.mark.parametrize("scope", KEEPING)
@pytest.mark.parametrize("retires", [True, False])
def test_a_repeated_keep_asks_the_rule_about_the_revision_it_answers_with(
    agent_for, scope, path, retires
) -> None:
    rule = _Hides()
    agent = agent_for(scope, retires=retires, team="a", rule=rule)
    with agent:
        item = agent.item(agent.first)

        def keep():
            if path == "inbox":
                return agent.settle(agent.first, item, "keep", reason="Agreed.")
            return agent.approve(agent.first, "keep-1", reason="Agreed.")

        assert keep().status_code == 200
        agent.move_to("secret-b")
        assert keep().status_code == 200
        rule.entry_id = agent.entry_id
        hidden = keep()
        assert hidden.status_code == 404, hidden.text
        assert NEW not in hidden.text and OLD not in hidden.text


@pytest.mark.parametrize("path", ["route", "inbox"])
def test_a_keep_cut_short_is_not_finished_for_someone_the_note_is_hidden_from(
    agent_for, path, monkeypatch
) -> None:
    rule = _Hides()
    agent = agent_for("active+pending+archived", team="a", rule=rule)
    with agent:
        item = agent.item(agent.first)

        def keep():
            if path == "inbox":
                return agent.settle(agent.first, item, "keep")
            return agent.approve(agent.first, "keep-1")

        async def stops(*args, **kwargs):
            raise ConnectionError("The process stopped.")

        with monkeypatch.context() as patched:
            patched.setattr(KnowledgeReviewWorkflow, "archive_reviewed", stops)
            with pytest.raises(ConnectionError):
                keep()
        assert agent.read(agent.entry_id).text == NEW
        agent.move_to("secret-b")
        rule.entry_id = agent.entry_id
        hidden = keep()
        assert hidden.status_code in {404, 409}, hidden.text
        assert NEW not in hidden.text or path == "inbox"
        assert agent.read(agent.proposal).status is _ACTIVE


def test_a_repeated_drop_asks_the_rule_about_the_revision_it_answers_with(agent_for) -> None:
    rule = _Hides()
    agent = agent_for("active+pending+archived", rule=rule)
    with agent:
        assert agent.reject(agent.first, "drop-1").status_code == 200
        kind = agent.read(agent.proposal).kind

        async def propose_again(store, scope):
            entry = await store.get_entry(agent.proposal, access_scope=scope)
            await store.append_entry_revision(
                entry.model_copy(update={"revision": 3, "status": _PENDING, "kind": "other"}),
                expected_revision=2,
                access_scope=scope,
            )

        asyncio.run(agent._privileged(propose_again))
        assert agent.reject(agent.first, "drop-1").status_code == 200
        rule.kind = kind
        hidden = agent.reject(agent.first, "drop-1")
        assert hidden.status_code == 404, hidden.text


def test_approve_and_reject_enforce_optional_expected_revision(agent_for) -> None:
    agent = agent_for("active+pending")
    with agent:
        # Advance the waiting proposal to revision 2.
        async def replace_wording(store, scope):
            write_scope = agent.scope if agent.backend == "memory" else scope
            reader = scoped_knowledge_reader(store, write_scope)
            entry = await reader.get_entry(agent.entry_id)
            assert await propose_knowledge_correction(
                reader,
                entry,
                KnowledgeCorrection(text="Refunds use compute_new_refund."),
                reason=REASON,
                check_id="function-names",
                evidence=KnowledgeContradictionEvidence(
                    source="code-index", summary="compute_refund is now compute_new_refund."
                ),
                at=datetime.now(UTC),
            )

        asyncio.run(agent._privileged(replace_wording))
        assert agent.read(agent.proposal).revision == 2

        # Keeping or dropping with stale revision 1 is refused (409).
        stale_keep = agent.client.post(
            f"/api/knowledge/{agent.proposal}/approve",
            headers={**agent.first, "Idempotency-Key": f"{agent.entry_id}-stale-keep"},
            json={"expected_revision": 1},
        )
        assert stale_keep.status_code == 409, stale_keep.text
        stale_drop = agent.client.post(
            f"/api/knowledge/{agent.proposal}/reject",
            headers={**agent.first, "Idempotency-Key": f"{agent.entry_id}-stale-drop"},
            json={"expected_revision": 1, "reason": "Stale."},
        )
        assert stale_drop.status_code == 409, stale_drop.text

        # Keeping with current revision 2 succeeds, and replaying with revision 1 is refused.
        keep_headers = {**agent.first, "Idempotency-Key": f"{agent.entry_id}-keep-rev2"}
        kept = agent.client.post(
            f"/api/knowledge/{agent.proposal}/approve",
            headers=keep_headers,
            json={"expected_revision": 2, "reason": "Reviewed rev 2."},
        )
        assert kept.status_code == 200, kept.text
        assert kept.json()["revision"] == 2
        assert agent.read(agent.entry_id).text == "Refunds use compute_new_refund."
        replayed_same = agent.client.post(
            f"/api/knowledge/{agent.proposal}/approve",
            headers=keep_headers,
            json={"expected_revision": 2, "reason": "Reviewed rev 2."},
        )
        assert replayed_same.status_code == 200, replayed_same.text
        replayed_wrong_rev = agent.client.post(
            f"/api/knowledge/{agent.proposal}/approve",
            headers=keep_headers,
            json={"expected_revision": 1, "reason": "Reviewed rev 2."},
        )
        assert replayed_wrong_rev.status_code == 409, replayed_wrong_rev.text


def test_reject_accepts_matching_expected_revision_and_refuses_mismatch_on_replay(
    agent_for,
) -> None:
    agent = agent_for("active+pending")
    with agent:
        headers = {**agent.first, "Idempotency-Key": f"{agent.entry_id}-drop-rev1"}
        dropped = agent.client.post(
            f"/api/knowledge/{agent.proposal}/reject",
            headers=headers,
            json={"expected_revision": 1, "reason": "Not right."},
        )
        assert dropped.status_code == 200, dropped.text
        assert dropped.json()["status"] == "archived"
        replayed = agent.client.post(
            f"/api/knowledge/{agent.proposal}/reject",
            headers=headers,
            json={"expected_revision": 1, "reason": "Not right."},
        )
        assert replayed.status_code == 200, replayed.text
        mismatched = agent.client.post(
            f"/api/knowledge/{agent.proposal}/reject",
            headers=headers,
            json={"expected_revision": 2, "reason": "Not right."},
        )
        assert mismatched.status_code == 409, mismatched.text


def test_inbox_replay_and_read_of_dropped_revision_after_check_reproposes(agent_for) -> None:
    agent = agent_for("active+pending")
    with agent:
        item_1 = agent.item(agent.first)
        assert item_1 is not None

        first_drop = agent.settle(agent.first, item_1, "drop", reason="Not right.")
        assert first_drop.status_code == 200, first_drop.text
        assert first_drop.json()["replayed"] is False
        assert agent.read(agent.proposal).revision == 2

        # Check re-proposes a different wording as revision 3 (pending).
        async def repropose(store, scope):
            write_scope = agent.scope if agent.backend == "memory" else scope
            reader = scoped_knowledge_reader(store, write_scope)
            entry = await reader.get_entry(agent.entry_id)
            assert await propose_knowledge_correction(
                reader,
                entry,
                KnowledgeCorrection(text="Refunds use compute_reproposed_refund."),
                reason=REASON,
                check_id="function-names",
                evidence=KnowledgeContradictionEvidence(
                    source="code-index", summary="compute_refund is now compute_reproposed_refund."
                ),
                at=datetime.now(UTC),
            )

        asyncio.run(agent._privileged(repropose))
        rev3 = agent.read(agent.proposal)
        assert (rev3.revision, rev3.status) == (3, _PENDING)

        # GET /api/inbox/{item_1}: first reviewer sees their settled drop; another non-full-access
        # reviewer sees settled drop with decided_by and reason redacted.
        first_get = agent.client.get(f"/api/inbox/{item_1}", headers=agent.first)
        assert first_get.status_code == 200, first_get.text
        assert first_get.json()["status"] == "settled"
        assert first_get.json()["settlement"]["decision"] == "drop"
        assert first_get.json()["settlement"]["reason"] == "Not right."
        assert first_get.json()["settlement"]["decided_by"] is not None

        second_get = agent.client.get(f"/api/inbox/{item_1}", headers=agent.second)
        assert second_get.status_code == 200, second_get.text
        assert second_get.json()["status"] == "settled"
        assert second_get.json()["settlement"]["decision"] == "drop"
        assert second_get.json()["settlement"]["decided_by"] is None
        assert second_get.json()["settlement"]["reason"] is None

        # Retrying the drop replays 200 (not 409 unavailable).
        retry_drop = agent.settle(agent.first, item_1, "drop", reason="Not right.")
        assert retry_drop.status_code == 200, retry_drop.text
        assert retry_drop.json()["replayed"] is True
        assert retry_drop.json()["item"]["status"] == "settled"
        assert retry_drop.json()["item"]["settlement"]["reason"] == "Not right."

        # Another reason or conflicting keep on item_1 gets 409.
        assert agent.settle(agent.first, item_1, "drop", reason="Other.").status_code == 409
        assert agent.settle(agent.first, item_1, "keep").status_code == 409

        # Second reviewer retrying drop gets 200 replayed with redacted attribution.
        second_retry = agent.settle(agent.second, item_1, "drop")
        assert second_retry.status_code == 200, second_retry.text
        assert second_retry.json()["replayed"] is True
        assert second_retry.json()["item"]["settlement"]["decided_by"] is None
        assert second_retry.json()["item"]["settlement"]["reason"] is None

        # The new revision 3 is listed in the inbox with dropped_before populated.
        item_3 = agent.item(agent.first)
        assert item_3 is not None and item_3 != item_1
