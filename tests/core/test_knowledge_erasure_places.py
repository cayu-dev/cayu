"""Every place that keeps an entry's text is erased with it or named by the preview.

One word is put in an entry, the entry goes through everything that copies it or shows it, and
after the erasure the whole database is searched for the word. What the preview says it can't
know is the only other place it may be.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Any, LiteralString, cast

import pytest
from tests.core.knowledge_maintenance_conformance import (
    maintenance_decision,
    maintenance_proposal,
)
from tests.core.test_knowledge_reader_sessions import _Database
from tests.core.work_context_store_conformance import (
    _delivery_processor,
    _stageable_delivery,
    context,
)

from cayu.events import Event, EventType
from cayu.knowledge._erasure_view import knowledge_erasure_view
from cayu.knowledge.checks import KnowledgeCorrection
from cayu.knowledge.corrections import (
    KNOWLEDGE_RETIREMENT,
    build_revision_proposal,
    knowledge_correction_id,
    write_revision_proposal,
)
from cayu.knowledge.corroboration import KnowledgeCorroboration, corroborated_knowledge_revision
from cayu.knowledge.edits import propose_knowledge_edit
from cayu.knowledge.erasure import erase_knowledge_entry
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.relations import KnowledgeRelation, KnowledgeRelationKind
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.usage import KnowledgeShown, knowledge_lookup_payload
from cayu.memory import AgentRecallProcessingRequest, RecallSituation
from cayu.messages import Message
from cayu.notices import InMemoryNoticeStore
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity
from cayu.sessions.requests import RunRequest, bind_knowledge_maintenance
from cayu.storage import (
    InMemoryKnowledgeStore,
    SQLiteAgentWorkContextStore,
    SQLiteKnowledgeStore,
)
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.work_context import (
    DEFAULT_AGENT_RECALL_CHECKPOINT_STREAM_ID,
    InMemoryAgentWorkContextStore,
)

pytestmark = pytest.mark.store_semantics

_WORD = "quetzalcoatlus"
_NOTE = "word-source"
_SPACE = "project:cayu"
_ALL = KnowledgeAccessScope.privileged()
_EXPIRY = datetime.now(UTC) + timedelta(days=30)
#: Who wrote the entry or vouched for it, and never looked it up.
_SOURCES = {"wrote-it", "vouched-for-it"}
#: The columns, attributes and keys that say whose a row is.
_OWNER = (
    "id",
    "entry_id",
    "session_id",
    "proposal_id",
    "replacement_entry_id",
    "notice_key",
    "key",
)


class _Stores:
    """The four stores of one application, in one database."""

    def __init__(self, name: str, tmp_path, request) -> None:
        self.name = name
        self.database = None if name == "memory" else _Database(name, tmp_path, request)

    async def open(self) -> None:
        if self.database is None:
            self.knowledge: Any = InMemoryKnowledgeStore(access_scope=_ALL)
            self.sessions: Any = InMemorySessionStore()
            self.notices: Any = InMemoryNoticeStore()
            self.work_contexts: Any = InMemoryAgentWorkContextStore()
            return
        self.sessions = await self.database.open()
        if self.name == "sqlite":
            self.knowledge = SQLiteKnowledgeStore(self.database.path, access_scope=_ALL)
            self.notices = SQLiteNoticeStore(self.database.path)
            self.work_contexts = SQLiteAgentWorkContextStore(self.database.path)
            return
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.notices_postgres import PostgresNoticeStore
        from cayu.storage.work_context_postgres import PostgresAgentWorkContextStore

        self.knowledge = PostgresKnowledgeStore(self.database.dsn, access_scope=_ALL)
        self.notices = PostgresNoticeStore(self.database.dsn)
        self.work_contexts = PostgresAgentWorkContextStore(self.database.dsn)

    async def close(self) -> None:
        if self.database is not None:
            for store in (self.knowledge, self.notices, self.work_contexts, self.sessions):
                await store.close()

    async def holders(self) -> dict[str, set[str]]:
        """Who the rows that hold the word belong to, by table."""

        found: dict[str, set[str]] = {}
        if self.database is None:
            for store in (self.knowledge, self.sessions, self.notices, self.work_contexts):
                for where, owners in _held(store, type(store).__name__):
                    found.setdefault(where, set()).add(owners)
            return found
        for table, columns, rows in await self._tables():
            for row in rows:
                if _WORD in repr(row):
                    values = dict(zip(columns, row, strict=True))
                    owner = [str(values[name]) for name in _OWNER if name in values]
                    found.setdefault(table, set()).add("|".join(owner))
        return found

    async def _tables(self) -> list[tuple[str, list[str], list[tuple]]]:
        """Every table with its rows, over one connection: opening one reads the whole schema."""

        assert self.database is not None
        if self.name == "sqlite":
            with closing(sqlite3.connect(self.database.path)) as connection:
                names = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name NOT LIKE 'cayu_knowledge_chunks_fts_%'"
                ).fetchall()
                read = [(name, connection.execute(f'SELECT * FROM "{name}"')) for (name,) in names]
                return [(name, [c[0] for c in rows.description], list(rows)) for name, rows in read]
        import psycopg

        found = []
        async with await psycopg.AsyncConnection.connect(self.database.dsn) as connection:
            names = await connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE'"
            )
            for (name,) in await names.fetchall():
                rows = await connection.execute(cast("LiteralString", f'SELECT * FROM "{name}"'))
                columns = [column.name for column in rows.description or ()]
                found.append((name, columns, await rows.fetchall()))
        return found


def _held(holder: Any, where: str) -> Iterator[tuple[str, str]]:
    """The items of an in-memory store's collections that hold the word, with their owners."""

    for name, value in vars(holder).items():
        if _WORD not in repr(value):
            if type(value).__module__.startswith("cayu.") and hasattr(value, "__dict__"):
                yield from _held(value, f"{where}.{name}")
            continue
        items = value.items() if isinstance(value, Mapping) else enumerate(value)
        for key, item in items:
            if _WORD in repr((key, item)):
                keys = key if isinstance(key, tuple) else (key,)
                owner = [str(getattr(item, one)) for one in _OWNER if hasattr(item, one)]
                yield f"{where}.{name}", "|".join([*map(str, keys), *owner])


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def stores(request, tmp_path) -> _Stores:
    return _Stores(request.param, tmp_path, request)


def _entry(entry_id: str, **fields: Any) -> tuple[KnowledgeEntry, list[KnowledgeChunk]]:
    text = f"The {_WORD} flew here."
    entry = KnowledgeEntry(id=entry_id, text=text, namespace=_SPACE, **fields)
    return entry, [KnowledgeChunk(id=f"{entry_id}-1", entry_id=entry_id, text=text, chunk_index=0)]


async def _session(stores: _Stores, session_id: str, *, parent: str | None = None, **bound: Any):
    request = RunRequest(
        session_id=session_id,
        agent_name="assistant",
        parent_session_id=parent,
        messages=[Message.text("user", "hi")],
        metadata=bound.get("metadata", {}),
    )
    if "sources" in bound:
        bind_knowledge_maintenance(request, {"role": "plan", "sources": bound["sources"]})
    await stores.sessions.create(
        request, identity=SessionIdentity(provider_name="scripted", model="m")
    )
    # What it was told, as its transcript would hold it.
    await stores.sessions.append_transcript_messages(
        session_id, [Message.text("assistant", f"I know about the {_WORD}.")]
    )


async def _look(stores: _Stores, session_id: str, *, shown: bool) -> None:
    """One lookup, as the tools record it: a read that shows it, or a search that held it back."""

    payload = knowledge_lookup_payload(
        None if shown else _SPACE,
        () if shown else (_NOTE,),
        None,
        [KnowledgeShown(_NOTE, 1, "text")] if shown else (),
        store_id=await stores.knowledge.read_store_identity(),
    )
    await stores.sessions.append_events(
        session_id,
        [Event(type=EventType.KNOWLEDGE_LOOKUP, session_id=session_id, payload=payload)],
    )


async def _fill(stores: _Stores) -> None:
    """Take the entry through everything that copies its text or shows it."""

    knowledge = stores.knowledge
    review = KnowledgeReviewWorkflow(knowledge, access_scope=_ALL)

    async def current() -> KnowledgeEntry:
        entry = await knowledge.get_entry(_NOTE, access_scope=_ALL)
        assert entry is not None
        return entry

    # Written by a session, and kept by a person: the receipt repeats the whole entry.
    await knowledge.create_entry(
        *_entry(
            _NOTE,
            status=KnowledgeStatus.PENDING,
            source_type="tool",
            source_id="wrote-it",
            created_by_type=KnowledgeActorType.MODEL,
            created_by="assistant",
            expires_at=_EXPIRY,
        )
    )
    who = {"reviewer_identity": "ana", "reviewer_version": "1"}
    await review.approve(_NOTE, operation_id="keep-note", **who)
    # Another session vouched for it.
    entry = await current()
    chunks = await knowledge.read_chunks(_NOTE)
    evidence = (await knowledge.read_evidence(_NOTE)).evidence
    successor, successor_chunks, successor_evidence = corroborated_knowledge_revision(
        entry,
        list(chunks),
        list(evidence),
        corroboration=KnowledgeCorroboration(
            session_id="vouched-for-it", recorded_at=datetime.now(UTC), reason=f"Saw a {_WORD}."
        ),
    )
    await knowledge.append_entry_revision(
        successor,
        successor_chunks,
        expected_revision=entry.revision,
        evidence=successor_evidence,
    )
    # One edit that was kept, and one that waits.
    for text, keep in ((f"A {_WORD} landed.", True), (f"A {_WORD} left.", False)):
        proposed = await propose_knowledge_edit(
            knowledge, await current(), text=text, proposer="importer", reason="Newer source"
        )
        assert proposed.proposal_id is not None
        if keep:
            await review.approve(proposed.proposal_id, operation_id="keep-edit", **who)
    # A proposal to retire it, which copies its text.
    entry = await current()
    ref = KnowledgeRevisionRef(entry_id=_NOTE, revision=entry.revision)
    proposal, proposal_chunks = build_revision_proposal(
        entry,
        KnowledgeCorrection(text=entry.text),
        proposal_id=knowledge_correction_id(ref, "stale"),
        created_by="assistant",
        created_by_type=KnowledgeActorType.MODEL,
        reason="stale",
        record={"proposed_by": "model", "change": KNOWLEDGE_RETIREMENT},
        at=datetime.now(UTC),
    )
    assert await write_revision_proposal(knowledge, entry, proposal, proposal_chunks)
    # A merge made from it and turned down, whose plan and entry repeat it.
    template = maintenance_proposal("word")
    merge = type(template).model_validate(
        {
            **template.model_dump(mode="python"),
            "sources": [ref],
            "relations": [
                relation.model_copy(update={"object": ref}) for relation in template.relations
            ],
            "rationale": f"Both tell of the {_WORD}.",
        }
    )
    await knowledge.create_entry(
        *_entry(
            merge.replacement.entry_id, status=KnowledgeStatus.PENDING, labels={"project": "cayu"}
        )
    )
    await knowledge.apply_maintenance_decision(
        merge,
        maintenance_decision(
            merge, operation_id="drop-merge", kind=KnowledgeMaintenanceDecisionKind.REJECT
        ),
    )
    # An entry that cites it, and one that is linked to it.
    await knowledge.create_entry(
        *_entry("cites-it"),
        evidence=[
            KnowledgeEvidence(
                id="cites-it-for",
                entry_id="cites-it",
                source_type="knowledge_revision",
                source_id=_NOTE,
                source_revision=str(ref.revision),
            )
        ],
    )
    await knowledge.create_entry(*_entry("linked-to-it"))
    await knowledge.publish_relations(
        [
            KnowledgeRelation(
                id="link",
                subject=KnowledgeRevisionRef(entry_id="linked-to-it", revision=1),
                object=ref,
                kind=KnowledgeRelationKind.DERIVED_FROM,
                created_by="ana",
            )
        ],
        operation_id="link",
    )
    # Flags about it and about another entry, which quotes it.
    for flagged in (ref, KnowledgeRevisionRef(entry_id="cites-it", revision=1)):
        await raise_knowledge_flag(
            stores.notices,
            flagged,
            "disputed",
            f"No {_WORD} here",
            store_id=await knowledge.read_store_identity(),
        )

    await _stage_recall(stores)
    named = {"entry_id": _NOTE, "revision": ref.revision}
    for session_id in (*sorted(_SOURCES), "read-it", "was-refused-it"):
        await _session(stores, session_id)
    await _look(stores, "read-it", shown=True)
    await _look(stores, "was-refused-it", shown=False)
    await _session(stores, "rechecked-it", metadata={"knowledge_recheck": named})
    await _session(stores, "merged-it", sources=[named])
    await _session(stores, "fork-of-reader", parent="read-it")
    await _session(stores, "fork-of-fork", parent="fork-of-reader")
    await _session(stores, "fork-of-writer", parent="wrote-it")


async def _stage_recall(stores: _Stores) -> None:
    """Recall that an agent is to be handed: the text and whatever else matched."""

    work = context(revision=1, operation_id="context")
    await stores.work_contexts.publish_work_context(work, expected_revision=None)
    now = datetime.now(UTC)
    # Recall reads with the agent's own scope, which these stores, opened to see all, refuse.
    scope = KnowledgeAccessScope.for_namespace(_SPACE)
    seen = InMemoryKnowledgeStore(access_scope=scope)
    await seen.create_entry(*_entry(_NOTE))
    result = await _delivery_processor(seen).process(
        AgentRecallProcessingRequest(
            agent_id="agent",
            work_context=work,
            situation=RecallSituation(
                query=_WORD,
                knowledge_access_scope=scope,
                knowledge_namespace=_SPACE,
                current_time=now,
            ),
            checkpoint_stream_id=DEFAULT_AGENT_RECALL_CHECKPOINT_STREAM_ID,
            processing_id="recall",
            operation_id="recall",
            updated_by="runtime",
            updated_at=now,
        )
    )
    await stores.work_contexts.stage_recall_delivery(
        _stageable_delivery(
            result, delivery_id="delivery", expected_checkpoint_revision=None, staged_at=now
        )
    )
    (found,) = await stores.work_contexts.read_recall_deliveries_with_entry(_NOTE)
    assert _WORD in repr(await stores.work_contexts.load_recall_delivery(found.delivery_id))


async def _view(stores: _Stores) -> dict[str, Any]:
    return await knowledge_erasure_view(
        stores.knowledge,
        _NOTE,
        notices=stores.notices,
        sessions=stores.sessions,
        work_contexts=stores.work_contexts,
        access_scope=_ALL,
        redact=lambda value: value,
    )


@pytest.mark.parametrize("state", ["live", "archived", "pruned", "half-erased"])
def test_every_place_that_keeps_the_text_is_erased_or_named(stores, state) -> None:
    async def scenario() -> tuple[dict[str, Any], dict[str, Any], dict[str, set[str]]]:
        await stores.open()
        try:
            await _fill(stores)
            entry = await stores.knowledge.get_entry(_NOTE, access_scope=_ALL)
            if state == "archived":
                await KnowledgeReviewWorkflow(stores.knowledge, access_scope=_ALL).archive_reviewed(
                    _NOTE,
                    expected_revision=entry.revision,
                    operation_id="archive",
                    reviewer_identity="ana",
                    reviewer_version="1",
                )
            elif state == "pruned":
                # The proposals to change it expire with it; this one is about the entry.
                assert await stores.knowledge.prune_expired(now=_EXPIRY, access_scope=_ALL) >= 1
            elif state == "half-erased":
                # What a call that was cut short leaves.
                await stores.knowledge.delete_entry(
                    _NOTE, expected_revision=entry.revision, hard=True
                )
            view = await _view(stores)
            await erase_knowledge_entry(
                stores.knowledge,
                _NOTE,
                expected_revision=view["revision"],
                expected_sha256=view["sha256"],
                notices=stores.notices,
                work_contexts=stores.work_contexts,
                access_scope=_ALL,
                every_status=True,
            )
            return view, await _view(stores), await stores.holders()
        finally:
            await stores.close()

    view, after, holders = asyncio.run(scenario())
    gone = state in ("pruned", "half-erased")
    removes, leaves = view["removes"], view["leaves"]
    assert view["erased"] is gone and removes["flags"] == 1
    assert (removes["activation_receipts"] > 0) is (state != "half-erased")
    deliveries = after["removes"].pop("recall_deliveries")
    assert removes["recall_deliveries"]["waiting"] == 1 and not any(deliveries.values())
    assert after["erased"] and not any(after["removes"].values())
    readers = {"read-it", "rechecked-it", "merged-it", "fork-of-reader", "fork-of-fork"}
    assert set(leaves["reader_sessions"]) == readers | (set() if gone else {"fork-of-writer"})
    assert leaves["source_sessions"] == (None if gone else sorted(_SOURCES))
    assert leaves["linked_entries"] == (None if gone else ["linked-to-it"])
    assert leaves["derived_entries"] == ["cites-it", "word-replacement"]
    assert leaves["maintenance_proposals"] == ["word-proposal"]
    # A kept edit, one that waits and a retirement. A prune took them too, and the receipt of
    # the one that was kept repeats it.
    assert len(leaves["change_entries"]) == (1 if state == "pruned" else 3)

    named = {
        one
        for name, ids in leaves.items()
        if isinstance(ids, list) and name != "replaced_entries"
        for one in ids
    }
    if gone:
        # These went with the entry, and the preview says that it can't name them.
        named |= {*_SOURCES, "fork-of-writer", "linked-to-it"}
    unnamed = {
        (where, owner)
        for where, owners in holders.items()
        for owner in owners
        if not named & set(owner.split("|"))
    }
    # The word is in this one's transcript because the test put it there: it was never shown
    # the entry, so naming it would be wrong.
    unnamed = {(where, owner) for where, owner in unnamed if "was-refused-it" not in owner}
    # A flag about another entry can't be known, which the preview says too.
    assert len(unnamed) == 1 and "cites-it" in next(iter(unnamed))[1], unnamed
    # The search looks where it should: each kind of place was there to be found.
    held = "|".join(owner for owners in holders.values() for owner in owners)
    assert all(one in held for one in named), sorted(one for one in named if one not in held)


@pytest.mark.parametrize("gone_first", [False, True])
def test_another_entry_under_the_same_id_stays(stores, gone_first) -> None:
    """The preview's digest is compared where the entry is deleted, so a repeated erasure
    leaves an entry that was created under the id since."""

    from cayu.knowledge.records import KnowledgeRevisionConflict

    async def scenario() -> None:
        await stores.open()
        try:
            await stores.knowledge.create_entry(*_entry(_NOTE))
            if gone_first:
                await stores.knowledge.delete_entry(_NOTE, expected_revision=1, hard=True)
            view = await _view(stores)
            assert view["sha256"].startswith("gone-") is gone_first

            async def erase() -> Any:
                return await erase_knowledge_entry(
                    stores.knowledge,
                    _NOTE,
                    expected_revision=view["revision"],
                    expected_sha256=view["sha256"],
                    notices=stores.notices,
                )

            assert (await erase()).entry_erased is not gone_first
            assert not (await erase()).entry_erased
            another = KnowledgeEntry(id=_NOTE, text="Something else.", namespace=_SPACE)
            await stores.knowledge.create_entry(another)
            with pytest.raises(KnowledgeRevisionConflict) as refused:
                await erase()
            assert refused.value.recreated
            assert (await stores.knowledge.get_entry(_NOTE)).text == "Something else."
        finally:
            await stores.close()

    asyncio.run(scenario())
