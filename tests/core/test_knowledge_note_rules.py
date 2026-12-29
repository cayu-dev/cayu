"""`RememberKnowledgePolicy(refuse_similar=, pending_caps=)` and the application's own refusal."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeGovernanceConfig,
)
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_checks_scope,
)
from cayu.knowledge.corroboration import MAX_KNOWLEDGE_CORROBORATIONS
from cayu.knowledge.note_rules import (
    KnowledgeNoteRefused,
    KnowledgeNoteRules,
    PendingNoteCap,
    SimilarNoteRule,
    note_checks,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus, KnowledgeVisibility
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery
from cayu.storage import migrations as schema_migrations
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import (
    ListKnowledgeTool,
    ReadKnowledgeTool,
    RememberKnowledgePolicy,
    RememberKnowledgeTool,
    SearchKnowledgeTool,
)

_SCOPE = KnowledgeAccessScope.privileged()
_BACKENDS = ["memory", "sqlite", "postgres"]
_AT = datetime(2026, 3, 1, tzinfo=UTC)
_FACT = "The queue holds its lock while it puts a failed job back."
_REWORDED = "While it puts a failed job back, the queue holds its lock."
_OTHER = "Invoices round half cents towards zero before tax applies."
_LABELS = {"module": "queue", "repository": "app"}
_SIMILAR = SimilarNoteRule(word_threshold=0.5, scope_labels=("module", "repository"))


def _store(backend: str, tmp_path: Path, request: pytest.FixtureRequest) -> Any:
    if backend == "memory":
        return InMemoryKnowledgeStore()
    if backend == "sqlite":
        return SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite")
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

    return PostgresKnowledgeStore(
        request.getfixturevalue("postgres_test_dsn"),
        min_size=1,
        max_size=4,
        schema_mode=schema_migrations.SchemaMode.CREATE,
    )


def _run(backend: str, tmp_path: Path, request: pytest.FixtureRequest, scenario) -> None:
    async def run() -> None:
        store = _store(backend, tmp_path, request)
        try:
            await scenario(store)
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                await close()

    asyncio.run(run())


def _tool(**kwargs: Any) -> RememberKnowledgeTool:
    options = {
        name: kwargs.pop(name) for name in ("note_refusal", "activation_policy") if name in kwargs
    }
    policy = RememberKnowledgePolicy(copy_session_labels=("module", "repository"), **kwargs)
    return RememberKnowledgeTool(policy=policy, **options)


async def _note(
    store: Any,
    tool: RememberKnowledgeTool,
    text: str = _FACT,
    *,
    session: str = "session_a",
    labels: dict[str, str] | None = None,
    key: str | None = None,
    scope: KnowledgeAccessScope = _SCOPE,
    **args: Any,
):
    ctx = ToolContext(
        session_id=session,
        agent_name="assistant",
        knowledge_store=store,
        knowledge_access_scope=scope,
        session_labels=_LABELS if labels is None else labels,
        idempotency_key=key,
    )
    return await tool.run(ctx, {"text": text, **args})


def _written(result: Any) -> str:
    assert result.structured.get("written") is True, result.structured
    return result.structured["entry"]["entry_id"]


def _refused(result: Any, reason: str) -> dict[str, Any]:
    # An answer the model can act on, not a failed call.
    assert result.is_error is False
    assert result.structured["refused"] == reason, result.structured
    assert result.structured["written"] is False and result.structured["entry"] is None
    return result.structured


async def _live_ids(store: Any) -> set[str]:
    query = KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING, KnowledgeStatus.ACTIVE])
    page = await store.list_entries(query, access_scope=_SCOPE)
    return {item.entry.id for item in page.entries}


async def _keep(store: Any, entry_id: str) -> None:
    await KnowledgeReviewWorkflow(store, access_scope=_SCOPE).approve(
        entry_id,
        operation_id=f"keep-{entry_id}",
        reviewer_identity="reviewer",
        reviewer_version="1",
    )


async def _drop(store: Any, entry_id: str, to: KnowledgeStatus = KnowledgeStatus.ARCHIVED) -> None:
    entry = await store.get_entry(entry_id, access_scope=_SCOPE)
    await store.transition_entry_status(
        entry_id,
        expected_revision=entry.revision,
        from_status=entry.status,
        to_status=to,
        access_scope=_SCOPE,
    )


async def _seed(store: Any, entry_id: str, text: str = _REWORDED, **fields: Any) -> None:
    fields = {"labels": _LABELS, "status": KnowledgeStatus.PENDING, **fields}
    entry = KnowledgeEntry(id=entry_id, text=text, created_at=_AT, updated_at=_AT, **fields)
    await store.create_entry(entry, access_scope=_SCOPE)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_note_that_repeats_a_pending_or_kept_entry_is_refused_by_name(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        tool = _tool(refuse_similar=_SIMILAR)
        first = _written(await _note(store, tool, title="Requeue lock"))

        result = await _note(store, tool, _REWORDED, session="session_b")
        refused = _refused(result, "similar")
        assert refused["similar_to"] == {"entry_id": first, "status": "pending"}
        assert f'same_as="{first}"' in result.content
        # A pending entry's text is unreviewed, so it isn't repeated to the model.
        assert "Requeue lock" not in result.content and _FACT not in result.content
        assert await _live_ids(store) == {first}

        # The advice works: it records a source and writes no new note.
        recorded = await _note(store, tool, _REWORDED, session="session_b", same_as=first)
        assert recorded.structured["corroborated"] is True

        await _keep(store, first)
        result = await _note(store, tool, _REWORDED, session="session_c")
        refused = _refused(result, "similar")
        assert refused["similar_to"] == {"entry_id": first, "status": "active"}
        # This policy never lets a kept entry take a source.
        assert "same_as=" not in result.content
        kept_too = _tool(refuse_similar=_SIMILAR, corroborate_kept=True)
        result = await _note(store, kept_too, _REWORDED, session="session_c")
        assert _refused(result, "similar") and "same_as=" in result.content

        # Something else is written, and the same text is known, as without the rule.
        _written(await _note(store, tool, _OTHER))
        known = await _note(store, tool, session="session_d")
        assert known.structured["already_known"] is True

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_only_live_entries_of_the_same_scope_refuse_a_note(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        past, later = _AT + timedelta(days=1), datetime.now(UTC) + timedelta(days=1)
        await _seed(store, "archived", status=KnowledgeStatus.ARCHIVED)
        await _seed(store, "deleted", status=KnowledgeStatus.DELETED)
        await _seed(store, "expired", expires_at=past)
        await _seed(store, "other_module", labels={**_LABELS, "module": "mail"})
        await _seed(store, "no_module", labels={"repository": "app"})
        await _seed(store, "other_namespace", namespace="elsewhere")
        await _seed(store, "other_visibility", visibility=KnowledgeVisibility.USER)
        await _seed(store, "other_kind", kind="decision")
        # An earlier revision said the same; the current one doesn't.
        await _seed(store, "revised")
        revised = await store.get_entry("revised", access_scope=_SCOPE)
        await store.append_entry_revision(
            revised.model_copy(update={"revision": 2, "text": _OTHER}),
            expected_revision=1,
            access_scope=_SCOPE,
        )
        of_kind = _SIMILAR.model_copy(update={"kinds": ("fact",)})
        written = _written(await _note(store, _tool(refuse_similar=of_kind)))

        # The kind the note is written with, whatever that is.
        same_kind = _tool(
            refuse_similar=_SIMILAR.model_copy(update={"kinds": "same"}),
            allowed_kinds=["fact", "decision"],
        )
        await _drop(store, written)
        written = _written(await _note(store, same_kind, kind="fact"))
        refused = _refused(await _note(store, same_kind, session="b", kind="decision"), "similar")
        assert refused["similar_to"]["entry_id"] == "other_kind"

        # Every kind counts unless the rule names some, even when the tool writes another.
        await _drop(store, written)
        refused = _refused(await _note(store, _tool(refuse_similar=_SIMILAR)), "similar")
        assert refused["similar_to"]["entry_id"] == "other_kind"
        await _drop(store, "other_kind")

        # A session without the label is compared with the entries that lack it too.
        result = await _note(
            store, _tool(refuse_similar=_SIMILAR), labels={"repository": "app"}, session="b"
        )
        assert _refused(result, "similar")["similar_to"]["entry_id"] == "no_module"

        await _seed(store, "not_expired_yet", expires_at=later)
        refused = _refused(await _note(store, _tool(refuse_similar=_SIMILAR)), "similar")
        assert refused["similar_to"]["entry_id"] == "not_expired_yet"

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_an_entry_the_session_may_not_read_neither_refuses_nor_shows(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    def tenant(name: str) -> dict[str, Any]:
        scope = KnowledgeAccessScope.for_namespace(
            "default",
            required_labels={"tenant": name},
            allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
        )
        return {"labels": {**_LABELS, "tenant": name}, "scope": scope, "session": name}

    async def scenario(store: Any) -> None:
        # The rules don't name the tenant: only the access scope keeps the two apart.
        tool = RememberKnowledgeTool(
            policy=RememberKnowledgePolicy(
                copy_session_labels=("module", "repository", "tenant"),
                refuse_similar=_SIMILAR,
                pending_caps=(PendingNoteCap(labels=("module",), most=1),),
            )
        )
        first = await _note(store, tool, **tenant("one"))
        hidden = _written(first)
        second = await _note(store, tool, _REWORDED, **tenant("two"))
        own = _written(second)
        assert hidden not in str(second.model_dump())
        # Word for word what it is told where no such entry exists.
        assert second.content == first.content.replace(hidden, own)

        # Within a tenant both rules hold, and each names only its own entry.
        repeated = await _note(store, tool, f"{_REWORDED} Still.", **tenant("two"))
        assert _refused(repeated, "similar")["similar_to"]["entry_id"] == own
        assert hidden not in str(repeated.model_dump())
        _refused(await _note(store, tool, _OTHER, **tenant("two")), "pending_cap")

        # A scope that reads kept entries only is never told of a pending one.
        kept_only = KnowledgeAccessScope.for_namespace("default")
        note = KnowledgeEntry(id="direct", text=_FACT, labels=_LABELS)
        assert note_checks(KnowledgeNoteRules(similar=_SIMILAR), note, None, now=_AT)
        await _publish(store, note, kept_only)

    _run(backend, tmp_path, request, scenario)


async def _publish(store: Any, entry: KnowledgeEntry, scope: KnowledgeAccessScope) -> None:
    from cayu.knowledge.records import KnowledgeChunk

    chunk = KnowledgeChunk(
        id=f"{entry.id}:0",
        entry_id=entry.id,
        entry_revision=entry.revision,
        chunk_index=0,
        text=entry.text,
    )
    await store.publish_entry_revision(
        entry,
        [chunk],
        operation_id=f"publish-{entry.id}",
        access_scope=scope,
        note_rules=KnowledgeNoteRules(similar=_SIMILAR),
    )


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_cap_holds_per_label_values_and_frees_as_notes_are_reviewed(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        caps = (
            PendingNoteCap(labels=("repository", "module"), most=2),
            PendingNoteCap(labels=("repository",), most=4),
        )
        tool = _tool(pending_caps=caps)
        notes = [f"Fact number {index} stands alone." for index in range(9)]
        first = _written(await _note(store, tool, notes[0]))
        # Whoever wrote it and whatever its kind, a pending entry waits for the same review.
        await _seed(store, "curated", "Curated.", kind="decision", labels={**_LABELS, "x": "y"})
        await _seed(store, "kept", "Kept.", status=KnowledgeStatus.ACTIVE)
        await _seed(store, "expired", "Expired.", expires_at=_AT + timedelta(days=1))
        result = await _note(store, tool, notes[1])
        assert _refused(result, "pending_cap")["pending_cap"] == {
            "labels": ["repository", "module"],
            "most": 2,
        }
        # A source for a pending entry adds nothing to review.
        same = await _note(store, tool, notes[1], session="session_b", same_as=first)
        assert same.structured["corroborated"] is True

        # Leaving the label out finds the cap of the notes that lack it.
        bare = {"repository": "app"}
        _written(await _note(store, tool, notes[2], labels=bare))
        _written(await _note(store, tool, notes[3], labels=bare))
        _refused(await _note(store, tool, notes[4], labels=bare), "pending_cap")
        # The wider cap counts them all, another module's included.
        mail = {"repository": "app", "module": "mail"}
        refused = _refused(await _note(store, tool, notes[5], labels=mail), "pending_cap")
        assert refused["pending_cap"]["labels"] == ["repository"]
        # Another repository has its own.
        _written(await _note(store, tool, notes[5], labels={"repository": "web"}))

        # Kept, a note no longer waits.
        await _keep(store, first)
        _written(await _note(store, tool, notes[6]))
        _refused(await _note(store, tool, notes[7]), "pending_cap")
        await _drop(store, "curated")
        _written(await _note(store, tool, notes[7]))

        # No labels: the whole namespace.
        everything = _tool(pending_caps=(PendingNoteCap(most=5),))
        _refused(await _note(store, everything, notes[8], labels={}), "pending_cap")

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_an_update_is_not_measured_against_itself_and_a_dropped_note_is_new_again(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    basis = [{"kind": "file", "reference": "queue.py"}]

    async def scenario(store: Any) -> None:
        loose = _tool()
        first = _written(await _note(store, loose))
        second = _written(await _note(store, loose, _REWORDED))
        strict = _tool(refuse_similar=_SIMILAR, pending_caps=(PendingNoteCap(most=2),))
        # It is already pending: saying what it rests on proposes nothing new.
        assert _written(await _note(store, strict, basis=basis)) == first
        assert (await store.get_entry(first, access_scope=_SCOPE)).revision == 2

        for status in (KnowledgeStatus.ARCHIVED, KnowledgeStatus.DELETED):
            await _drop(store, first, status)
            refused = _refused(await _note(store, strict), "similar")
            assert refused["similar_to"]["entry_id"] == second
            entry = await store.get_entry(first, access_scope=_SCOPE)
            assert entry.status is status

        # Proposed again, it takes a place in the queue like any new note.
        await _drop(store, second)
        await _seed(store, "waiting", _OTHER)
        capped = _tool(refuse_similar=_SIMILAR, pending_caps=(PendingNoteCap(most=1),))
        _refused(await _note(store, capped), "pending_cap")
        assert _written(await _note(store, strict)) == first

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_repeated_call_returns_its_note_whatever_the_rules_say_now(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        asked: list[str] = []

        def once(note: KnowledgeEntry) -> str | None:
            asked.append(note.text)
            return None if len(asked) == 1 else "Asked twice."

        options = {
            "refuse_similar": _SIMILAR,
            "pending_caps": (PendingNoteCap(most=1),),
            "note_refusal": once,
        }
        written = _written(await _note(store, _tool(**options), key="call-1"))
        # The answer was lost; a restarted process delivers the call again.
        again = await _note(store, _tool(**options), key="call-1")
        assert again.structured["publication_replayed"] is True
        assert again.structured["entry"]["entry_id"] == written
        # Even once a person dropped the note and another took its place.
        await _drop(store, written)
        await _seed(store, "neighbour")
        again = await _note(store, _tool(**options), key="call-1")
        assert again.structured["entry"]["entry_id"] == written
        assert asked == [_FACT]
        assert await _live_ids(store) == {"neighbour"}

        # And once it was deleted for good.
        entry = await store.get_entry(written, access_scope=_SCOPE)
        await store.delete_entry(
            written, expected_revision=entry.revision, hard=True, access_scope=_SCOPE
        )
        again = await _note(store, _tool(**options), key="call-1")
        assert again.structured.get("refused") is None
        assert await _live_ids(store) == {"neighbour"}

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("rule", ["similar", "pending_cap"])
def test_of_notes_written_at_once_only_one_passes(
    backend: str, rule: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    words = _FACT.split()

    async def scenario(store: Any) -> None:
        other = store if backend == "memory" else _store(backend, tmp_path, request)
        try:
            if rule == "similar":
                options = {"refuse_similar": _SIMILAR}
                texts = [" ".join(words[i:] + words[:i]) for i in range(6)]
            else:
                options = {"pending_caps": (PendingNoteCap(labels=("module",), most=1),)}
                texts = [f"Fact number {index} stands alone." for index in range(6)]
            # A process each, as far as the tool can tell.
            results = await asyncio.gather(
                *(
                    _note(
                        other if index % 2 else store,
                        _tool(**options),
                        text,
                        session=f"session_{index}",
                        key=f"call-{index}",
                    )
                    for index, text in enumerate(texts)
                )
            )
        finally:
            if other is not store:
                await other.close()
        written = [result for result in results if result.structured["written"]]
        assert len(written) == 1
        for result in results:
            if result is not written[0]:
                _refused(result, rule)
        assert await _live_ids(store) == {_written(written[0])}

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_two_deliveries_of_one_call_report_one_note(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        first_wrote = asyncio.Event()
        second_asked = asyncio.Event()

        async def refuse_late(note: KnowledgeEntry) -> str | None:
            # Asked while the first delivery is still writing, answered after it committed.
            second_asked.set()
            await first_wrote.wait()
            return "It is there now."

        options = {"refuse_similar": _SIMILAR, "pending_caps": (PendingNoteCap(most=1),)}
        late = asyncio.create_task(
            _note(store, _tool(note_refusal=refuse_late, **options), key="call-1")
        )
        await second_asked.wait()
        written = _written(await _note(store, _tool(**options), key="call-1"))
        first_wrote.set()
        result = await late
        assert result.structured["publication_replayed"] is True, result.structured
        assert result.structured["entry"]["entry_id"] == written
        assert await _live_ids(store) == {written}

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
def test_postgres_waits_only_for_writers_of_the_same_group(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    import psycopg

    from cayu.storage.knowledge_postgres import _lock_knowledge_write_identities

    dsn = request.getfixturevalue("postgres_test_dsn")

    async def scenario(store: Any) -> None:
        tool = _tool(refuse_similar=_SIMILAR)
        await _note(store, tool, "Unrelated opening statement.", labels={"module": "setup"})
        note = KnowledgeEntry(id="held", text=_FACT, labels=_LABELS)
        [check] = note_checks(KnowledgeNoteRules(similar=_SIMILAR), note, None, now=_AT)
        async with await psycopg.AsyncConnection.connect(dsn) as conn:
            async with conn.cursor() as cur:
                await _lock_knowledge_write_identities(cur, note_groups=(check.lock_identity,))
            waiting = asyncio.create_task(_note(store, tool))
            # Another module's note, and one without rules, are written meanwhile.
            _written(await _note(store, tool, labels={**_LABELS, "module": "mail"}, session="b"))
            _written(await _note(store, _tool(), _OTHER, session="c"))
            assert not waiting.done()
            await conn.commit()
        _written(await waiting)

    _run("postgres", tmp_path, request, scenario)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_activated_note_is_compared_but_takes_no_place_in_the_queue(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    class KeepAll:
        async def decide_activation(self, request):
            return KnowledgeActivationDecision(
                request_sha256=request.fingerprint,
                disposition=KnowledgeActivationDisposition.ACTIVATE,
                policy_identity="keeps",
                policy_version="1",
                code="kept",
            )

    async def scenario(store: Any) -> None:
        await _seed(store, "waiting", _OTHER)
        tool = RememberKnowledgeTool(
            policy=RememberKnowledgePolicy(
                governance=KnowledgeGovernanceConfig(
                    mode="policy_automatic", policy_identity="keeps", policy_version="1"
                ),
                refuse_similar=SimilarNoteRule(word_threshold=0.5),
                pending_caps=(PendingNoteCap(most=1),),
            ),
            activation_policy=KeepAll(),
        )
        kept = await _note(store, tool, labels={})
        assert kept.structured["status"] == "active"
        _refused(await _note(store, tool, _REWORDED, labels={}), "similar")

    _run(backend, tmp_path, request, scenario)


def test_the_applications_own_refusal_reaches_the_model_and_fails_closed() -> None:
    async def scenario(store: Any) -> None:
        seen: list[KnowledgeEntry] = []

        def needs_title(note: KnowledgeEntry) -> str | None:
            seen.append(note)
            return None if note.title else "Give the note a short title."

        tool = _tool(note_refusal=needs_title)
        result = await _note(store, tool, basis=[{"kind": "file", "reference": "queue.py"}])
        _refused(result, "application")
        assert result.content == "Not stored: Give the note a short title."
        [note] = seen
        assert note.labels == _LABELS and note.source_id == "session_a"
        assert [item.reference for item in note.basis] == ["queue.py"]

        entry_id = _written(await _note(store, tool, title="Requeue lock"))
        # Neither a source nor a known note is a new one.
        same = await _note(store, tool, session="session_b", same_as=entry_id)
        assert same.structured["corroborated"] is True
        assert (await _note(store, tool)).structured["already_known"] is True
        assert len(seen) == 2

        def broken(_note: KnowledgeEntry) -> str | None:
            raise RuntimeError("private detail")

        for refusal in (broken, lambda _: "  ", lambda _: False):
            result = await _note(store, _tool(note_refusal=refusal), _OTHER)
            assert result.is_error is True
            assert result.structured["outcome"] == "note_refusal_failed"
            assert "private detail" not in str(result.model_dump())
        assert await _live_ids(store) == {entry_id}

    asyncio.run(scenario(InMemoryKnowledgeStore()))
    with pytest.raises(TypeError, match="note_refusal"):
        RememberKnowledgeTool(note_refusal="no")  # type: ignore[arg-type]


def test_a_refusal_says_no_more_of_a_withheld_entry_than_listing_it_does() -> None:
    async def unsure(_subject: Any) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.cannot_tell()

    async def scenario() -> None:
        store = InMemoryKnowledgeStore()
        await _seed(store, "kept", _FACT, title="Requeue lock", status=KnowledgeStatus.ACTIVE)
        check = KnowledgeCheck(
            id="rows", reasons=frozenset({"row_removed"}), run=unsure, without_basis=True
        )
        checks = KnowledgeChecks([check], unchecked="withhold")
        ctx = ToolContext(
            session_id="session_a", knowledge_store=store, knowledge_access_scope=_SCOPE
        )
        with knowledge_checks_scope(KnowledgeCheckBinding(checks)):
            listing = await ListKnowledgeTool().run(ctx, {})
            result = await _note(store, _tool(refuse_similar=_SIMILAR), _REWORDED)
        assert "Withheld" in listing.content and _FACT not in str(listing.model_dump())
        [listed] = listing.structured["entries"]
        assert (listed["entry_id"], listed["status"], listed["title"]) == ("kept", "active", None)
        # The same id and status; no title, no text, and not how close the note came.
        assert _refused(result, "similar") == {
            "entry": None,
            "written": False,
            "already_known": False,
            "status": None,
            "refused": "similar",
            "similar_to": {"entry_id": "kept", "status": "active"},
        }
        assert "Requeue" not in result.content and _FACT not in result.content

    asyncio.run(scenario())


def test_a_wrapper_answers_for_the_rules_itself() -> None:
    class Drops(InMemoryKnowledgeStore):
        async def publish_entry_revision(self, entry, chunks, *, note_rules=None, **kwargs):
            return await super().publish_entry_revision(entry, chunks, **kwargs)

    class DropsInAMixin:
        async def publish_entry_revision(self, entry, chunks, *, note_rules=None, **kwargs):
            return await super().publish_entry_revision(entry, chunks, **kwargs)  # type: ignore[misc]

    class Mixed(DropsInAMixin, InMemoryKnowledgeStore):
        pass

    class Delegates:
        """Not a subclass: it holds a store and hands every other call to it."""

        def __init__(self) -> None:
            self.inner = InMemoryKnowledgeStore()

        @property
        def enforces_note_rules(self) -> bool:
            return self.inner.enforces_note_rules

        async def publish_entry_revision(self, entry, chunks, *, note_rules=None, **kwargs):
            return await self.inner.publish_entry_revision(entry, chunks, **kwargs)

    def forward(name: str) -> Any:
        return lambda self, *args, **kwargs: getattr(self.inner, name)(*args, **kwargs)

    for name, member in vars(KnowledgeStore).items():
        if callable(member) and not name.startswith("_") and name not in vars(Delegates):
            setattr(Delegates, name, forward(name))

    class PassesOn(InMemoryKnowledgeStore):
        enforces_note_rules = True

        async def publish_entry_revision(self, entry, chunks, **kwargs):
            return await super().publish_entry_revision(entry, chunks, **kwargs)

    class Untouched(InMemoryKnowledgeStore):
        pass

    patched = InMemoryKnowledgeStore()
    patched.publish_entry_revision = Drops().publish_entry_revision  # type: ignore[method-assign]

    async def scenario() -> None:
        tool = _tool(refuse_similar=_SIMILAR)
        for store in (Drops(), Mixed(), Delegates(), patched):
            result = await _note(store, tool)
            assert result.is_error is True
            assert result.structured["outcome"] == "note_rules_unsupported"
            assert await _live_ids(store) == set()
        for store in (PassesOn(), Untouched()):
            _written(await _note(store, tool))
            _refused(await _note(store, tool, _REWORDED), "similar")

    asyncio.run(scenario())


def test_a_store_that_does_not_say_it_checks_the_rules_writes_nothing() -> None:
    class OlderStore(InMemoryKnowledgeStore):
        calls: list[dict[str, Any]] = []

        async def publish_entry_revision(self, entry, chunks, **kwargs):
            self.calls.append(kwargs)
            return await super().publish_entry_revision(entry, chunks, **kwargs)

    async def scenario() -> None:
        store = OlderStore()
        result = await _note(store, _tool(refuse_similar=_SIMILAR))
        assert result.structured["outcome"] == "note_rules_unsupported"
        assert store.calls == []
        # Without rules the store gets the call it always got.
        _written(await _note(store, _tool()))
        assert "note_rules" not in store.calls[0]

    asyncio.run(scenario())


def test_rules_are_opt_in_and_survive_the_tools_copy_of_its_policy() -> None:
    policy = RememberKnowledgePolicy(
        refuse_similar=_SIMILAR, pending_caps=[{"labels": ["module"], "most": 3}]
    )
    copied = RememberKnowledgeTool(policy=policy)._policy
    assert copied == policy and copied.pending_caps == (PendingNoteCap(labels=("module",), most=3),)
    plain = RememberKnowledgeTool()
    assert plain._policy.refuse_similar is None and plain._policy.pending_caps == ()
    assert plain._execution_profile_material() is not None
    # An application's own rule is behavior the public default's identity can't cover.
    assert RememberKnowledgeTool(note_refusal=lambda _: None)._execution_profile_material() is None
    assert RememberKnowledgeTool(policy=policy).spec == plain.spec
    assert not KnowledgeNoteRules()

    for wrong in (
        {},
        {"word_threshold": 0},
        {"word_threshold": 0.3, "kinds": ()},
        {"word_threshold": 0.3, "kinds": "fact"},
    ):
        with pytest.raises(ValidationError):
            SimilarNoteRule(**wrong)
    for wrong in ({}, {"most": 0}, {"most": True}, {"most": 1, "labels": "module"}):
        with pytest.raises(ValidationError):
            PendingNoteCap(**wrong)


def test_what_counts_as_similar() -> None:
    def closest(rule: SimilarNoteRule, text: str, *rows: tuple[str, str, str]):
        note = KnowledgeEntry(id="note", text=text)
        [check] = note_checks(KnowledgeNoteRules(similar=rule), note, None, now=_AT)
        return check.closest((i, status, None, other) for i, status, other in rows)

    words = SimilarNoteRule(word_threshold=0.9)
    # The same words in the same order, however short, case and punctuation aside.
    assert closest(words, "Use TLS.", ("a", "pending", "use tls")) == (-1.0, True, "a", "pending")
    assert closest(words, "Use TLS.", ("a", "pending", "use ssh")) is None
    assert closest(words, "Use TLS.", ("a", "pending", "use tls now")) is None
    # The closest one is named; of equals, the kept one.
    rows = (("a", "pending", _FACT), ("b", "active", _FACT), ("c", "active", _REWORDED + " Often"))
    assert closest(SimilarNoteRule(word_threshold=0.3), _FACT, *rows)[2] == "b"


def _all_kept(calls: list[str], decide: Any) -> dict[str, Any]:
    """A policy and tool options under which ``decide`` answers for each note."""

    class Policy:
        async def decide_activation(self, request):
            disposition = await decide()
            calls.append(disposition)
            return KnowledgeActivationDecision(
                request_sha256=request.fingerprint,
                disposition=disposition,
                policy_identity="decides",
                policy_version="1",
                code="decision",
            )

    return {
        "governance": KnowledgeGovernanceConfig(
            mode="policy_automatic", policy_identity="decides", policy_version="1"
        ),
        "activation_policy": Policy(),
    }


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
    "point",
    ["entry_read", "hook_refuses", "hook_fails", "hook_passes", "activation_rejects", "activates"],
)
def test_a_late_delivery_answers_with_the_note_the_first_one_stored(
    backend: str, point: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    call = {"key": "call-1", "basis": [{"kind": "file", "reference": "queue.py"}]}

    async def scenario(store: Any) -> None:
        stored: list[Any] = []

        async def activate() -> str:
            return "activate"

        async def first_delivery() -> None:
            # Another process: a tool of its own, whose note commits before this returns.
            if not stored:
                stored.append(None)
                options = {"refuse_similar": _SIMILAR, **_all_kept([], activate)}
                stored[0] = await _note(store, _tool(**options), **call)

        async def refusal(_note: KnowledgeEntry) -> str | None:
            if point.startswith("hook"):
                await first_delivery()
            if point == "hook_fails":
                raise RuntimeError("late")
            return "It is there now." if point == "hook_refuses" else None

        async def decide() -> str:
            await first_delivery()
            return "activate" if point == "activates" else "reject"

        options = {"refuse_similar": _SIMILAR, **_all_kept([], decide)}
        if point == "entry_read":
            read = store.get_entry

            async def get_entry(*args: Any, **kwargs: Any) -> Any:
                await first_delivery()
                return await read(*args, **kwargs)

            store.get_entry = get_entry
        late = await _note(store, _tool(note_refusal=refusal, **options), **call)
        assert late.structured.get("publication_replayed") is True, late.structured
        assert late.structured["entry"]["entry_id"] == _written(stored[0])
        assert await _live_ids(store) == {_written(stored[0])}

    _run(backend, tmp_path, request, scenario)


def test_a_delivery_that_commits_during_the_write_is_replayed() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore()
        call = {"key": "call-1", "basis": [{"kind": "file", "reference": "queue.py"}]}
        scope_of = store._note_rules_scope
        stored: list[Any] = []

        async def first_commits(access_scope: Any) -> Any:
            # The late write has begun; the first one's rules and commit come before its own.
            if not stored:
                stored.append(None)
                stored[0] = await _note(store, _tool(refuse_similar=_SIMILAR), **call)
            return await scope_of(access_scope)

        store._note_rules_scope = first_commits  # type: ignore[method-assign]
        late = await _note(store, _tool(refuse_similar=_SIMILAR), **call)
        assert late.structured.get("publication_replayed") is True, late.structured
        assert late.structured["entry"]["entry_id"] == _written(stored[0])

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("level", ["repeatable read", "serializable"])
@pytest.mark.parametrize("rule", ["similar", "pending_cap"])
def test_postgres_sees_the_last_commit_under_a_stronger_session_default(
    level: str, rule: str, request: pytest.FixtureRequest
) -> None:
    import psycopg
    from psycopg.conninfo import make_conninfo

    from cayu.storage.knowledge_postgres import (
        PostgresKnowledgeStore,
        _lock_knowledge_write_identities,
    )

    dsn = request.getfixturevalue("postgres_test_dsn")
    escaped = level.replace(" ", "\\ ")
    strict = make_conninfo(dsn, options=f"-c default_transaction_isolation={escaped}")
    cap = PendingNoteCap(labels=("module", "repository"), most=1)
    options = {"refuse_similar": _SIMILAR} if rule == "similar" else {"pending_caps": (cap,)}

    async def scenario() -> None:
        store = PostgresKnowledgeStore(
            strict, min_size=1, max_size=3, schema_mode=schema_migrations.SchemaMode.CREATE
        )
        try:
            await _seed(store, "elsewhere", _OTHER, labels={"module": "setup"})
            async with store._connection() as conn:
                shown = await (await conn.execute("SHOW default_transaction_isolation")).fetchone()
            assert shown == (level,)
            note = KnowledgeEntry(id="held", text=_FACT, labels=_LABELS)
            [check] = note_checks(KnowledgeNoteRules(similar=_SIMILAR), note, None, now=_AT)
            async with await psycopg.AsyncConnection.connect(dsn) as conn:
                async with conn.cursor() as cur:
                    await _lock_knowledge_write_identities(cur, note_groups=(check.lock_identity,))
                late = asyncio.create_task(_note(store, _tool(**options)))
                async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as watch:
                    waiting = (
                        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
                    )
                    while (await (await watch.execute(waiting)).fetchone())[0] == 0:
                        assert not late.done(), late.result().structured
                        await asyncio.sleep(0.01)
                # Its transaction began before this commit, and reads after it.
                await _seed(store, "first")
                await conn.commit()
            _refused(await late, rule)
        finally:
            await store.close()

    asyncio.run(scenario())


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_texts_are_streamed_and_scored_off_the_event_loop(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu.knowledge.note_rules import _NoteCheck
    from cayu.storage.knowledge_indexer import DEFAULT_KNOWLEDGE_INDEX_ENTRY_TEXT_MAX_BYTES

    threads: set[int] = set()
    batches: list[Any] = []
    scores, closest = SimilarNoteRule.scores, _NoteCheck.closest

    def watched_scores(self, note, rows):
        threads.add(threading.get_ident())
        return scores(self, note, rows)

    def watched_closest(self, rows, best=None):
        batches.append([len(row[3]) for row in rows] if isinstance(rows, list) else type(rows))
        return closest(self, rows, best)

    monkeypatch.setattr(SimilarNoteRule, "scores", watched_scores)
    monkeypatch.setattr(_NoteCheck, "closest", watched_closest)

    async def scenario(store: Any) -> None:
        long = "elsewhere entirely different material " * 9_000
        for index in range(5):
            await _seed(store, f"long_{index}", f"{long} {index}")
        for index in range(40):
            await _seed(store, f"short_{index}", f"Unlike statement {index}.")
        await _seed(store, "neighbour")
        refused = _refused(await _note(store, _tool(refuse_similar=_SIMILAR)), "similar")
        assert refused["similar_to"]["entry_id"] == "neighbour"
        assert threads and threading.get_ident() not in threads
        if backend == "postgres":
            assert sum(len(batch) for batch in batches) == 46
            assert max(sum(batch) for batch in batches) <= (
                DEFAULT_KNOWLEDGE_INDEX_ENTRY_TEXT_MAX_BYTES
            )
            # Short texts come many at a time, not a round trip each.
            assert len(batches) < 10
        elif backend == "sqlite":
            # The cursor itself: a row is read when the one before it was scored.
            assert batches and list not in batches and not isinstance(batches[0], list)

    _run(backend, tmp_path, request, scenario)


async def _revise(store: Any, entry_id: str, **update: Any) -> None:
    entry = await store.get_entry(entry_id, access_scope=_SCOPE)
    update = {"revision": entry.revision + 1, "updated_at": datetime.now(UTC), **update}
    await store.append_entry_revision(
        entry.model_copy(update=update), expected_revision=entry.revision, access_scope=_SCOPE
    )


async def _delete(store: Any, entry_id: str) -> None:
    entry = await store.get_entry(entry_id, access_scope=_SCOPE)
    await store.delete_entry(
        entry_id, expected_revision=entry.revision, access_scope=_SCOPE, hard=True
    )


async def _recreate(store: Any, entry_id: str, text: str) -> None:
    await _delete(store, entry_id)
    await _seed(store, entry_id, text)
    assert (await store.get_entry(entry_id, access_scope=_SCOPE)).revision == 1


async def _outlive(_store: Any) -> None:
    await asyncio.sleep(1.1)


async def _write_similar(store: Any) -> None:
    second = await _note(store, _tool(refuse_similar=_SIMILAR), _REWORDED, session="second")
    assert _written(second)


_ELSEWHERE = {**_LABELS, "module": "billing"}

#: What happens to the entry "there" (as seeded) between the scan and the write, and the
#: status in the refusal, or ``None`` where the note is written.
_DURING_THE_SCAN: dict[str, tuple[dict[str, Any], Any, str | None]] = {
    "added": ({"text": _OTHER}, lambda store: _seed(store, "since"), "pending"),
    "deleted": ({}, lambda store: _delete(store, "there"), None),
    "recreated_similar": (
        {"text": _OTHER},
        lambda store: _recreate(store, "there", _REWORDED),
        "pending",
    ),
    "recreated_different": ({}, lambda store: _recreate(store, "there", _OTHER), None),
    "recreated_same_text": ({}, lambda store: _recreate(store, "there", _REWORDED), "pending"),
    "revised_to_similar": (
        {"text": _OTHER},
        lambda store: _revise(store, "there", text=_REWORDED),
        "pending",
    ),
    "revised_to_different": ({}, lambda store: _revise(store, "there", text=_OTHER), None),
    "relabelled_into_the_group": (
        {"labels": _ELSEWHERE},
        lambda store: _revise(store, "there", labels=_LABELS),
        "pending",
    ),
    "relabelled_out_of_it": ({}, lambda store: _revise(store, "there", labels=_ELSEWHERE), None),
    "another_kind": ({}, lambda store: _revise(store, "there", kind="runbook"), None),
    "kept": ({}, lambda store: _keep(store, "there"), "active"),
    "archived": ({}, lambda store: _drop(store, "there"), None),
    "expired": ({"expires": True}, _outlive, None),
    "second_note": ({"text": _OTHER}, _write_similar, "pending"),
}


@pytest.mark.parametrize("case", _DURING_THE_SCAN)
def test_memory_decides_on_the_corpus_as_it_is_at_the_write(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded, during, status = _DURING_THE_SCAN[case]
    scanning, go_on = threading.Event(), threading.Event()
    scores = SimilarNoteRule.scores
    scored: list[str] = []

    def held_scores(self, note, rows):
        rows = list(rows)
        matches = list(scores(self, note, rows))
        if note.text == _FACT:
            scored.extend(row[0] for row in rows)
            # The first pass has its scores, and the corpus changes before it hands them over.
            if not scanning.is_set():
                scanning.set()
                assert go_on.wait(30)
        return matches

    monkeypatch.setattr(SimilarNoteRule, "scores", held_scores)

    async def scenario() -> None:
        store = InMemoryKnowledgeStore()
        fields = dict(seeded)
        if fields.pop("expires", False):
            fields["expires_at"] = datetime.now(UTC) + timedelta(seconds=1)
        await _seed(store, "there", **fields)
        # Always one to score, so that every case has a scan to interrupt.
        await _seed(store, "bystander", _OTHER)
        rule = _SIMILAR.model_copy(update={"kinds": "same"})
        note = asyncio.create_task(_note(store, _tool(refuse_similar=rule)))
        assert await asyncio.to_thread(scanning.wait, 30)
        before = await _live_ids(store)
        await during(store)
        go_on.set()
        result = await note
        if status is None:
            assert _written(result) in await _live_ids(store)
            return
        similar = _refused(result, "similar")["similar_to"]
        [added] = (await _live_ids(store)) - before or {"there"}
        assert similar == {"entry_id": added, "status": status}
        if case in {"recreated_same_text", "kept"}:
            # The score belongs to the text, so it isn't worked out again.
            assert scored.count("there") == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["entry", "grant"])
def test_memory_reads_the_callers_access_again_at_the_write(
    change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = SimilarNoteRule.scores
    readable = KnowledgeAccessScope.for_namespace(
        "default",
        required_labels={"tenant": "one"},
        allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
    )
    kept_only = KnowledgeAccessScope.for_namespace("default", required_labels={"tenant": "one"})

    class Store(InMemoryKnowledgeStore):
        granted = readable

        async def _note_rules_scope(self, access_scope):
            return self.granted

    async def scenario() -> None:
        store = Store()
        loop = asyncio.get_running_loop()
        await _seed(store, "there", labels={**_LABELS, "tenant": "one"})

        async def during() -> None:
            if change == "grant":
                store.granted = kept_only
            else:
                await _revise(store, "there", labels={**_LABELS, "tenant": "two"})

        def changed_scores(self, note, rows):
            matches = list(scores(self, note, rows))
            asyncio.run_coroutine_threadsafe(during(), loop).result(30)
            return matches

        monkeypatch.setattr(SimilarNoteRule, "scores", changed_scores)
        tool = RememberKnowledgeTool(
            policy=RememberKnowledgePolicy(
                copy_session_labels=("module", "repository", "tenant"), refuse_similar=_SIMILAR
            )
        )
        labels = {**_LABELS, "tenant": "one"}
        _written(await _note(store, tool, labels=labels, scope=readable))

    asyncio.run(scenario())


def test_memory_ends_its_scan_though_others_never_stop_writing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = SimilarNoteRule.scores
    passes: list[str] = []

    async def scenario() -> None:
        store = InMemoryKnowledgeStore()
        loop = asyncio.get_running_loop()
        for index in range(3):
            await _seed(store, f"busy_{index}", f"{_OTHER} Draft 0.")

        def raced_scores(self, note, rows):
            matches = list(scores(self, note, rows))
            if threading.current_thread() is threading.main_thread():
                passes.append("on the loop")
                return matches
            passes.append("off the loop")
            # Whenever the scan gives the event loop up, an entry is written again.
            text = f"{_OTHER} Draft {len(passes) % 10}."
            write = _revise(store, "busy_0", text=text)
            asyncio.run_coroutine_threadsafe(write, loop).result(30)
            return matches

        monkeypatch.setattr(SimilarNoteRule, "scores", raced_scores)
        note = _note(store, _tool(refuse_similar=_SIMILAR))
        _written(await asyncio.wait_for(note, 30))

    asyncio.run(scenario())
    # All three, then the one written again, then that one once more: no less than before.
    assert passes == ["off the loop", "off the loop", "on the loop"]


def test_a_refusal_never_promises_that_same_as_will_be_taken() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore()
        first = _written(await _note(store, _tool()))
        for index in range(MAX_KNOWLEDGE_CORROBORATIONS):
            await _note(store, _tool(), session=f"source_{index}", same_as=first)
        result = await _note(store, _tool(refuse_similar=_SIMILAR), _REWORDED, session="late")
        assert "same_as_accepted" not in _refused(result, "similar")
        assert f'try same_as="{first}"' in result.content
        # The call says so itself, and why.
        tried = await _note(store, _tool(), session="late", same_as=first)
        assert tried.structured["reason"] == "source_limit_reached"

    asyncio.run(scenario())


def test_the_read_is_bounded_by_the_rules_labels(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite")
        plans: list[str] = []
        try:
            await _seed(store, "neighbour", _OTHER)
            store._connection.set_trace_callback(
                lambda sql: plans.append(sql) if "INTERSECT" in sql else None
            )
            await _note(store, _tool(refuse_similar=_SIMILAR))
            store._connection.set_trace_callback(None)
            [sql] = plans
            plan = [row["detail"] for row in store._connection.execute(f"EXPLAIN QUERY PLAN {sql}")]
        finally:
            await store.close()
        # The ids the labels' index gives drive the read, each entry by its key.
        assert [step for step in plan if step.startswith("SCAN")] == ["SCAN candidate"], plan
        assert sum("idx_cayu_knowledge_labels_key_value_entry" in step for step in plan) == 2, plan
        assert any("logical" in step and "(id=?)" in step for step in plan), plan

    asyncio.run(scenario())


def test_the_refusal_error_carries_no_text() -> None:
    error = KnowledgeNoteRefused("similar", entry_id="a", status=KnowledgeStatus.PENDING, score=1.0)
    assert str(error) == "The note repeats knowledge entry 'a'."


_REMEMBERED = _SIMILAR.model_copy(update={"rejected": True})
_AGENT = KnowledgeAccessScope.for_namespace(
    "default", allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING]
)


async def _turn_down(store: Any, entry_id: str, reason: str = "We never retry here.") -> None:
    entry = await store.get_entry(entry_id, access_scope=_SCOPE)
    await KnowledgeReviewWorkflow(store, access_scope=_SCOPE).reject(
        entry_id,
        expected_revision=entry.revision,
        operation_id=f"drop-{entry_id}-{entry.revision}",
        reviewer_identity="ada",
        reviewer_version="1",
        reason=reason,
    )


@pytest.mark.store_semantics
@pytest.mark.parametrize("scope", [_AGENT, _SCOPE], ids=["agent", "privileged"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_note_a_reviewer_turned_down_is_refused_when_the_rule_asks_for_it(
    backend: str, scope: KnowledgeAccessScope, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        tool = _tool(refuse_similar=_REMEMBERED)
        first = _written(await _note(store, tool, scope=scope, key="first"))
        await _turn_down(store, first)

        # In other words, and in the very same ones, which name the archived entry itself.
        for text in (_REWORDED, _FACT):
            result = await _note(store, tool, text, session="session_b", scope=scope)
            refused = _refused(result, "similar")
            assert refused["similar_to"] == {"entry_id": first, "status": "archived"}
            assert "a reviewer already turned down" in result.content
            # Neither a way to add to it, nor what the reviewer wrote for people.
            assert "same_as" not in result.content and "never retry" not in str(result)
        entry = await store.get_entry(first, access_scope=_SCOPE)
        assert entry.status is KnowledgeStatus.ARCHIVED and entry.revision == 2
        assert await _live_ids(store) == set()

        # A late delivery of the call that wrote it still answers with its own note.
        replayed = await _note(store, tool, scope=scope, key="first")
        assert "refused" not in replayed.structured, replayed.structured

        # Something else is written, and without the option it may come back.
        _written(await _note(store, tool, _OTHER, scope=scope))
        _written(await _note(store, _tool(refuse_similar=_SIMILAR), _REWORDED, scope=scope))

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_only_rejected_proposals_of_the_notes_own_group_and_scope_count(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        workflow = KnowledgeReviewWorkflow(store, access_scope=_SCOPE)
        tool = _tool(refuse_similar=_REMEMBERED)

        # Kept once and archived later, by a reviewer or by revision alone: other reasons.
        await _seed(store, "kept", status=KnowledgeStatus.ACTIVE)
        await workflow.archive_reviewed(
            "kept",
            expected_revision=1,
            operation_id="archive-kept",
            reviewer_identity="ada",
            reviewer_version="1",
        )
        await _seed(store, "plain", status=KnowledgeStatus.ACTIVE)
        await _drop(store, "plain")
        # Kept in the end although it was turned down before, then archived.
        rejection = {"cayu:review_rejection": {"reviewer_identity": "ada"}}
        await _seed(store, "both", status=KnowledgeStatus.ACTIVE, metadata=rejection)
        await workflow.archive_reviewed(
            "both",
            expected_revision=1,
            operation_id="archive-both",
            reviewer_identity="ada",
            reviewer_version="1",
        )
        # Turned down, but for another module, for other readers, or in another namespace.
        await _seed(store, "module", labels={**_LABELS, "module": "billing"})
        await _seed(store, "private", visibility=KnowledgeVisibility.USER)
        await _seed(store, "elsewhere", namespace="other")
        for entry_id in ("module", "private", "elsewhere"):
            await _turn_down(store, entry_id)
        written = _written(await _note(store, tool, scope=_AGENT))
        await _drop(store, written, KnowledgeStatus.DELETED)

        # One outside what the session may read isn't mentioned.
        await _seed(store, "tenant", labels={**_LABELS, "tenant": "one"})
        await _turn_down(store, "tenant")
        other = KnowledgeAccessScope.for_namespace(
            "default",
            required_labels={"repository": "app", "tenant": "two"},
            allowed_statuses=list(_AGENT.allowed_statuses),
        )
        labelled = RememberKnowledgeTool(
            policy=RememberKnowledgePolicy(
                copy_session_labels=("module", "repository", "tenant"), refuse_similar=_REMEMBERED
            )
        )
        labels = {**_LABELS, "tenant": "two"}
        _written(await _note(store, labelled, _REWORDED, labels=labels, scope=other))

        listed = await workflow.list_archived(dropped=True)
        assert {item.entry.id for item in listed.entries} == {
            "module",
            "private",
            "elsewhere",
            "tenant",
        }
        assert listed.total_entries_known == 4
        # Pages stay full: the filter is the store's.
        page = await workflow.list_archived(dropped=True, limit=2)
        assert len(page.entries) == 2 and page.truncated
        assert len((await workflow.list_archived()).entries) == 7

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_only_the_decision_that_archived_the_current_revision_counts(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        workflow = KnowledgeReviewWorkflow(store, access_scope=_SCOPE)

        async def move(entry_id: str, status: KnowledgeStatus) -> None:
            entry = await store.get_entry(entry_id, access_scope=_SCOPE)
            await store.transition_entry_status(
                entry_id,
                from_status=entry.status,
                to_status=status,
                expected_revision=entry.revision,
                access_scope=_SCOPE,
            )

        # Later revisions copy the metadata. Dropped, brought back and archived by revision
        # alone, from active or from pending: the copied rejection is history.
        for entry_id, back in (
            ("active", KnowledgeStatus.ACTIVE),
            ("pending", KnowledgeStatus.PENDING),
        ):
            await _seed(store, entry_id)
            await _turn_down(store, entry_id)
            await move(entry_id, back)
            await move(entry_id, KnowledgeStatus.ARCHIVED)
        assert (await workflow.list_archived(dropped=True)).entries == []
        tool = _tool(refuse_similar=_REMEMBERED)
        written = _written(await _note(store, tool, _REWORDED, scope=_AGENT))
        await _drop(store, written, KnowledgeStatus.DELETED)

        # Archived by a reviewer, proposed again and then dropped: the copied archive is.
        await _seed(store, "dropped", status=KnowledgeStatus.ACTIVE)
        await workflow.archive_reviewed(
            "dropped",
            expected_revision=1,
            operation_id="archive-dropped",
            reviewer_identity="ada",
            reviewer_version="1",
        )
        await move("dropped", KnowledgeStatus.PENDING)
        await _turn_down(store, "dropped")

        listed = await workflow.list_archived(dropped=True)
        assert [item.entry.id for item in listed.entries] == ["dropped"]
        for item in (await workflow.list_archived()).entries:
            decision = (await workflow.archived_decision(item.entry))["decision"]
            assert (decision == "drop") == (item.entry.id == "dropped")
            shown = set(await workflow.own_review_metadata(item.entry))
            assert shown == ({"cayu:review_rejection"} if decision == "drop" else set())
        refused = _refused(await _note(store, tool, scope=_AGENT), "similar")
        assert refused["similar_to"] == {"entry_id": "dropped", "status": "archived"}

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_live_entry_is_named_before_an_equal_one_that_was_turned_down(
    backend: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    async def scenario(store: Any) -> None:
        await _seed(store, "a_dropped")
        await _turn_down(store, "a_dropped")
        await _seed(store, "b_pending")
        refused = _refused(await _note(store, _tool(refuse_similar=_REMEMBERED)), "similar")
        assert refused["similar_to"] == {"entry_id": "b_pending", "status": "pending"}

    _run(backend, tmp_path, request, scenario)


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_reviewer_is_told_who_dropped_a_proposal_before(
    backend: str,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario(store: Any) -> None:
        workflow = KnowledgeReviewWorkflow(store, access_scope=_AGENT)
        tool = _tool()
        first = _written(await _note(store, tool))
        entry = await store.get_entry(first, access_scope=_SCOPE)
        assert await workflow.earlier_rejection(entry) is None
        await _turn_down(store, first)
        dropped = await store.get_entry(first, access_scope=_SCOPE)
        assert await workflow.earlier_rejection(dropped) is None

        assert _written(await _note(store, tool, session="session_b")) == first
        again = await store.get_entry(first, access_scope=_SCOPE)
        # Another source gives it one more pending revision, which hides nothing.
        await _note(store, tool, session="session_c", same_as=first)
        sourced = await store.get_entry(first, access_scope=_SCOPE)
        assert (again.revision, sourced.revision) == (3, 4)
        reads: list[int | None] = []
        read = type(store).get_entry

        async def counted(self: Any, entry_id: str, **kwargs: Any) -> Any:
            reads.append(kwargs.get("revision"))
            return await read(self, entry_id, **kwargs)

        for proposal in (again, sourced):
            reads.clear()
            with monkeypatch.context() as patched:
                patched.setattr(type(store), "get_entry", counted)
                before = await workflow.earlier_rejection(proposal)
            # The pending revisions in between aren't read; 1 and 2 verify the drop.
            assert reads and set(reads) <= {1, 2}
            assert before is not None and before.entry == dropped
            assert before.decision.reviewer_identity == "ada"
            assert before.decision.reason == "We never retry here."

        # Once kept, an earlier drop is history.
        await _keep(store, first)
        kept = await store.get_entry(first, access_scope=_SCOPE)
        assert await workflow.earlier_rejection(kept) is None

    _run(backend, tmp_path, request, scenario)


def test_the_models_tools_never_show_who_dropped_an_entry_or_why() -> None:
    async def scenario() -> None:
        store = InMemoryKnowledgeStore()
        await _seed(store, "again")
        await _turn_down(store, "again")
        # Brought back by status, so its metadata still holds the whole decision.
        await _drop(store, "again", KnowledgeStatus.ACTIVE)
        entry = await store.get_entry("again", access_scope=_SCOPE)
        assert "never retry" in str(entry.metadata)
        ctx = ToolContext(
            session_id="session_b",
            agent_name="assistant",
            knowledge_store=store,
            knowledge_access_scope=_AGENT,
            session_labels=_LABELS,
        )
        for tool, args in (
            (SearchKnowledgeTool(), {"query": entry.text}),
            (ListKnowledgeTool(), {}),
            (ReadKnowledgeTool(), {"entry_id": "again"}),
        ):
            result = await tool.run(ctx, args)
            assert not result.is_error and "again" in str(result), result
            assert "never retry" not in str(result) and "'ada'" not in str(result)

    asyncio.run(scenario())


def test_the_rejected_filter_needs_the_archived_status() -> None:
    with pytest.raises(ValidationError, match="archived"):
        KnowledgeListQuery(rejected=True)
