"""One read seam for `cayu knowledge`: a local knowledge store or a Cayu server's API.

Both readers return entries in the shape of the Cayu server's knowledge API (``GET
/api/knowledge``, ``/api/knowledge/pending``, ``/api/knowledge/archived`` and their
``/{entry_id}`` details), so the
command renders one shape whichever it read. ``StoreKnowledgeReader`` takes any
``KnowledgeStore``; ``open_store_knowledge_reader`` opens a SQLite or Postgres one
read-only. ``ApiKnowledgeReader`` takes any ``CayuApi``, such as a Cayu Cloud Agent's.

Both readers apply the namespace, kind and label filters to the rows they return as
well, so a server whose Cayu predates those filters still answers correctly (with
sparser pages).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, cast
from urllib.parse import quote

from cayu.cli._cloud_agent_api import CayuApi, CayuApiError, CayuApiNotFound
from cayu.cli.store_targets import SessionStoreBackend, SessionStoreTarget
from cayu.knowledge._list_text import MAX_TEXT_PAGE_BYTES, fit_texts, text_fields
from cayu.knowledge.records import KnowledgeStatus

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.records import KnowledgeChunk, KnowledgeEntry
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.notices import NoticeStore
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

if TYPE_CHECKING:
    from cayu.sessions.store import SessionStore

# The server's kept-knowledge list takes at most 100 entries per page.
MAX_KNOWLEDGE_PAGE = 100
# What the server's detail routes return at most.
_DETAIL_MAX_CHUNKS = 50
_DETAIL_MAX_BYTES = 128_000
# Chunks are read whole (up to this much) and redacted before `_DETAIL_MAX_BYTES` applies.
_CHUNK_READ_BYTES = 1_048_576
_LIST_MAX_BYTES = 1_048_576
#: The most text one `--full` page carries, the most the server's lists take.
FULL_TEXT_PAGE_BYTES = MAX_TEXT_PAGE_BYTES
# The detail fields a `--full` row takes from the entry's detail route.
_TEXT_FIELDS = ("text", "expires_at", "basis", "valid_until", "last_confirmed_at")
_DETAIL_ROUTES = {
    KnowledgeStatus.ACTIVE: ("/knowledge/kept", "kept knowledge entries"),
    KnowledgeStatus.PENDING: ("/knowledge/pending", "pending knowledge entries"),
    KnowledgeStatus.ARCHIVED: ("/knowledge/archived", "archived knowledge entries"),
}
_NO_KNOWLEDGE_STORE = "Knowledge store is not configured."


@dataclass(frozen=True)
class KnowledgeListRequest:
    status: KnowledgeStatus = KnowledgeStatus.ACTIVE
    namespace: str | None = None
    kinds: tuple[str, ...] = ()
    labels: Mapping[str, str] = field(default_factory=dict)
    limit: int = 50
    cursor: str | None = None
    #: Only archived entries that are proposals a reviewer dropped.
    dropped: bool = False
    #: Each row's whole text (redacted) and what it rests on, as `show` gives them; the
    #: page ends before the row whose text would pass ``max_bytes``.
    text: bool = False
    max_bytes: int = FULL_TEXT_PAGE_BYTES


@dataclass(frozen=True)
class KnowledgePage:
    entries: list[dict[str, Any]]
    next_cursor: str | None
    # More entries exist that no cursor reaches (an older Cayu's pending list has no
    # cursor, or the next entry alone exceeds the page's byte bound).
    truncated: bool = False


class KnowledgeReader(Protocol):
    source: dict[str, Any]

    async def list_entries(self, request: KnowledgeListRequest) -> KnowledgePage: ...

    async def load_entry(self, entry_id: str) -> dict[str, Any] | None:
        """The entry with its text and chunks, whatever its status, or ``None``."""
        ...

    async def list_clusters(self, request: KnowledgeListRequest) -> dict[str, Any]:
        """Pending proposals grouped by similarity, most sources first, in the shape of
        ``GET /api/knowledge/pending/clusters``; ``request.limit`` proposals at most."""
        ...

    async def open_flags(self, entry_id: str) -> list[dict[str, Any]] | None:
        """The open flags on the entry's current revision, oldest first, in the shape of
        ``GET /api/knowledge/{entry_id}/flags``; ``None`` where no flags are kept."""
        ...

    async def close(self) -> None: ...


class StoreKnowledgeReader:
    """Reads a ``KnowledgeStore`` the caller opened; ``close`` closes it."""

    def __init__(
        self,
        store: KnowledgeStore,
        *,
        access_scope: KnowledgeAccessScope,
        source: dict[str, Any],
        notices: Callable[[], NoticeStore] | None = None,
        sessions: Callable[[], SessionStore] | None = None,
    ) -> None:
        self._store = store
        self._scope = access_scope
        self.source = source
        # Opened only when flags are asked for, so a listing never touches notices.
        self._open_notices = notices
        self._notices: NoticeStore | None = None
        # The session store beside it, for lookup counts; opened only for `--full`.
        self._open_sessions = sessions
        self._sessions: SessionStore | None = None

    async def list_entries(self, request: KnowledgeListRequest) -> KnowledgePage:
        from cayu.knowledge.search import (
            KnowledgeListQuery,
            decode_knowledge_list_cursor,
            encode_knowledge_list_cursor,
        )

        if request.cursor is not None:
            try:
                decode_knowledge_list_cursor(request.cursor)
            except ValueError:
                raise ValueError("--cursor isn't one this listing returned.") from None
        listed = await self._store.list_entries(
            KnowledgeListQuery(
                namespace=request.namespace,
                labels=dict(request.labels),
                kinds=list(request.kinds) or None,
                statuses=[request.status],
                rejected=request.dropped,
                cursor=request.cursor,
                limit=request.limit,
                max_bytes=_LIST_MAX_BYTES,
            ),
            access_scope=self._scope,
        )
        more = listed.truncated and (
            listed.total_entries_known is None or listed.total_entries_known > len(listed.entries)
        )
        items = listed.entries
        texts: list[str | None] | None = None
        if request.text:
            page = fit_texts([item.entry for item in items], request.max_bytes, _redact)
            texts = page.texts
            if page.cut:
                items, more = items[: len(texts)], True
        usage = (
            await self._lookups([item.entry for item in items])
            if request.text and request.status is KnowledgeStatus.ACTIVE
            else {}
        )
        merges = (
            {}
            if request.status is KnowledgeStatus.ACTIVE
            else await self._workflow().review_merges([item.entry for item in items])
        )
        entries = []
        for index, item in enumerate(items):
            if item.entry.id in merges:
                merge = merges[item.entry.id]
                # One this scope may not read all notes of, or one nobody has to decide.
                if merge is None or (request.status is KnowledgeStatus.PENDING and not merge.waits):
                    continue
            row = {
                **entry_projection(item.entry),
                "chunk_count": item.chunk_count,
                "text_preview": _text_preview(item.entry),
                **(
                    await self._archived_decision(item.entry)
                    if request.status is KnowledgeStatus.ARCHIVED
                    else {}
                ),
            }
            if texts is not None:
                # A local store has the whole text in hand, as `show` reads it, so an entry
                # whose text alone passes the page bound is listed with it all the same.
                text = texts[index]
                row.update(
                    await self._text_fields(
                        item.entry, _redact(item.entry.text) if text is None else text
                    )
                )
                if request.status is KnowledgeStatus.ACTIVE:
                    count, last = usage.get((item.entry.namespace, item.entry.id), (None, None))
                    row["lookups"] = None if count is None else str(count)
                    row["last_used_at"] = None if last is None else last.isoformat()
            entries.append(row)
        return KnowledgePage(
            entries=entries,
            next_cursor=(encode_knowledge_list_cursor(items[-1].entry) if more and items else None),
            truncated=more and not items,
        )

    async def _text_fields(self, entry: KnowledgeEntry, text: str) -> dict[str, Any]:
        """The text, expiry and validity `show` gives the entry."""

        confirmation = await self._store.read_confirmation(
            entry.id, revision=entry.revision, access_scope=self._scope
        )
        return text_fields(entry, text, confirmation)

    async def _lookups(self, entries: list[KnowledgeEntry]) -> dict[tuple[str, str], Any]:
        """The lookup counts the session store beside the knowledge keeps; none without one."""

        from cayu.sessions.event_queries import EventQueryResultTooLarge
        from cayu.sessions.knowledge_usage import retained_knowledge_usage

        if not entries or self._open_sessions is None:
            return {}
        if self._sessions is None:
            self._sessions = self._open_sessions()
        try:
            totals, _ = await retained_knowledge_usage(
                self._sessions, {(entry.namespace, entry.id) for entry in entries}
            )
        except (NotImplementedError, EventQueryResultTooLarge, ValueError):
            return {}
        return totals

    async def list_clusters(self, request: KnowledgeListRequest) -> dict[str, Any]:
        from cayu.knowledge._sources import knowledge_source_count
        from cayu.knowledge.similarity import LexicalKnowledgeSimilarity

        # A local store has no application, so it groups with the default part.
        grouped = await self._workflow().list_pending_clusters(
            similarity=LexicalKnowledgeSimilarity(),
            namespace=request.namespace,
            labels=dict(request.labels),
            kinds=list(request.kinds) or None,
            max_entries=request.limit,
        )

        def row(entry: KnowledgeEntry) -> dict[str, Any]:
            return {
                **entry_projection(entry),
                "text_preview": _text_preview(entry),
                "sources": knowledge_source_count(entry),
            }

        return {
            "clusters": [
                {
                    "sources": cluster.sources,
                    "members": [row(entry) for entry in cluster.members],
                    "similar_kept": [row(entry) for entry in cluster.similar_kept],
                }
                for cluster in grouped.clusters
            ],
            "pending_compared": grouped.pending_compared,
            "kept_compared": grouped.kept_compared,
            "truncated": grouped.truncated,
        }

    async def _archived_decision(self, entry: KnowledgeEntry) -> dict[str, Any]:
        """The verified reviewed decision that published an archived entry, as the server's
        archived list returns it."""

        return await self._workflow().archived_decision(entry)

    def _workflow(self) -> KnowledgeReviewWorkflow:
        from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

        return KnowledgeReviewWorkflow(self._store, access_scope=self._scope)

    async def load_entry(self, entry_id: str) -> dict[str, Any] | None:
        from cayu.knowledge._access_rules import _knowledge_scope_allows_entry
        from cayu.knowledge._evidence_view import ALL_EVIDENCE, visible_evidence
        from cayu.knowledge.records import (
            current_knowledge_validity,
            knowledge_confirmer_json,
            knowledge_validity_json,
        )
        from cayu.storage._knowledge_merge import merged_notes_json
        from cayu.storage._knowledge_rejection import earlier_rejection_json

        entry = await self._store.get_entry(entry_id, access_scope=self._scope)
        if entry is None:
            return None
        merged = None
        if entry.status is not KnowledgeStatus.ACTIVE:
            try:
                # Raises for a merge of notes that this scope may not all read.
                merged = await self._workflow().merged_notes(entry)
            except KeyError:
                return None
        dropped = await self._workflow().earlier_rejection(entry)
        chunks = await self._store.read_chunks(
            entry.id,
            revision=entry.revision,
            access_scope=self._scope,
            max_chunks=_DETAIL_MAX_CHUNKS,
            max_bytes=_CHUNK_READ_BYTES,
        )
        validity = current_knowledge_validity(
            entry,
            await self._store.read_confirmation(
                entry.id, revision=entry.revision, access_scope=self._scope
            ),
        )
        return {
            **entry_projection(entry),
            "text": entry.text,
            "metadata": await self._workflow().own_review_metadata(entry),
            "expires_at": None if entry.expires_at is None else entry.expires_at.isoformat(),
            **knowledge_validity_json(validity),
            # Who confirmed it, for the person reading; the model is never shown it.
            **knowledge_confirmer_json(validity),
            "evidence": await visible_evidence(
                await self._store.read_evidence(
                    entry.id, revision=entry.revision, access_scope=self._scope, **ALL_EVIDENCE
                ),
                lambda named, revision: self._store.get_entry(
                    named, revision=revision, access_scope=self._scope
                ),
                sessions=True,
            ),
            "merges": None
            if merged is None or entry.status is not KnowledgeStatus.PENDING
            else merged_notes_json(
                # The review also finds archived notes that this scope can't read itself.
                tuple(
                    note
                    if note.entry is None or _knowledge_scope_allows_entry(self._scope, note.entry)
                    else note.without_text()
                    for note in merged
                ),
                _redact,
            ),
            "dropped_before": None if dropped is None else earlier_rejection_json(dropped),
            "chunks": _redacted_chunks(chunks),
            "chunk_limit": _DETAIL_MAX_CHUNKS,
            "chunk_max_bytes": _DETAIL_MAX_BYTES,
        }

    async def open_flags(self, entry_id: str) -> list[dict[str, Any]] | None:
        from cayu.knowledge._flag_views import knowledge_flag_detail

        if self._notices is None:
            if self._open_notices is None:
                return None
            self._notices = self._open_notices()

        async def load(entry_id: str, revision: int | None) -> KnowledgeEntry | None:
            return await self._store.get_entry(
                entry_id, revision=revision, access_scope=self._scope
            )

        detail = await knowledge_flag_detail(self._notices, load, entry_id, past_text=False)
        return _open_flags(detail)

    async def close(self) -> None:
        for store in (self._notices, self._sessions, self._store):
            close = getattr(store, "close", None)
            if close is not None:
                await close()


def _open_flags(detail: object) -> list[dict[str, Any]] | None:
    flags = cast("dict[str, Any]", detail).get("flags") if isinstance(detail, dict) else None
    if not isinstance(flags, list):
        return None
    return [flag for flag in flags if isinstance(flag, dict) and flag.get("state") == "open"]


class ApiKnowledgeReader:
    """Reads a Cayu server's knowledge API; ``close`` closes the API client."""

    def __init__(self, api: CayuApi, *, source: dict[str, Any]) -> None:
        self._api = api
        self.source = source

    async def list_entries(self, request: KnowledgeListRequest) -> KnowledgePage:
        query: dict[str, str | list[str]] = {"limit": str(request.limit)}
        if request.namespace is not None:
            query["namespace"] = request.namespace
        if request.kinds:
            query["kind"] = list(request.kinds)
        if request.labels:
            query["label"] = [f"{key}={value}" for key, value in request.labels.items()]
        if request.cursor is not None:
            query["cursor"] = request.cursor
        if request.dropped:
            query["decision"] = "drop"
        if request.text:
            query["text"] = "true"
            query["max_bytes"] = str(request.max_bytes)
        pending = request.status is KnowledgeStatus.PENDING
        if pending:
            body = self._get("/knowledge/pending", query, "pending knowledge")
        elif request.status is KnowledgeStatus.ARCHIVED:
            try:
                body = self._get("/knowledge/archived", query, "archived knowledge")
            except CayuApiError as exc:
                if exc.category != "not_served":
                    raise
                # No API found yet. Where the kept list is served, the archived list isn't
                # (a Cayu older than it), and asking again says so.
                self._get("/knowledge", {"limit": "1"}, "knowledge")
                body = self._get("/knowledge/archived", query, "archived knowledge")
        else:
            body = self._get("/knowledge", query, "knowledge")
        rows = body.get("entries") if isinstance(body, dict) else None
        if not isinstance(rows, list) or not all(_is_entry(row) for row in rows):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid knowledge list."
            )
        # A Cayu older than the pending list's cursor ignores one and returns no
        # `next_cursor`; it can only say that more proposals exist.
        unpaged = pending and "next_cursor" not in body
        if unpaged and request.cursor is not None:
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} runs a Cayu whose pending knowledge list has no "
                "next page; deploy it with a newer Cayu, or narrow the filters.",
            )
        cursor = body.get("next_cursor")
        cursor = cursor if isinstance(cursor, str) and cursor else None
        rows = [row for row in rows if _matches(row, request)]
        if request.text:
            # A Cayu older than `text=true` ignores it and lists previews only; its detail
            # route has each row's text. So does a newer one's for a row too large to list.
            included = body.get("text_included") is True
            for row in rows:
                if not included or row.get("text_omitted") is True:
                    row.update(self._detail_text(request.status, row["entry_id"]))
        return KnowledgePage(
            entries=rows,
            next_cursor=cursor,
            truncated=pending
            and body.get("truncated") is True
            and (unpaged or (cursor is None and not rows)),
        )

    async def list_clusters(self, request: KnowledgeListRequest) -> dict[str, Any]:
        query: dict[str, str | list[str]] = {"max_entries": str(request.limit)}
        if request.namespace is not None:
            query["namespace"] = request.namespace
        if request.kinds:
            query["kind"] = list(request.kinds)
        if request.labels:
            query["label"] = [f"{key}={value}" for key, value in request.labels.items()]
        try:
            body = self._get("/knowledge/pending/clusters", query, "pending knowledge clusters")
        except CayuApiNotFound:
            # A Cayu from before grouping reads the path as a pending entry named so.
            raise CayuApiError(
                "unsupported",
                f"{self._api.description} runs a Cayu that doesn't group pending knowledge; "
                "deploy it with a newer Cayu.",
            ) from None
        clusters = body.get("clusters") if isinstance(body, dict) else None
        if not isinstance(clusters, list) or not all(
            isinstance(cluster, dict)
            and isinstance(cluster.get("members"), list)
            and isinstance(cluster.get("similar_kept"), list)
            and all(_is_entry(row) for row in cluster["members"] + cluster["similar_kept"])
            for cluster in clusters
        ):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned invalid knowledge clusters."
            )
        return {
            "clusters": clusters,
            "pending_compared": body.get("pending_compared"),
            "kept_compared": body.get("kept_compared"),
            "truncated": body.get("truncated") is True,
        }

    async def load_entry(self, entry_id: str) -> dict[str, Any] | None:
        quoted = quote(entry_id, safe="")
        kept_unserved = False
        try:
            return self._entry(
                self._get(f"/knowledge/kept/{quoted}", None, "kept knowledge entries")
            )
        except CayuApiNotFound:
            pass
        except CayuApiError as exc:
            # A Cayu older than `GET /knowledge/kept/{entry_id}` still shows pending entries.
            if exc.category not in {"unsupported", "not_served"}:
                raise
            kept_unserved = True
        try:
            return self._entry(
                self._get(f"/knowledge/pending/{quoted}", None, "pending knowledge entries")
            )
        except CayuApiError as exc:
            # The pending route answers 403 for an entry outside the review scope and 409
            # for one that isn't pending; the kept route already said it isn't kept and
            # visible, so either means there's no entry to show.
            if not isinstance(exc, CayuApiNotFound) and (
                kept_unserved or exc.status_code not in {403, 409}
            ):
                raise
            if kept_unserved:
                raise CayuApiError(
                    "unsupported",
                    f"{self._api.description} runs a Cayu that shows only pending knowledge "
                    "entries; deploy it with a newer Cayu to show kept ones.",
                ) from None
        try:
            return self._entry(
                self._get(f"/knowledge/archived/{quoted}", None, "archived knowledge entries")
            )
        except CayuApiError as exc:
            # A Cayu older than the archived route, or a caller without full access (a
            # member), sees no archived entry: there's nothing to show.
            if not isinstance(exc, CayuApiNotFound) and exc.category not in {
                "unsupported",
                "not_served",
                "forbidden",
            }:
                raise
            return None

    def _detail_text(self, status: KnowledgeStatus, entry_id: str) -> dict[str, Any]:
        """A listed row's text and validity from its detail route, which reads the entry
        through the same scope and access rule as the list."""

        path, resource = _DETAIL_ROUTES[status]
        try:
            body = self._entry(
                self._get(
                    f"{path}/{quote(entry_id, safe='')}",
                    {"max_chunks": "1", "max_bytes": "1"},
                    resource,
                )
            )
        except CayuApiNotFound:
            # The route's own 404: changed since it was listed (kept, dropped or archived
            # since), so there's no text to give now.
            return {"text": None, "text_omitted": True}
        except CayuApiError as exc:
            # The pending route answers 409 for an entry that is no longer pending. Anything
            # else (a route this Cayu doesn't serve, an Agent that can't start) is an error.
            if not (
                status is KnowledgeStatus.PENDING
                and exc.category == "request_rejected"
                and exc.status_code == 409
            ):
                raise
            return {"text": None, "text_omitted": True}
        return {
            **{key: body.get(key) for key in _TEXT_FIELDS},
            "text_omitted": not isinstance(body.get("text"), str),
        }

    async def open_flags(self, entry_id: str) -> list[dict[str, Any]] | None:
        try:
            body = self._api.get(
                f"/knowledge/{quote(entry_id, safe='')}/flags", resource="knowledge flags"
            )
        except CayuApiError as exc:
            # No notice store, a Cayu without flags, or flags this caller can't read.
            if isinstance(exc, CayuApiNotFound) or exc.category in {
                "unsupported",
                "not_served",
                "forbidden",
            }:
                return None
            raise
        return _open_flags(body)

    async def close(self) -> None:
        self._api.close()

    def _get(self, path: str, query: dict[str, str | list[str]] | None, resource: str) -> Any:
        try:
            return self._api.get(path, query=query, resource=resource)
        except CayuApiNotFound as exc:
            if str(exc) == _NO_KNOWLEDGE_STORE:
                raise CayuApiError(
                    "unsupported", f"{self._api.description} has no knowledge store."
                ) from None
            raise

    def _entry(self, body: object) -> dict[str, Any]:
        if not _is_entry(body):
            raise CayuApiError(
                "not_cayu", f"{self._api.description} returned an invalid knowledge entry."
            )
        return cast("dict[str, Any]", body)


def open_store_knowledge_reader(target: SessionStoreTarget) -> StoreKnowledgeReader:
    """Open the knowledge store in ``target``'s database read-only, seeing every entry."""

    from cayu.cli._task_readers import _session_store
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.storage import migrations as schema

    scope = KnowledgeAccessScope.privileged()
    if target.backend is SessionStoreBackend.SQLITE:
        path = target.sqlite_path
        if path is None:
            raise AssertionError("Resolved SQLite target has no path.")
        if not path.is_file():
            raise ValueError(f"No SQLite database exists at {path}.")
        from cayu.storage import SQLiteKnowledgeStore
        from cayu.storage.notices_sqlite import SQLiteNoticeStore

        store: KnowledgeStore = SQLiteKnowledgeStore(
            path, schema_mode=schema.SchemaMode.VALIDATE, access_scope=scope, read_only=True
        )
        return StoreKnowledgeReader(
            store,
            access_scope=scope,
            source={"kind": "sqlite", "path": str(path)},
            notices=lambda: SQLiteNoticeStore(
                path, schema_mode=schema.SchemaMode.VALIDATE, read_only=True
            ),
            sessions=lambda: _session_store(target),
        )
    if target.postgres_dsn is None:
        raise AssertionError("Resolved Postgres target has no DSN.")
    dsn = target.postgres_dsn
    from cayu.storage import PostgresKnowledgeStore
    from cayu.storage.notices_postgres import PostgresNoticeStore

    store = PostgresKnowledgeStore(
        target.postgres_dsn,
        schema_mode=schema.SchemaMode.VALIDATE,
        read_only=True,
        access_scope=scope,
    )
    return StoreKnowledgeReader(
        store,
        access_scope=scope,
        source={"kind": "postgres"},
        notices=lambda: PostgresNoticeStore(
            dsn, schema_mode=schema.SchemaMode.VALIDATE, read_only=True
        ),
        sessions=lambda: _session_store(target),
    )


def entry_projection(entry: KnowledgeEntry) -> dict[str, Any]:
    """A local entry's fields in the server's public knowledge shape."""

    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "namespace": entry.namespace,
        "kind": entry.kind,
        "visibility": entry.visibility.value,
        "status": entry.status.value,
        "title": entry.title,
        "labels": dict(entry.labels),
        "aspects": list(entry.aspects),
        "impact_targets": list(entry.impact_targets),
        "source_type": entry.source_type,
        "source_uri": entry.source_uri,
        "source_id": entry.source_id,
        "created_by_type": entry.created_by_type.value,
        "created_by": entry.created_by,
        "created_at": entry.created_at.isoformat(),
        "updated_at": entry.updated_at.isoformat(),
        "importance": None if entry.importance is None else str(entry.importance),
        "importance_source": entry.importance_source,
        "confidence": None if entry.confidence is None else str(entry.confidence),
    }


def _redact(value: Any) -> Any:
    from cayu.cli.session import _redact_sensitive

    return _redact_sensitive(value)


def _text_preview(entry: KnowledgeEntry) -> str:
    """The start of the entry's text, redacted whole first as `show` redacts it.

    The store's own preview is cut before redaction, so a secret it cuts in two could
    get past the redactor; the server's listings build theirs the same way.
    """

    from cayu.cli.session import _redact_sensitive
    from cayu.knowledge._retrieval_results import _knowledge_text_excerpt

    return _knowledge_text_excerpt(_redact_sensitive(entry.text))


def _redacted_chunks(chunks: list[KnowledgeChunk]) -> list[dict[str, Any]]:
    """Whole chunks redacted first, then cut to `_DETAIL_MAX_BYTES`, as the server's detail does.

    A redaction pattern (such as a private key's BEGIN and END markers) can only match text
    it sees whole, so a chunk the store may have cut at the read bound is left out.
    """

    from cayu.cli.session import _redact_sensitive
    from cayu.knowledge._retrieval_results import _truncate_text_to_bytes

    # Stores cut UTF-8 at a character boundary, up to three bytes short of the bound.
    if sum(len(chunk.text.encode("utf-8")) for chunk in chunks) > _CHUNK_READ_BYTES - 4:
        chunks = chunks[:-1]
    rows: list[dict[str, Any]] = []
    remaining = _DETAIL_MAX_BYTES
    for chunk in chunks:
        if remaining <= 0:
            break
        row = _chunk_projection(chunk)
        text = _redact_sensitive(chunk.text)
        if text != chunk.text:
            row["content_hash"] = None
        size = len(text.encode("utf-8"))
        if size > remaining:
            text = _truncate_text_to_bytes(text, remaining)
            row["content_hash"] = None
            size = remaining
        remaining -= size
        row["text"] = text
        rows.append(row)
    return rows


def _chunk_projection(chunk: KnowledgeChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "entry_id": chunk.entry_id,
        "entry_revision": chunk.entry_revision,
        "chunk_index": chunk.chunk_index,
        "text": chunk.text,
        "content_hash": chunk.content_hash,
        "source_uri": chunk.source_uri,
        "metadata": dict(chunk.metadata),
    }


def _matches(row: dict[str, Any], request: KnowledgeListRequest) -> bool:
    if request.namespace is not None and row.get("namespace") != request.namespace:
        return False
    if request.kinds and row.get("kind") not in request.kinds:
        return False
    if request.dropped and row.get("decision") != "drop":
        # A Cayu older than `decision=drop` ignores it and lists every archived entry.
        return False
    labels = row.get("labels")
    labels = labels if isinstance(labels, dict) else {}
    return all(labels.get(key) == value for key, value in request.labels.items())


def _is_entry(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    row = cast("dict[str, Any]", value)
    return all(isinstance(row.get(key), str) for key in ("entry_id", "namespace", "kind"))
