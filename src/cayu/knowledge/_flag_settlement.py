"""Settling knowledge flags: confirm that a revision still holds, or publish a new one.

The server's routes (``cayu.server._knowledge_flags``) and ``cayu knowledge confirm|edit``
on a local store both settle here, so they follow one set of rules and answer in one
shape. The caller reads the entry's current revision in its own scope and checks the
reader may act on it; these functions do the rest.

Confirming records a confirmation of the exact revision the person saw
(``KnowledgeStore.confirm_entry``) at the store's own time, and acknowledges the revision's
open flags in that person's name. A person hasn't re-read the sources, so the confirmation
refreshes no fingerprint: the basis keeps its last confirmed values. An entry with no open
flag can be confirmed too; that records the confirmation only.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from cayu.knowledge._flag_views import knowledge_flag_row
from cayu.knowledge.flags import current_knowledge_flags
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    validity_for_new_text,
)
from cayu.notices import Notice, NoticeConflict, NoticeStore

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.checks import KnowledgeChecks
    from cayu.knowledge.scopes import KnowledgeAccessScope

#: Where a revision published by an edit records who edited it.
KNOWLEDGE_EDIT_METADATA_KEY = "cayu:revision_edit"

KnowledgeSettlementRefusal = Literal[
    "not_found", "conflict", "invalid", "too_large", "forbidden", "unsupported"
]


class KnowledgeSettlementRefused(Exception):
    """A confirmation or edit that was refused; ``kind`` says why, for a status code."""

    def __init__(self, kind: KnowledgeSettlementRefusal, message: str) -> None:
        super().__init__(message)
        self.kind: KnowledgeSettlementRefusal = kind


class NoticeAcknowledger(Protocol):
    """A ``NoticeStore``, or a ``CayuApp``, which also tells its attention handoff."""

    async def acknowledge_notice(
        self, key: str, occurrence: int, *, by: str | None = None, reason: str | None = None
    ) -> Notice: ...


def _same(value: Any) -> Any:
    return value


def _require_current(entry: KnowledgeEntry, expected_revision: int | None, verb: str) -> None:
    if expected_revision is not None and expected_revision != entry.revision:
        raise KnowledgeSettlementRefused(
            "conflict",
            f"Knowledge entry {entry.id!r} is at revision {entry.revision}, not "
            f"{expected_revision}; read it again.",
        )
    if entry.status is not KnowledgeStatus.ACTIVE:
        raise KnowledgeSettlementRefused(
            "conflict",
            f"Knowledge entry {entry.id!r} is {entry.status.value}; only a kept entry is {verb}.",
        )


async def confirm_knowledge_entry(
    knowledge: KnowledgeStore,
    notices: NoticeStore,
    acknowledger: NoticeAcknowledger,
    entry: KnowledgeEntry,
    *,
    by: str,
    expected_revision: int | None,
    reasons: list[str] | None = None,
    reason: str | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    checks: KnowledgeChecks | None = None,
    redact: Callable[[Any], Any] = _same,
) -> dict[str, Any]:
    """Confirm ``entry``'s current revision is still correct, as ``by``.

    The confirmation is recorded first, compare-and-swap on the revision, so a revision
    replaced since it was read is refused before any flag is touched. Then each chosen
    flag that is still open is acknowledged; one confirmed or resolved meanwhile is
    reported as it now stands. ``reasons`` names the flags to acknowledge (default: every
    open or confirmed flag on the revision); naming one the revision lacks is refused.
    ``replayed`` is true when there were flags and every one was already confirmed.
    """

    _require_current(entry, expected_revision, "confirmed")
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    found = (await current_knowledge_flags(notices, [ref], statuses=("open", "acknowledged"))).get(
        ref, []
    )
    wanted = None if reasons is None else set(reasons)
    chosen = [flag for flag in found if wanted is None or flag.reason in wanted]
    missing = sorted((wanted or set()) - {flag.reason for flag in chosen})
    if missing:
        raise KnowledgeSettlementRefused(
            "not_found",
            f"Revision {entry.revision} of {entry.id!r} has no flag for {', '.join(missing)}.",
        )
    confirmed_at = await _record_confirmation(knowledge, entry, access_scope, by)
    rows = []
    replayed = bool(chosen)
    for flag in chosen:
        notice = flag.notice
        if notice.status == "open":
            try:
                notice = await acknowledger.acknowledge_notice(
                    notice.key, notice.occurrence, by=by, reason=reason
                )
                replayed = False
            except NoticeConflict as exc:
                # Confirmed by someone else meanwhile, or resolved by whoever raised it.
                if exc.notice is None:
                    raise KnowledgeSettlementRefused(
                        "not_found", "Knowledge flag not found."
                    ) from None
                notice = exc.notice
        rows.append(
            knowledge_flag_row(
                flag.model_copy(update={"notice": notice}), entry, redact=redact, checks=checks
            )
        )
    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "status": "confirmed",
        "replayed": replayed,
        "confirmed_by": by,
        "last_confirmed_at": None if confirmed_at is None else confirmed_at.isoformat(),
        "flags": rows,
    }


async def _record_confirmation(
    knowledge: KnowledgeStore,
    entry: KnowledgeEntry,
    access_scope: KnowledgeAccessScope | None,
    by: str,
) -> datetime | None:
    """Record the confirmation at the store's time, refreshing no fingerprint, as made by
    the person ``by``; ``None`` when the store records no confirmations."""

    try:
        confirmation = await knowledge.confirm_entry(
            entry.id,
            expected_revision=entry.revision,
            access_scope=access_scope,
            confirmed_by=KnowledgeConfirmer(type=KnowledgeActorType.USER, identity=by),
        )
    except NotImplementedError:
        return None
    except KnowledgeRevisionConflict:
        raise KnowledgeSettlementRefused(
            "conflict",
            f"Knowledge entry {entry.id!r} changed after revision {entry.revision} was "
            "read; read it again.",
        ) from None
    except KeyError:
        raise KnowledgeSettlementRefused("not_found", "Knowledge entry not found.") from None
    except PermissionError as exc:
        raise KnowledgeSettlementRefused(
            "forbidden", str(exc).splitlines()[0] or "Knowledge access denied."
        ) from None
    except ValueError as exc:
        # Archived or no longer kept meanwhile.
        raise KnowledgeSettlementRefused("conflict", str(exc).splitlines()[0]) from None
    return confirmation.confirmed_at


async def revise_knowledge_entry(
    knowledge: KnowledgeStore,
    entry: KnowledgeEntry,
    *,
    text: str,
    expected_revision: int,
    by: str,
    title: str | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    redact: Callable[[Any], Any] = _same,
    basis: list[KnowledgeBasisItem] | None = None,
    correction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Publish the next revision of kept ``entry`` with ``text`` (and ``title``), fenced to
    ``expected_revision``. The same edit by the same person again after it applied replays.

    ``basis`` is what the new text rests on when the editor knows it (a kept correction
    carries the one its check gave); without it the revision keeps the sources without
    their fingerprints. ``correction`` records the keep of the correction the edit applies
    (the proposal's ``entry_id``, the operation id, the decision's annotations), beside who
    edited.
    """

    built = _build_revision(entry, text, title)
    if _is_replay(entry, built, expected_revision, by):
        return _revision_response(entry, previous=expected_revision, replayed=True, redact=redact)
    _require_current(entry, expected_revision, "edited")
    successor, chunks = _successor(entry, built, by, basis=basis, correction=correction)
    from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
    from cayu.knowledge.publication_contracts import KnowledgePublicationConflict

    try:
        saved = await knowledge.append_entry_revision(
            successor, chunks, expected_revision=entry.revision, access_scope=access_scope
        )
    except NotImplementedError:
        raise KnowledgeSettlementRefused(
            "unsupported", "This store does not support editing knowledge."
        ) from None
    except PermissionError as exc:
        raise KnowledgeSettlementRefused(
            "forbidden", str(exc).splitlines()[0] or "Knowledge access denied."
        ) from None
    except (
        KnowledgeRevisionConflict,
        KnowledgeActivationConflict,
        KnowledgePublicationConflict,
    ):
        raise KnowledgeSettlementRefused(
            "conflict", "The edit conflicts with the entry's current revision; read it again."
        ) from None
    except ValueError as exc:
        raise KnowledgeSettlementRefused("invalid", str(exc).splitlines()[0]) from None
    return _revision_response(saved, previous=entry.revision, replayed=False, redact=redact)


def _build_revision(entry: KnowledgeEntry, text: str, title: str | None) -> Any:
    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    try:
        built = KnowledgeIndexer().build(
            KnowledgeIndexRequest(
                text=text,
                entry_id=entry.id,
                namespace=entry.namespace,
                labels=dict(entry.labels),
                kind=entry.kind,
                visibility=entry.visibility,
                status=KnowledgeStatus.ACTIVE,
                source_uri=entry.source_uri,
                title=entry.title if title is None else title,
            )
        )
    except ValueError as exc:
        raise KnowledgeSettlementRefused("invalid", str(exc).splitlines()[0]) from None
    if built.truncated or built.entry_text_truncated:
        raise KnowledgeSettlementRefused(
            "too_large", "The text is too long for one knowledge entry."
        )
    return built


def _is_replay(entry: KnowledgeEntry, built: Any, expected_revision: int, by: str) -> bool:
    """Whether the entry's current revision is this very edit, applied before."""

    edit = entry.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
    return (
        entry.revision == expected_revision + 1
        and entry.source_hash == built.source_hash
        and entry.title == built.entry.title
        and isinstance(edit, dict)
        and edit.get("edited_by") == by
        and edit.get("previous_revision") == expected_revision
    )


def _successor(
    entry: KnowledgeEntry,
    built: Any,
    by: str,
    *,
    basis: list[KnowledgeBasisItem] | None = None,
    correction: dict[str, Any] | None = None,
) -> tuple[KnowledgeEntry, list[Any]]:
    """The next revision of ``entry`` with the edit's text and title; every other field,
    labels and metadata included, carries over. When the text changes, the revision keeps
    the sources it rests on and `valid_until`, without fingerprints or a confirmation;
    a given ``basis`` takes the place of those sources."""

    revision = entry.revision + 1
    now = max(datetime.now(UTC), entry.updated_at)
    edit: dict[str, Any] = {
        "edited_by": by,
        "edited_at": now.isoformat(),
        "previous_revision": entry.revision,
    }
    if correction is not None:
        edit["correction"] = correction
    metadata = {**entry.metadata, KNOWLEDGE_EDIT_METADATA_KEY: edit}
    validity = (
        validity_for_new_text(entry)
        if basis is None
        else {"basis": list(basis), "valid_until": entry.valid_until, "last_confirmed_at": None}
    )
    successor = KnowledgeEntry.model_validate(
        {
            **entry.model_dump(),
            "revision": revision,
            "text": built.entry.text,
            "title": built.entry.title,
            "source_hash": built.source_hash,
            "status": KnowledgeStatus.ACTIVE,
            "updated_at": now,
            "metadata": metadata,
            **({} if built.source_hash == entry.source_hash and basis is None else validity),
        }
    )
    chunks = [
        chunk.model_copy(
            update={"id": f"{entry.id}:r{revision}:{chunk.chunk_index}", "entry_revision": revision}
        )
        for chunk in built.chunks
    ]
    return successor, chunks


def _revision_response(
    entry: KnowledgeEntry, *, previous: int, replayed: bool, redact: Callable[[Any], Any]
) -> dict[str, Any]:
    from cayu.knowledge._retrieval_results import _knowledge_text_excerpt

    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "previous_revision": previous,
        "status": entry.status.value,
        "title": None if entry.title is None else redact(entry.title),
        # Redacted whole before the cut, so the cut can't split a secret.
        "text_preview": _knowledge_text_excerpt(redact(entry.text)),
        "replayed": replayed,
    }


__all__ = [
    "KNOWLEDGE_EDIT_METADATA_KEY",
    "KnowledgeSettlementRefused",
    "NoticeAcknowledger",
    "confirm_knowledge_entry",
    "revise_knowledge_entry",
]
