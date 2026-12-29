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

An edit that keeps the text of a revision a person confirmed leaves the mark that says
so on the new revision, and nothing else of the confirmation: the mark spares no check.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import ValidationError

from cayu._task_wait import await_shielded_task_outcome, redeliver_task_cancellation
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.knowledge._change_evidence import RatedConfidence, evidence_for
from cayu.knowledge._flag_views import (
    PERSON_CONFIRMED_REASON,
    VALID_UNTIL_PASSED_REASON,
    knowledge_flag_row,
)
from cayu.knowledge._revision_rules import (
    _complete_revision_chunks,
    _complete_revision_evidence,
    _copy_chunks_for_revision,
    _copy_evidence_for_revision,
)
from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    confidence_for_new_text,
)
from cayu.knowledge.flags import StoreFlags
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeChunk,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    _aware_utc,
    current_knowledge_validity,
    validity_for_new_text,
)
from cayu.notices import Notice, NoticeConflict, NoticeStore

if TYPE_CHECKING:
    from cayu.knowledge._cannot_tell_flags import CannotTellSettlement
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.checks import KnowledgeChecks
    from cayu.knowledge.scopes import KnowledgeAccessScope

_LOG = logging.getLogger(__name__)

#: Where a revision published by an edit records who edited it.
KNOWLEDGE_EDIT_METADATA_KEY = "cayu:revision_edit"
#: Metadata keys an edit may not set or clear, since Cayu writes them: the ``cayu:`` and
#: ``cayu_`` prefixes (an edit's record, corrections, reviews, the curator, maintenance)
#: and what the knowledge tools record about who wrote an entry (``_remember_metadata``).
RUNTIME_KNOWLEDGE_METADATA_PREFIXES = ("cayu:", "cayu_")
RUNTIME_KNOWLEDGE_METADATA_KEYS = frozenset(
    {"tool_name", "session_id", "agent_name", "environment_name", "workspace_id"}
)
# The reason of the acknowledged flag a person's confirmation leaves on a revision that
# had no flag to answer. A store keeps one confirmation per revision, which a check's later
# confirmation replaces; this keeps that a person confirmed it, for whoever must not change
# a revision a person vouched for (``flag_knowledge``). It is confirmed from the start, so
# it asks no one anything, and the flag views leave it out.
PERSON_CONFIRMED_TITLE = "A person confirmed this is still correct"
# How long a cancelled edit still waits for the mark it carries over to be settled.
_CARRY_AFTER_CANCEL_SECONDS = 2.0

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

    The confirmation also leaves an acknowledged ``PERSON_CONFIRMED_REASON`` flag on the
    revision, so that a person confirmed it outlasts a check's later confirmation and a
    reopened flag. That flag is never one of the flags answered here.
    """

    _require_current(entry, expected_revision, "confirmed")
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    store_flags = await StoreFlags.of(notices, knowledge)
    found = [
        flag
        for flag in (await store_flags.current([ref], statuses=("open", "acknowledged"))).get(
            ref, []
        )
        if flag.reason != PERSON_CONFIRMED_REASON
    ]
    wanted = None if reasons is None else set(reasons)
    chosen = [flag for flag in found if wanted is None or flag.reason in wanted]
    missing = sorted((wanted or set()) - {flag.reason for flag in chosen})
    if missing:
        raise KnowledgeSettlementRefused(
            "not_found",
            f"Revision {entry.revision} of {entry.id!r} has no flag for {', '.join(missing)}.",
        )
    confirmed_at = await _record_confirmation(knowledge, entry, access_scope, by)
    # Every person's confirmation leaves the mark, flags or none: a flag acknowledged here
    # can be opened again later (more rejected work, a check), and a check's confirmation
    # replaces this one, but the mark stays.
    await _remember_person_confirmed(store_flags, acknowledger, ref, by=by, reason=reason)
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


async def _remember_person_confirmed(
    store_flags: StoreFlags,
    acknowledger: NoticeAcknowledger,
    ref: KnowledgeRevisionRef,
    *,
    by: str | None,
    reason: str | None,
) -> None:
    """Leave the acknowledged ``PERSON_CONFIRMED_REASON`` flag on ``ref`` in the store's
    flags. Raised in the notice store itself, not through the application, then
    acknowledged in the person's name. If it can't be acknowledged it is resolved, so a
    mark is never left open; the confirmation itself stands either way, but is then not
    kept past a check's."""

    notices = store_flags.notices
    notice = (
        await store_flags.raise_flag(
            ref, PERSON_CONFIRMED_REASON, PERSON_CONFIRMED_TITLE, severity="info"
        )
    ).notice
    if notice.status != "open":
        return
    try:
        await acknowledger.acknowledge_notice(notice.key, notice.occurrence, by=by, reason=reason)
    except NoticeConflict as conflict:
        if conflict.notice is not None and conflict.notice.status == "acknowledged":
            return  # A concurrent confirmation acknowledged it meanwhile.
        await _resolve_mark(notices, notice.key)
    except Exception:
        await _resolve_mark(notices, notice.key)


async def _resolve_mark(notices: NoticeStore, key: str) -> None:
    try:
        await notices.resolve_notice(key)
    except Exception as error:
        _LOG.warning(
            "A person's confirmation mark couldn't be acknowledged or resolved: %s",
            type(error).__name__,
        )


async def _carry_person_confirmed(
    notices: NoticeStore,
    knowledge: KnowledgeStore,
    entry: KnowledgeEntry,
    access_scope: KnowledgeAccessScope | None,
) -> None:
    """Leave the mark of a person's confirmation on the revision after ``entry``'s, just
    published with the same text, when a person confirmed ``entry``'s: in the name of a
    person who confirmed it (the latest one the records still name), not of the editor.
    Only the mark, which spares no check: the confirmation, its time and its fingerprints
    stay with the old revision.

    Read after the new revision is stored, so a confirmation of the old one that landed
    before it counts. The edit stands whatever happens here: a mark that can't be written
    is missing, and the new revision then isn't one a person confirmed. Cancelled, it
    first settles the mark, so that none is left open half way."""

    task = asyncio.create_task(_carry_mark(notices, knowledge, entry, access_scope))
    outcome = await await_shielded_task_outcome(
        task, timeout_after_cancellation_s=_CARRY_AFTER_CANCEL_SECONDS
    )
    if outcome.cancellation is not None:
        await redeliver_task_cancellation(
            outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
        )
        raise outcome.cancellation
    if outcome.error is not None:  # A signal to the process: a failure is logged there.
        raise outcome.error


async def _carry_mark(
    notices: NoticeStore,
    knowledge: KnowledgeStore,
    entry: KnowledgeEntry,
    access_scope: KnowledgeAccessScope | None,
) -> None:
    after = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision + 1)
    store_flags: StoreFlags | None = None
    try:
        store_flags = await StoreFlags.of(notices, knowledge)
        said = await _people_who_confirmed(
            store_flags,
            knowledge,
            KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision),
            access_scope,
        )
        if not said:
            return
        named = [(at, by) for at, by in said if at is not None and by is not None]
        await _remember_person_confirmed(
            store_flags,
            notices,
            after,
            by=max(named)[1] if named else None,
            reason=f"Carried from revision {entry.revision}, which a person confirmed: the "
            "edit after it kept the text.",
        )
    except (Exception, asyncio.CancelledError) as error:
        # The caller never cancels this task, so a cancellation here is a store's failure.
        _LOG.warning(
            "A person's confirmation of revision %d wasn't carried to the next one: %s",
            entry.revision,
            type(error).__name__,
        )
        if store_flags is not None:
            await _drop_open_mark(store_flags, after)


async def _people_who_confirmed(
    store_flags: StoreFlags,
    knowledge: KnowledgeStore,
    ref: KnowledgeRevisionRef,
    access_scope: KnowledgeAccessScope | None,
) -> list[tuple[datetime | None, str | None]]:
    """When and by whom ``ref`` was confirmed by people, by the rule that keeps a model from
    changing it (``cayu.tools._knowledge_change.confirmed_by_person``): each acknowledged
    flag, the mark among them, and the latest confirmation when a person made it."""

    flags = await store_flags.current([ref], statuses=("acknowledged",))
    said = [
        (flag.notice.acknowledged_at, flag.notice.acknowledged_by) for flag in flags.get(ref, [])
    ]
    try:
        confirmation = await knowledge.read_confirmation(
            ref.entry_id, revision=ref.revision, access_scope=access_scope
        )
    except (KeyError, PermissionError, NotImplementedError):
        return said
    if confirmation is not None:
        confirmer = confirmation.confirmed_by
        if confirmer is not None and confirmer.type is KnowledgeActorType.USER:
            said.append((confirmation.confirmed_at, confirmer.identity))
    return said


async def _drop_open_mark(store_flags: StoreFlags, ref: KnowledgeRevisionRef) -> None:
    """Resolve a mark whose write failed after it was stored, unless someone's confirmation
    acknowledged it since."""

    try:
        for notice in await store_flags.notices_for(ref, PERSON_CONFIRMED_REASON):
            if notice.status == "open":
                await store_flags.notices.resolve_notice(notice.key, seen=notice)
    except NoticeConflict:
        return
    except Exception as error:
        _LOG.warning(
            "A person's confirmation mark may be left open: %s",
            type(error).__name__,
        )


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
    expected_revision: int,
    expected_sha256: str | None = None,
    by: str,
    text: str | None = None,
    title: str | None = None,
    kind: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    access_scope: KnowledgeAccessScope | None = None,
    redact: Callable[[Any], Any] = _same,
    basis: list[KnowledgeBasisItem] | None = None,
    valid_until: datetime | None = None,
    remove_valid_until: bool = False,
    correction: dict[str, Any] | None = None,
    evidence: Sequence[KnowledgeEvidence] = (),
    rated: RatedConfidence | None = None,
    notices: NoticeStore | None = None,
    settle: CannotTellSettlement | None = None,
) -> dict[str, Any]:
    """Publish the next revision of kept ``entry`` with ``text``, ``title`` and ``kind``
    (each kept as it is when ``None``), fenced to ``expected_revision``. ``metadata`` sets
    the keys it names, and clears those it gives ``None``; the rest carry over, and keys
    Cayu writes (``is_runtime_knowledge_metadata_key``) are refused. An edit must name
    something: text, title, kind, metadata, basis or date. The same edit by the same person
    again after it applied replays.

    An edit the current revision already holds (``_changes_nothing``) writes nothing: no
    revision, no edit record, and the revision's confirmation, checks and flags stand as
    they are, an open flag included. Its receipt has ``changed`` false and the current
    revision; every other receipt has ``changed`` true, a replay's too.

    ``basis`` is what the revision rests on when the editor knows it (a kept correction
    carries the one its check gave), in place of all the current sources; the revision then
    starts unconfirmed. Without it, new text keeps the sources without their fingerprints,
    and kept text keeps them as they were written. The sources in force
    (``current_knowledge_validity``, what ``cayu knowledge show`` displays) at the same
    versions, observed at another time, are no change.

    ``valid_until`` is until when the revision holds, and ``remove_valid_until`` leaves it
    without a date; without either it keeps the current one. A date that has passed is taken,
    as it is on a new entry.

    ``expected_sha256`` is the digest of the revision the edit was proposed for: the store
    refuses it for another entry created since under the same ID.

    ``correction`` records the keep of the correction the edit applies (the proposal's
    ``entry_id``, the operation id, the decision's annotations), beside who edited.
    ``evidence`` is what a correction's new text is written with, of whichever revision, and
    ``rated`` its confidence (``cayu.knowledge._change_evidence``).

    An edit without text keeps the current revision's text, chunks and evidence, and so
    does a person's edit whose text differs only in what :func:`_compared_text` ignores
    (line endings, whitespace that ends a line or the text). With
    ``notices`` it is refused while the current revision has an open flag: it would settle
    the flag as edited though the text the flag questions is unchanged. The flag for a passed
    date (``VALID_UNTIL_PASSED_REASON``) questions the date alone, so it doesn't refuse an
    edit that changes the date. With ``notices`` too, a person's edit that keeps the text
    of a revision a person confirmed leaves the mark of that on the new revision
    (``_carry_person_confirmed``); a correction never does.

    ``settle`` (``cannot_tell_settlement``) resolves the question asked about the revision
    the edit leaves once the new one is stored, a replay's too; a failure there is logged
    and the edit stands.
    """

    patch = _metadata_patch(metadata)
    dated = remove_valid_until or valid_until is not None
    if (
        text is None
        and title is None
        and kind is None
        and patch is None
        and basis is None
        and not dated
    ):
        raise KnowledgeSettlementRefused(
            "invalid",
            "Nothing to edit: give the text, a title, a kind, metadata, a basis or a date.",
        )
    if remove_valid_until and valid_until is not None:
        raise KnowledgeSettlementRefused("invalid", "Give a new date or remove the date, not both.")
    # Which parts a person's edit gave, for its record; a correction records its own keep.
    given = (
        None
        if correction is not None
        else [
            name
            for name, gave in (
                ("text", text is not None),
                ("title", title is not None),
                ("kind", kind is not None),
                ("metadata", patch is not None),
                ("basis", basis is not None),
                ("valid_until", dated),
            )
            if gave
        ]
    )
    revised = (
        _kept_text(entry, title, kind)
        if text is None
        else _build_revision(entry, text, title, kind)
    )
    if correction is None and _gives_same_text(entry, revised.text, revised.source_hash):
        # Giving the text the entry already has is the same edit as leaving it out. A
        # correction is published as its rule read it (``_text_successor``), rebuilt.
        revised = replace(revised, text=entry.text, source_hash=entry.source_hash, chunks=None)
    if dated:
        try:
            revised = replace(revised, valid_until=_aware_utc(valid_until, "valid_until"))
        except ValueError as exc:
            raise KnowledgeSettlementRefused("invalid", str(exc)) from None
    if _is_replay(
        entry,
        revised,
        expected_revision,
        by,
        patch,
        # A correction is known by its text, title and author, whatever basis it gives.
        basis if correction is None else None,
        given,
    ):
        if settle is not None:
            await settle(
                KnowledgeRevisionRef(entry_id=entry.id, revision=expected_revision), knowledge
            )
        return _revision_response(
            entry,
            previous=expected_revision,
            replayed=True,
            redact=redact,
            patch=patch,
            dated=dated,
            basis=None if basis is None else entry.basis,
        )
    _require_current(entry, expected_revision, "edited")
    in_force = entry.basis
    if correction is None and basis is not None:
        in_force = await _basis_in_force(knowledge, entry, access_scope)
    if correction is None and _changes_nothing(entry, revised, patch, in_force, basis):
        return _revision_response(
            entry,
            previous=entry.revision,
            replayed=False,
            redact=redact,
            patch=patch,
            dated=dated,
            basis=None if basis is None else in_force,
            changed=False,
        )
    # One comparison decides that an open flag refuses the edit and that the mark of a
    # person's confirmation is carried over.
    keeps_text = _holds_text(entry, revised.text, revised.source_hash)
    if notices is not None and keeps_text:
        await _require_no_open_flag(
            await StoreFlags.of(notices, knowledge),
            entry,
            answered=(
                {VALID_UNTIL_PASSED_REASON}
                if revised.valid_until != entry.valid_until
                else frozenset()
            ),
        )
    try:
        successor = _successor(
            entry,
            revised,
            by,
            basis=basis,
            correction=correction,
            patch=patch,
            given=given,
            rated=rated,
        )
    except ValidationError as exc:
        # A kind, title, metadata or basis the record refuses: past its bounds, or not JSON.
        error = exc.errors()[0]
        field = ".".join(str(part) for part in error["loc"]) or "entry"
        raise KnowledgeSettlementRefused("invalid", f"{field}: {error['msg']}") from None
    if revised.chunks is not None:
        chunks: list[Any] | None = _rebuilt_chunks(successor, revised.chunks)
        written = evidence_for(successor, evidence) or None
    else:
        # Without new text the revision keeps the current one's chunks and evidence as they
        # are: an indexer may have kept only a prefix of the document as the entry's text
        # while its chunks hold all of it, so nothing is rebuilt from that text.
        chunks, written = await _kept_material(knowledge, entry, successor, access_scope)
    from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
    from cayu.knowledge.publication_contracts import KnowledgePublicationConflict

    try:
        saved = await knowledge.append_entry_revision(
            successor,
            chunks,
            expected_revision=entry.revision,
            evidence=written,
            access_scope=access_scope,
            # Only a kept proposal names it, so other edits keep the call they always made.
            **({} if expected_sha256 is None else {"expected_sha256": expected_sha256}),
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
    if notices is not None and keeps_text and correction is None:
        # Before ``settle``, which resolves an answered question on the old revision: that
        # answer can be all that says a person confirmed it.
        await _carry_person_confirmed(notices, knowledge, entry, access_scope)
    if settle is not None:
        await settle(KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision), knowledge)
    return _revision_response(
        saved,
        previous=entry.revision,
        replayed=False,
        redact=redact,
        patch=patch,
        dated=dated,
        basis=None if basis is None else saved.basis,
    )


async def _basis_in_force(
    knowledge: KnowledgeStore, entry: KnowledgeEntry, access_scope: KnowledgeAccessScope | None
) -> list[KnowledgeBasisItem]:
    """``entry``'s basis counting its latest confirmation, as people are shown it."""

    try:
        confirmation = await knowledge.read_confirmation(
            entry.id, revision=entry.revision, access_scope=access_scope
        )
    except (NotImplementedError, PermissionError):
        confirmation = None
    return current_knowledge_validity(entry, confirmation).basis


def observed_basis(items: Iterable[Mapping[str, Any]]) -> list[KnowledgeBasisItem]:
    """The basis a person's edit gives, each item observed now unless it says when."""

    now = datetime.now(UTC)
    try:
        return [
            KnowledgeBasisItem.model_validate(
                {**item, "observed_at": item.get("observed_at") or now}
            )
            for item in items
        ]
    except ValidationError as exc:
        error = exc.errors()[0]
        raise KnowledgeSettlementRefused("invalid", f"basis: {error['msg']}") from None


def is_runtime_knowledge_metadata_key(key: str) -> bool:
    """Whether Cayu writes the entry metadata ``key``, so a person's edit can't change it."""

    return key in RUNTIME_KNOWLEDGE_METADATA_KEYS or key.startswith(
        RUNTIME_KNOWLEDGE_METADATA_PREFIXES
    )


def _metadata_patch(metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The keys an edit sets (``None`` clears one), refusing those Cayu writes."""

    if metadata is None:
        return None
    patch = dict(metadata)
    if not patch:
        return None
    for key in patch:
        if type(key) is not str or not key.strip():
            raise KnowledgeSettlementRefused("invalid", "Metadata keys must be nonblank text.")
        if is_runtime_knowledge_metadata_key(key):
            raise KnowledgeSettlementRefused(
                "invalid", f"Metadata key {key!r} is written by Cayu; an edit can't change it."
            )
    return patch


@dataclass(frozen=True)
class _Revised:
    """What an edit's revision holds where it may differ from the current one. ``chunks``
    are the rebuilt chunks of new text, or ``None`` when the text is kept, with its
    chunks and source hash."""

    text: str
    source_hash: str | None
    title: str | None
    kind: str
    chunks: list[Any] | None
    valid_until: datetime | None


def _build_revision(
    entry: KnowledgeEntry, text: str, title: str | None, kind: str | None = None
) -> _Revised:
    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    try:
        built = KnowledgeIndexer().build(
            KnowledgeIndexRequest(
                text=text,
                entry_id=entry.id,
                namespace=entry.namespace,
                labels=dict(entry.labels),
                kind=entry.kind if kind is None else kind,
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
    return _Revised(
        text=built.entry.text,
        source_hash=built.source_hash,
        title=built.entry.title,
        kind=built.entry.kind,
        chunks=list(built.chunks),
        valid_until=entry.valid_until,
    )


def _kept_text(entry: KnowledgeEntry, title: str | None, kind: str | None) -> _Revised:
    """An edit that keeps the text: the new title and kind, checked as the entry checks
    them, beside the current text, source hash and chunks."""

    try:
        return _Revised(
            text=entry.text,
            source_hash=entry.source_hash,
            title=entry.title if title is None else require_clean_nonblank(title, "title"),
            kind=entry.kind if kind is None else require_clean_nonblank(kind, "kind"),
            chunks=None,
            valid_until=entry.valid_until,
        )
    except ValueError as exc:
        raise KnowledgeSettlementRefused("invalid", str(exc).splitlines()[0]) from None


async def _require_no_open_flag(
    store_flags: StoreFlags, entry: KnowledgeEntry, *, answered: Collection[str]
) -> None:
    """Refuse an edit that keeps the text while the current revision has an open flag: the
    new revision would settle the flag as edited, though nothing it questioned changed.
    ``answered`` are the reasons whose question the edit does answer. A person's
    confirmation mark that was left open asks nothing, and no list of flags shows it, so it
    refuses nothing."""

    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    # This store's open flags, the same ones a confirmation here answers.
    found = (await store_flags.current([ref], statuses=("open",))).get(ref, [])
    reasons = {flag.reason for flag in found if flag.reason != PERSON_CONFIRMED_REASON}
    if reasons == {VALID_UNTIL_PASSED_REASON} and not answered:
        raise KnowledgeSettlementRefused(
            "conflict",
            f"Revision {entry.revision} is flagged because its date has passed. Giving a new "
            "date or removing the date settles that, and the same edit can change the basis, "
            "kind, title and metadata too. If the entry still holds as it is, confirm it first.",
        )
    if reasons - set(answered):
        # Plain words only: a client drops a detail with an identifier-like token in it,
        # so the entry and the reason codes are left to `cayu knowledge flags show`.
        raise KnowledgeSettlementRefused(
            "conflict",
            f"Revision {entry.revision} has an open flag, which an edit that keeps the text "
            "would settle unread: settle it first (edit the text, or confirm it is still "
            "correct), then change the kind, title, metadata, basis or date. cayu knowledge "
            "flags show lists it.",
        )


async def _kept_material(
    knowledge: KnowledgeStore,
    entry: KnowledgeEntry,
    successor: KnowledgeEntry,
    access_scope: KnowledgeAccessScope | None,
) -> tuple[list[KnowledgeChunk] | None, list[KnowledgeEvidence]]:
    """What an edit that keeps the text writes with ``successor``: no chunks, so the store
    copies the current revision's inside its write, whatever their size, and the current
    evidence for the new revision. Evidence that points at a chunk needs that chunk's new
    id, so then the chunks are read too, and given."""

    from cayu.knowledge.activation_contracts import (
        MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
        MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
        MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
    )

    try:
        evidence = _complete_revision_evidence(
            entry,
            await knowledge.read_evidence(
                entry.id,
                revision=entry.revision,
                access_scope=access_scope,
                max_records=MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
                max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
            ),
        )
        if evidence is None:
            raise KnowledgeSettlementRefused(
                "too_large",
                f"Revision {entry.revision} of {entry.id!r} holds more evidence than one "
                "edit carries over, so it can't be changed without new text.",
            )
        if not any(item.chunk_id is not None for item in evidence):
            return None, _copy_evidence_for_revision(
                evidence, entry=successor, previous_chunks=[], chunks=[]
            )
        chunks = list(
            await knowledge.read_chunks(
                entry.id,
                revision=entry.revision,
                access_scope=access_scope,
                max_chunks=MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
                max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
            )
        )
    except NotImplementedError:
        raise KnowledgeSettlementRefused(
            "unsupported", "This store does not support editing knowledge."
        ) from None
    except PermissionError as exc:
        raise KnowledgeSettlementRefused(
            "forbidden", str(exc).splitlines()[0] or "Knowledge access denied."
        ) from None
    if not _complete_revision_chunks(entry, chunks):
        raise KnowledgeSettlementRefused(
            "too_large",
            f"Revision {entry.revision} of {entry.id!r} has evidence tied to its chunks, "
            "which are more than one edit reads, so it can't be changed without new text.",
        )
    copied = _copy_chunks_for_revision(chunks, successor)
    return copied, _copy_evidence_for_revision(
        evidence, entry=successor, previous_chunks=chunks, chunks=copied
    )


def _is_replay(
    entry: KnowledgeEntry,
    revised: _Revised,
    expected_revision: int,
    by: str,
    patch: dict[str, Any] | None = None,
    basis: list[KnowledgeBasisItem] | None = None,
    given: list[str] | None = None,
) -> bool:
    """Whether the entry's current revision is this very edit, applied before. What the
    request leaves out was filled in from that revision, so what it gave (``given``) is
    compared with what the edit recorded that it gave."""

    edit = entry.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
    return (
        entry.revision == expected_revision + 1
        and _holds_text(entry, revised.text, revised.source_hash)
        and entry.title == revised.title
        and entry.kind == revised.kind
        and entry.valid_until == revised.valid_until
        # As written: a check may have confirmed the revision at other versions since.
        and _same_sources(entry.basis, basis)
        and _metadata_matches(entry, patch)
        and isinstance(edit, dict)
        and _gave_the_same(edit, revised, given)
        and edit.get("edited_by") == by
        and edit.get("previous_revision") == expected_revision
    )


def _gave_the_same(edit: dict[str, Any], revised: _Revised, given: list[str] | None) -> bool:
    """Whether the recorded ``edit`` gave the parts named in ``given`` and no others. A
    record from before an edit listed them says only whether it gave a text, and none of
    those could give a basis or a date. A correction lists none (``given`` is ``None``): it
    always gives a text."""

    if given is None:
        return edit.get("new_text") is (revised.chunks is not None)
    if "given" in edit:
        return edit["given"] == given
    return edit.get("new_text") is ("text" in given) and not {"basis", "valid_until"} & set(given)


def _changes_nothing(
    entry: KnowledgeEntry,
    revised: _Revised,
    patch: dict[str, Any] | None,
    in_force: list[KnowledgeBasisItem],
    basis: list[KnowledgeBasisItem] | None,
) -> bool:
    """Whether the revision an edit would build is the current one again, whose basis in
    force is ``in_force``."""

    return (
        _holds_text(entry, revised.text, revised.source_hash)
        and revised.title == entry.title
        and revised.kind == entry.kind
        and revised.valid_until == entry.valid_until
        and _same_sources(in_force, basis)
        and _metadata_matches(entry, patch)
    )


def _same_sources(
    current: list[KnowledgeBasisItem], basis: list[KnowledgeBasisItem] | None
) -> bool:
    """Whether ``current`` is already ``basis`` (``None``: the edit names none). When a
    source was observed isn't compared: a repeat of the same edit observes it later."""

    return basis is None or [(item.kind, item.reference, item.fingerprint) for item in current] == [
        (item.kind, item.reference, item.fingerprint) for item in basis
    ]


def _holds_text(entry: KnowledgeEntry, text: str, source_hash: str | None) -> bool:
    """Whether ``entry`` already holds ``text``, whose source hash is ``source_hash``. The
    text is compared by its source hash, which covers the whole document an indexer may
    have kept only a prefix of; an entry written without one compares its text."""

    if entry.source_hash is not None:
        return source_hash == entry.source_hash
    return text == entry.text


def _gives_same_text(entry: KnowledgeEntry, text: str, source_hash: str | None) -> bool:
    """Whether a person who gives ``text`` gives the text ``entry`` already has, compared as
    :func:`_compared_text` reads both. An entry whose text doesn't hash to its source hash
    holds only part of its document, so there only the hash can tell (:func:`_holds_text`)."""

    from cayu.storage.knowledge_indexer import knowledge_source_hash

    if _holds_text(entry, text, source_hash):
        return True
    if entry.source_hash is not None and knowledge_source_hash(entry.text) != entry.source_hash:
        return False
    return _compared_text(text) == _compared_text(entry.text)


def _compared_text(text: str) -> str:
    """``text`` without what a person's edit ignores when it is compared with the entry's:
    CRLF and CR count as LF, spaces and tabs that end a line are dropped, and so are the
    empty lines and the newline that end the text. Everything else counts: leading
    whitespace, spaces inside a line, empty lines between others, any other whitespace
    character, case and Unicode form."""

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip(" \t") for line in lines).rstrip("\n")


def _metadata_matches(entry: KnowledgeEntry, patch: dict[str, Any] | None) -> bool:
    """Whether ``entry``'s metadata already has every key as ``patch`` sets it (absent for
    one it clears), compared as canonical JSON, so ``true`` is never taken for ``1``."""

    from cayu._validation import canonical_durable_json_bytes

    for key, value in (patch or {}).items():
        if value is None:
            if key in entry.metadata:
                return False
            continue
        if key not in entry.metadata:
            return False
        try:
            same = canonical_durable_json_bytes(value, "metadata") == canonical_durable_json_bytes(
                entry.metadata[key], "metadata"
            )
        except ValueError:
            # Not durable JSON: the record refuses it when the revision is built.
            return False
        if not same:
            return False
    return True


def _successor(
    entry: KnowledgeEntry,
    revised: _Revised,
    by: str,
    *,
    basis: list[KnowledgeBasisItem] | None = None,
    correction: dict[str, Any] | None = None,
    patch: dict[str, Any] | None = None,
    given: list[str] | None = None,
    rated: RatedConfidence | None = None,
) -> KnowledgeEntry:
    """The next revision of ``entry`` with the edit's text, title, kind and metadata keys;
    every other field, labels and the other metadata included, carries over. When the text
    changes, the revision keeps the sources it rests on, without fingerprints or a
    confirmation; a given ``basis`` takes the place of those sources, unconfirmed too.
    Rebuilt text has none of the evidence, nor a confidence that the evidence limited,
    unless it is ``rated`` anew."""

    now = max(datetime.now(UTC), entry.updated_at)
    edit: dict[str, Any] = {
        "edited_by": by,
        "edited_at": now.isoformat(),
        "previous_revision": entry.revision,
        "new_text": revised.chunks is not None if given is None else "text" in given,
    }
    if given is not None:
        edit["given"] = given
    if correction is not None:
        edit["correction"] = correction
    kept: dict[str, Any] = {"confidence": entry.confidence, "metadata": entry.metadata}
    if revised.chunks is not None:
        kept = confidence_for_new_text(entry)
    metadata = {**kept["metadata"]}
    if rated is not None:
        kept["confidence"] = rated.confidence
        if rated.recorded is not None:
            metadata[KNOWLEDGE_CONFIDENCE_METADATA_KEY] = rated.recorded
    for key, value in (patch or {}).items():
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    metadata[KNOWLEDGE_EDIT_METADATA_KEY] = edit
    validity: dict[str, Any] = {}
    if basis is not None:
        validity = {"basis": list(basis), "last_confirmed_at": None}
    elif not _holds_text(entry, revised.text, revised.source_hash):
        validity = validity_for_new_text(entry)
    return KnowledgeEntry.model_validate(
        {
            **entry.model_dump(),
            "revision": entry.revision + 1,
            "text": revised.text,
            "title": revised.title,
            "kind": revised.kind,
            "source_hash": revised.source_hash,
            "status": KnowledgeStatus.ACTIVE,
            "updated_at": now,
            "metadata": metadata,
            "confidence": kept["confidence"],
            **validity,
            "valid_until": revised.valid_until,
        }
    )


def _rebuilt_chunks(successor: KnowledgeEntry, chunks: list[Any]) -> list[Any]:
    """New text's chunks, numbered for ``successor``'s revision."""

    return [
        chunk.model_copy(
            update={
                "id": f"{successor.id}:r{successor.revision}:{chunk.chunk_index}",
                "entry_revision": successor.revision,
            }
        )
        for chunk in chunks
    ]


def _text_successor(
    entry: KnowledgeEntry,
    text: str,
    title: str | None,
    by: str,
    *,
    basis: list[KnowledgeBasisItem] | None = None,
    correction: dict[str, Any] | None = None,
    patch: dict[str, Any] | None = None,
    rated: RatedConfidence | None = None,
) -> tuple[KnowledgeEntry, list[Any]]:
    """The revision an edit with new ``text`` (and ``title``) publishes, with its chunks,
    as ``revise_knowledge_entry`` builds it; a correction's rule reads it before publishing."""

    revised = _build_revision(entry, text, title)
    successor = _successor(
        entry, revised, by, basis=basis, correction=correction, patch=patch, rated=rated
    )
    assert revised.chunks is not None
    return successor, _rebuilt_chunks(successor, revised.chunks)


def _revision_response(
    entry: KnowledgeEntry,
    *,
    previous: int,
    replayed: bool,
    redact: Callable[[Any], Any],
    patch: dict[str, Any] | None = None,
    dated: bool = False,
    basis: list[KnowledgeBasisItem] | None = None,
    changed: bool = True,
) -> dict[str, Any]:
    """The edit's receipt. ``metadata`` holds the keys the edit set as they now stand, and
    ``removed_metadata`` those it removed, so a caller can tell the edit applied what it
    sent; for the same reason it holds ``valid_until`` when the edit set or removed the date,
    and ``basis`` when it gave one. ``changed`` is false when the entry already held the edit
    and nothing was written."""

    from cayu.knowledge._retrieval_results import _knowledge_text_excerpt

    response = {
        "entry_id": entry.id,
        "revision": entry.revision,
        "previous_revision": previous,
        "status": entry.status.value,
        "kind": entry.kind,
        "title": None if entry.title is None else redact(entry.title),
        # Redacted whole before the cut, so the cut can't split a secret.
        "text_preview": _knowledge_text_excerpt(redact(entry.text)),
        "replayed": replayed,
        "changed": changed,
    }
    if patch is not None:
        # The keys set, with their values redacted, and the keys removed by name alone: a
        # redactor may replace any value under a sensitive-looking key, null included.
        response["metadata"] = redact(
            {key: entry.metadata[key] for key in patch if key in entry.metadata}
        )
        response["removed_metadata"] = [key for key in patch if key not in entry.metadata]
    if dated:
        response["valid_until"] = (
            None if entry.valid_until is None else entry.valid_until.isoformat()
        )
    if basis is not None:
        response["basis"] = redact([item.model_dump(mode="json") for item in basis])
    return response


__all__ = [
    "KNOWLEDGE_EDIT_METADATA_KEY",
    "PERSON_CONFIRMED_REASON",
    "PERSON_CONFIRMED_TITLE",
    "RUNTIME_KNOWLEDGE_METADATA_KEYS",
    "RUNTIME_KNOWLEDGE_METADATA_PREFIXES",
    "KnowledgeSettlementRefused",
    "NoticeAcknowledger",
    "confirm_knowledge_entry",
    "is_runtime_knowledge_metadata_key",
    "observed_basis",
    "revise_knowledge_entry",
]
