"""What a change of a kept entry by a model or a check rests on, beside what the old text did.

New text has none of the replaced text's evidence: nobody checked that those sources say the
new thing too. What is on record against the old text is different. If it simply went, a
model could get rid of a contradiction, and of the confidence it had limited, by rewording
the entry. So a contradicting source stays with the entry, and keeps limiting its
confidence, until a call names that source itself, on either side. A check that corrects an
entry is held to the same: it answers a source by naming it in its evidence or its basis. How
much the old text had is recorded with the change, for whoever decides on it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from cayu.knowledge._evidence_view import (
    ALL_EVIDENCE,
    EvidenceEntryLoader,
    readable_evidence,
)
from cayu.knowledge._revision_rules import (
    _complete_revision_evidence,
    _copy_evidence_for_revision,
)
from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    EvidenceConfidence,
    capped_confidence_metadata,
    requested_confidence,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeEvidence, KnowledgeEvidenceRole

#: Where a model's change records how much spoke for and against the text it replaces.
EVIDENCE_CHANGE_KEY = "evidence_change"
#: Where the archive of an entry a model asked to retire names the sources it cited.
CONTRADICTED_BY = "contradicted_by"

_SUPPORTING = KnowledgeEvidenceRole.SUPPORTING
_CONTRADICTING = KnowledgeEvidenceRole.CONTRADICTING


@dataclass(frozen=True, slots=True)
class RatedConfidence:
    """A revision's confidence, and what its metadata keeps of how it was limited: nothing
    for one the application set itself."""

    confidence: float | None
    recorded: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ChangeEvidence:
    """The sources a change is written with: those its call cites and those it left
    unanswered. They belong to the revision it changes until copied (:func:`evidence_for`)."""

    rows: tuple[KnowledgeEvidence, ...]
    #: The rows whose source the writer may read. Only these are counted where the change is
    #: read: a source the writer can't see limits the confidence, and nothing names it.
    seen: tuple[KnowledgeEvidence, ...]
    #: How many of those the call left unanswered.
    carried: int
    #: How much of that the revision it changes had, and its confidence.
    before: dict[str, Any]
    #: ``None`` leaves the confidence to the ordinary rule for new text.
    rated: RatedConfidence | None = None

    def record(self) -> dict[str, Any]:
        """What the change keeps for :func:`evidence_change_note`."""

        after: dict[str, Any] = {
            "supporting": _count(self.seen, _SUPPORTING),
            "contradicting": _count(self.seen, _CONTRADICTING),
        }
        if self.rated is not None:
            after["confidence"] = self.rated.confidence
        return {EVIDENCE_CHANGE_KEY: {"before": self.before, "after": after, "kept": self.carried}}


def _count(rows: Iterable[KnowledgeEvidence], role: KnowledgeEvidenceRole) -> int:
    # Sources, not rows: one source recorded twice says the same thing once.
    return len({_source(item) for item in rows if item.role is role})


def _source(item: KnowledgeEvidence) -> tuple[str, str | None]:
    # Not the version: naming a newer one answers for the source as well.
    return item.source_type, item.source_id if item.source_id is not None else item.source_uri


def entry_loader(store: Any) -> EvidenceEntryLoader:
    """Loads entries as ``store``'s own scope may read them."""

    async def load(entry_id: str, revision: int | None) -> KnowledgeEntry | None:
        try:
            return await store.get_entry(
                entry_id, **({} if revision is None else {"revision": revision})
            )
        except (KeyError, PermissionError):
            return None

    return load


async def evidence_of(store: Any, entry: KnowledgeEntry, **scoped: Any) -> list[KnowledgeEvidence]:
    """All the evidence of ``entry``'s revision, or ``ValueError`` when it can't be read
    whole. ``scoped`` is the ``access_scope`` for a store that isn't bound to one."""

    try:
        found = await store.read_evidence(
            entry.id, revision=entry.revision, **ALL_EVIDENCE, **scoped
        )
    except NotImplementedError:
        # A store that keeps none.
        return []
    complete = _complete_revision_evidence(entry, found)
    if complete is None:
        raise ValueError(f"The evidence of {entry.id!r} couldn't be read whole.")
    return complete


async def change_evidence(
    store: Any,
    entry: KnowledgeEntry,
    cited: Sequence[KnowledgeEvidence] = (),
    *,
    answers: Callable[[KnowledgeEvidence], bool] | None = None,
    carry: bool = True,
) -> ChangeEvidence:
    """What a change of ``entry``'s revision that cites ``cited`` is written with.
    ``answers`` says of a source whether the change answers it without citing it. A retirement
    doesn't ``carry`` anything: the entry keeps its evidence when it is archived."""

    held = await evidence_of(store, entry)
    visible = await readable_evidence(held, entry_loader(store))
    shown = {item.id for item in visible}
    named = {_source(item) for item in cited}
    unanswered = [
        # It may point at a chunk of the text that goes.
        item.model_copy(update={"chunk_id": None})
        for item in held
        if carry
        and item.role is _CONTRADICTING
        and _source(item) not in named
        and not (answers is not None and answers(item))
    ]
    return ChangeEvidence(
        rows=(*cited, *unanswered),
        seen=(*cited, *(item for item in unanswered if item.id in shown)),
        carried=_count((item for item in unanswered if item.id in shown), _CONTRADICTING),
        before={
            "supporting": _count(visible, _SUPPORTING),
            "contradicting": _count(visible, _CONTRADICTING),
            "confidence": entry.confidence,
        },
    )


def confidence_asked_for(
    entry: KnowledgeEntry, requested: float | None, rule: EvidenceConfidence | None
) -> float | None:
    """The confidence to weigh for new text in place of ``entry``'s: what the call states,
    or else what was asked for the old text.

    ``None`` when nobody rated it, and for a confidence the application set itself, which a
    model's change doesn't touch. Without the application's ``rule`` nothing can be weighed,
    so only a confidence that was limited is kept, at most what it was; one that the old
    text's support had earned whole stays with that text.
    """

    limited = KNOWLEDGE_CONFIDENCE_METADATA_KEY in entry.metadata
    if entry.confidence is not None and not limited:
        return None
    asked = requested_confidence(entry) if requested is None and limited else requested
    if asked is None or rule is not None:
        return asked
    return asked if entry.confidence is not None and entry.confidence < asked else None


def rated_confidence(
    entry: KnowledgeEntry,
    change: ChangeEvidence,
    *,
    requested: float | None = None,
    rule: EvidenceConfidence | None = None,
    counted: int = 0,
) -> RatedConfidence | None:
    """The confidence of new text in place of ``entry``'s, as far as its evidence supports:
    the application's own as it is, else :func:`confidence_asked_for`, limited."""

    if entry.confidence is not None and KNOWLEDGE_CONFIDENCE_METADATA_KEY not in entry.metadata:
        return RatedConfidence(entry.confidence)
    asked = confidence_asked_for(entry, requested, rule)
    if asked is None:
        return None
    if rule is not None:
        highest = rule.highest(
            supporting=counted, contradicting=_count(change.rows, _CONTRADICTING)
        )
    else:
        assert entry.confidence is not None
        highest = entry.confidence
    return RatedConfidence(
        min(asked, highest),
        capped_confidence_metadata(
            asked,
            highest=highest,
            supporting=counted,
            contradicting=_count(change.seen, _CONTRADICTING),
        ),
    )


async def check_correction_evidence(
    store: Any, entry: KnowledgeEntry, *, named: str, basis: Iterable[tuple[str, str]]
) -> ChangeEvidence:
    """What a check's corrected text of ``entry`` is written with. The check answers the
    source its evidence is from (``named``, which has no kind) and those in its ``basis``.
    Once nothing contradicts the text, a confidence that was limited goes with the old one."""

    sources = set(basis)

    def answers(item: KnowledgeEvidence) -> bool:
        references = {item.source_id, item.source_uri} - {None}
        return named in references or any((item.source_type, one) in sources for one in references)

    change = await change_evidence(store, entry, answers=answers)
    limited = KNOWLEDGE_CONFIDENCE_METADATA_KEY in entry.metadata
    if limited and not _count(change.rows, _CONTRADICTING):
        return replace(change, rated=RatedConfidence(None))
    return replace(change, rated=rated_confidence(entry, change))


def evidence_for(
    entry: KnowledgeEntry, rows: Iterable[KnowledgeEvidence]
) -> list[KnowledgeEvidence]:
    """``rows`` as the evidence of ``entry``'s revision."""

    return _copy_evidence_for_revision(list(rows), entry=entry, previous_chunks=[], chunks=[])


def with_rating(entry: KnowledgeEntry, rated: RatedConfidence | None) -> KnowledgeEntry:
    if rated is None:
        return entry
    metadata = dict(entry.metadata)
    if rated.recorded is not None:
        metadata[KNOWLEDGE_CONFIDENCE_METADATA_KEY] = rated.recorded
    return KnowledgeEntry.model_validate(
        {**entry.model_dump(), "confidence": rated.confidence, "metadata": metadata}
    )


def carries_evidence(proposal: KnowledgeEntry) -> bool:
    """Whether ``proposal`` is a change written with a :class:`ChangeEvidence`."""

    from cayu.knowledge.corrections import KNOWLEDGE_CORRECTION_METADATA_KEY

    recorded = proposal.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    return isinstance(recorded, dict) and EVIDENCE_CHANGE_KEY in recorded


def rating_of(entry: KnowledgeEntry) -> RatedConfidence | None:
    """The rating a proposal was written with, for the revision it becomes."""

    recorded = entry.metadata.get(KNOWLEDGE_CONFIDENCE_METADATA_KEY)
    return RatedConfidence(entry.confidence, recorded) if isinstance(recorded, dict) else None


def beside(
    held: Iterable[KnowledgeEvidence], cited: Sequence[KnowledgeEvidence]
) -> list[KnowledgeEvidence]:
    """``held`` with ``cited``, where a source cited again on the same side replaces what was
    held of it: one source, at the version seen last."""

    again = {(item.role, _source(item)) for item in cited}
    return [*(item for item in held if (item.role, _source(item)) not in again), *cited]


def named_sources(rows: Iterable[KnowledgeEvidence]) -> list[dict[str, str | None]]:
    """``rows`` by name, for the archive of the entry they speak against."""

    named: list[dict[str, str | None]] = []
    for item in rows:
        kind, reference = _source(item)
        named.append({"kind": kind, "reference": reference, "version": item.source_revision})
    return sorted(named, key=lambda item: (str(item["kind"]), str(item["reference"])))


def same_sources(left: Iterable[KnowledgeEvidence], right: Iterable[KnowledgeEvidence]) -> bool:
    """Whether both name the same sources, at the same versions and on the same sides."""

    def named(rows: Iterable[KnowledgeEvidence]) -> set[tuple[object, ...]]:
        return {(item.role, *_source(item), item.source_revision) for item in rows}

    return named(left) == named(right)


def evidence_change_note(recorded: Any, *, retires: bool = False) -> str | None:
    """What a person deciding on a change should know about the evidence, in a sentence or
    two, from the record of a proposal or an edit; ``None`` when there is nothing to say."""

    change = recorded.get(EVIDENCE_CHANGE_KEY) if isinstance(recorded, Mapping) else None
    if not isinstance(change, Mapping):
        return None
    before, after, kept = change.get("before"), change.get("after"), change.get("kept")
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        return None
    had, has = _sides(before), _sides(after)
    if (had, has, before.get("confidence"), after.get("confidence")) == (None,) * 4:
        return None
    if retires:
        note = f"The entry has {had or 'no evidence for or against it'}{_sure(before)}."
        return note if has is None else f"{note} The agent cites {has}."
    note = (
        f"The old text had {had or 'no evidence for or against it'}{_sure(before)}; "
        f"the new text has {has or 'none'}{_sure(after)}."
    )
    if type(kept) is int and kept > 0:
        note += (
            " What the change didn't answer still speaks against it: "
            f"{_sources(kept)} against the old text."
        )
    return note


def _sources(number: int) -> str:
    return f"{number} source{'' if number == 1 else 's'}"


def _sides(counts: Mapping[str, Any]) -> str | None:
    parts = [
        f"{_sources(number)} {side}"
        for key, side in (("supporting", "for it"), ("contradicting", "against it"))
        if type(number := counts.get(key)) is int and number > 0
    ]
    return " and ".join(parts) or None


def _sure(counts: Mapping[str, Any]) -> str:
    confidence = counts.get("confidence")
    return f" (confidence {confidence:g})" if type(confidence) in (int, float) else ""
