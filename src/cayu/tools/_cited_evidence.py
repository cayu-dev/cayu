"""The sources a model cites for and against a note, and the evidence they become."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    EvidenceConfidence,
    capped_confidence_metadata,
    requested_confidence,
)
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceRole,
    KnowledgeStatus,
)

#: An application's own test of a cited kept entry: whether it counts as support.
CountsAsEvidence = Callable[[KnowledgeEntry], bool | Awaitable[bool]]
#: Loads an entry (one exact revision, when given) as the session may read it, or ``None``.
CitedEntryLoader = Callable[[str, int | None], Awaitable[KnowledgeEntry | None]]

_ENTRY = "knowledge_revision"
# Kinds Cayu reads as its own records: retention keeps or detaches what they name.
_RUNTIME_KINDS = frozenset({_ENTRY, "session", "session_event", "tool", "artifact"})
_SIDES = (KnowledgeEvidenceRole.SUPPORTING, KnowledgeEvidenceRole.CONTRADICTING)

CITED_SOURCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "description": (
        "Either a knowledge entry (`entry_id` and the `revision` you read) or another source "
        "(`kind`, `reference` and `fingerprint`)."
    ),
    "properties": {
        "entry_id": {"type": "string", "minLength": 1, "pattern": "\\S"},
        "revision": {"type": "integer", "minimum": 1},
        "kind": {
            "type": "string",
            "minLength": 1,
            "pattern": "\\S",
            "description": "What sort of source: such as file, api_record or document.",
        },
        "reference": {
            "type": "string",
            "minLength": 1,
            "pattern": "\\S",
            "description": "Which one: a path, a name, a key or a URL.",
        },
        "fingerprint": {
            "type": "string",
            "minLength": 1,
            "pattern": "\\S",
            "description": "The version you saw: a commit, content hash, ETag or updated-at value.",
        },
    },
}


@dataclass(frozen=True)
class CitedSource:
    """One source on one side: a knowledge entry, or a kind and reference."""

    role: KnowledgeEvidenceRole
    kind: str
    reference: str
    version: str

    @property
    def is_entry(self) -> bool:
        return self.kind == _ENTRY


class CitedEntryUnreadable(Exception):
    """A cited entry doesn't exist at that revision, or the session may not read it."""

    def __init__(self, source: CitedSource) -> None:
        self.source = source
        super().__init__("A cited knowledge entry can't be read.")


def cited_sources(args: dict[str, Any]) -> tuple[CitedSource, ...]:
    """The checked ``supporting`` and ``contradicting`` arguments; ``ValueError`` if wrong."""

    cited: list[CitedSource] = []
    sides: dict[tuple[str, str], str] = {}
    for role in _SIDES:
        value = args.get(role.value)
        if value is None:
            continue
        if type(value) is not list:
            raise ValueError(f"Tool argument `{role.value}` must be a list.")
        for index, raw in enumerate(value):
            name = f"{role.value}[{index}]"
            source = _cited_source(role, raw, name)
            earlier = sides.get((source.kind, source.reference))
            if earlier == role.value:
                raise ValueError(f"Tool argument `{name}` names the same source again.")
            if earlier is not None:
                raise ValueError(
                    f"Tool argument `{name}` names a source that `{earlier}` names too; one "
                    "source can't both support and contradict a note."
                )
            sides[(source.kind, source.reference)] = role.value
            cited.append(source)
    return tuple(cited)


def _cited_source(role: KnowledgeEvidenceRole, raw: Any, name: str) -> CitedSource:
    if not isinstance(raw, dict):
        raise ValueError(f"Tool argument `{name}` must be an object.")
    if set(raw) == {"entry_id", "revision"}:
        revision = raw["revision"]
        if type(revision) is not int or not 0 < revision <= MAX_KNOWLEDGE_REVISION:
            raise ValueError(f"Tool argument `{name}.revision` must be a revision you read.")
        source = CitedSource(role, _ENTRY, raw["entry_id"], str(revision))
    elif set(raw) == {"kind", "reference", "fingerprint"}:
        source = CitedSource(role, raw["kind"], raw["reference"], raw["fingerprint"])
        if source.kind in _RUNTIME_KINDS or str(source.reference).startswith("cayu://"):
            raise ValueError(
                f"Tool argument `{name}` names one of Cayu's own records. Cite a knowledge "
                "entry by `entry_id` and `revision`; leave a session or artifact out."
            )
    else:
        raise ValueError(
            f"Tool argument `{name}` must have `entry_id` and `revision`, or `kind`, "
            "`reference` and `fingerprint`, and nothing else."
        )
    # The record's own rules bound each field.
    _evidence(source, entry_id="note", entry_revision=1, created_at=None)
    return source


def cited_evidence(cited: Sequence[CitedSource], entry: KnowledgeEntry) -> list[KnowledgeEvidence]:
    """The evidence of ``entry``'s revision. The same call and revision give the same records,
    so a repeated call can be told from its receipt."""

    return sorted(
        (
            _evidence(
                source,
                entry_id=entry.id,
                entry_revision=entry.revision,
                created_at=entry.updated_at,
            )
            for source in cited
        ),
        key=lambda item: item.id,
    )


def _evidence(
    source: CitedSource, *, entry_id: str, entry_revision: int, created_at: Any
) -> KnowledgeEvidence:
    # The source comes first in the id, so records sort alike under any entry id.
    evidence_id = (
        f"cited_{_digest(source.role.value, source.kind, source.reference)}"
        f"_{_digest(entry_id, entry_revision)}"
    )
    record: dict[str, Any] = {
        "id": evidence_id,
        "entry_id": entry_id,
        "entry_revision": entry_revision,
        "role": source.role,
        "source_type": source.kind,
        "source_id" if source.is_entry else "source_uri": source.reference,
        "source_revision": source.version,
    }
    if created_at is not None:
        record["created_at"] = created_at
    return KnowledgeEvidence.model_validate(record)


def _digest(*parts: object) -> str:
    return sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


async def supporting_sources_that_count(
    cited: Sequence[CitedSource],
    load: CitedEntryLoader,
    *,
    is_live: Callable[[KnowledgeEntry], bool],
    counts: CountsAsEvidence | None,
) -> int:
    """How many supporting sources count (see ``EvidenceConfidence``).

    Raises ``CitedEntryUnreadable`` for a cited entry the session can't read, on either
    side; whatever ``load`` and ``counts`` raise is raised too.
    """

    def supports(current: KnowledgeEntry | None, source: CitedSource) -> bool:
        return (
            current is not None
            and current.revision == int(source.version)
            and current.status is KnowledgeStatus.ACTIVE
            and is_live(current)
        )

    counted: list[CitedSource] = []
    for source in cited:
        if not source.is_entry:
            continue
        revision = int(source.version)
        current = await load(source.reference, None)
        exact = (
            current
            if current is None or current.revision == revision
            else await load(source.reference, revision)
        )
        if current is None or exact is None:
            raise CitedEntryUnreadable(source)
        if source.role is not KnowledgeEvidenceRole.SUPPORTING or not supports(current, source):
            continue
        if counts is not None:
            answer = counts(current)
            if inspect.isawaitable(answer):
                answer = await answer
            if type(answer) is not bool:
                raise TypeError("counts_as_evidence must return a boolean.")
            if not answer:
                continue
        counted.append(source)
    if counts is None:
        return len(counted)
    # The application's test may have taken a while, and an entry it said yes to may have
    # been revised or archived meanwhile.
    return sum([supports(await load(source.reference, None), source) for source in counted])


def entry_with_confidence(
    entry: KnowledgeEntry,
    requested: float | None,
    rule: EvidenceConfidence | None,
    *,
    cited: Sequence[CitedSource],
    counted: int,
) -> KnowledgeEntry:
    """``entry`` with the confidence asked for, or as much of it as its evidence supports."""

    if requested is None or rule is None:
        return entry
    contradicting = sum(c.role is KnowledgeEvidenceRole.CONTRADICTING for c in cited)
    highest = rule.highest(supporting=counted, contradicting=contradicting)
    return entry.model_copy(
        update={
            "confidence": min(requested, highest),
            "metadata": {
                **entry.metadata,
                KNOWLEDGE_CONFIDENCE_METADATA_KEY: capped_confidence_metadata(
                    requested,
                    highest=highest,
                    supporting=counted,
                    contradicting=contradicting,
                ),
            },
        }
    )


def entry_with_recorded_confidence(
    entry: KnowledgeEntry, requested: float | None, stored: KnowledgeEntry
) -> KnowledgeEntry:
    """``entry`` with the confidence its receipt keeps, for a repeated call.

    The entries it cites, and the application's numbers, may have changed since. A receipt
    of another confidence isn't this call's, so ``entry`` stays and won't match it.
    """

    if requested is None or requested_confidence(stored) != requested:
        return entry
    recorded = stored.metadata.get(KNOWLEDGE_CONFIDENCE_METADATA_KEY)
    update: dict[str, Any] = {"confidence": stored.confidence}
    if recorded is not None:
        update["metadata"] = {**entry.metadata, KNOWLEDGE_CONFIDENCE_METADATA_KEY: recorded}
    return entry.model_copy(update=update)


def confidence_note(entry: KnowledgeEntry) -> tuple[str, dict[str, Any]] | None:
    """What to tell the model when its note's confidence was lowered."""

    requested = requested_confidence(entry)
    if requested is None or entry.confidence is None or entry.confidence >= requested:
        return None
    recorded = entry.metadata[KNOWLEDGE_CONFIDENCE_METADATA_KEY]
    against = recorded["contradicting"]
    return (
        f"Its confidence is recorded as {entry.confidence:g}, not {requested:g}: "
        f"{recorded['supporting']} of the sources you cited for it count as support"
        + (f" and {against} contradict it." if against else ".")
        + " Only kept entries, cited at their current revision, can count.",
        {"recorded": entry.confidence, **recorded},
    )
