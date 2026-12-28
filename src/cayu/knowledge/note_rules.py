"""What an application may refuse of the notes a model proposes, checked as a note is written.

``KnowledgeNoteRules`` says when a new note is too close to one already kept or pending, or
turned down by a reviewer if the application asks for that too (``SimilarNoteRule``), and how many notes may wait for review (``PendingNoteCap``).
``KnowledgeStore.publish_entry_revision(note_rules=...)`` checks them in the transaction
that writes the note, so of two notes written at once the second sees the first. A refused
note raises ``KnowledgeNoteRefused`` and nothing is written. ``RememberKnowledgePolicy``
is where an application sets them for ``remember_knowledge``.

A note is measured only against entries its writer may read. An entry outside that scope
neither refuses a note, nor counts toward a cap, nor is mentioned. ``SimilarNoteRule(
rejected=True)`` adds one thing to that scope: the proposals a reviewer turned down, among
the entries it admits in every other respect.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import zip_longest
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, field_validator

from cayu._validation import canonical_durable_json_bytes, require_clean_nonblank
from cayu.knowledge._revision_rules import _records_a_rejection, merges_entries
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus, KnowledgeVisibility
from cayu.knowledge.scopes import KnowledgeAccessScope, knowledge_review_scope
from cayu.knowledge.similarity import (
    KnowledgeComparable,
    _jaccard,
    _unit_threshold,
    knowledge_words,
)

_LIVE = (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING)
_ANY_WORD = re.compile(r"\w+")


#: How one entry matched a note: least is closest, and of equals a kept one comes first, then
#: a pending one. ``(-score, its place in _STANDING, its id, its status)``
_Match = tuple[float, int, str, str]
_STANDING = (*_LIVE, KnowledgeStatus.ARCHIVED)


def _match(score: float, entry_id: str, status: str) -> _Match:
    return (score, _STANDING.index(KnowledgeStatus(status)), entry_id, status)


def _same_words(words: list[str], text: str) -> bool:
    found = (word[0] for word in _ANY_WORD.finditer(text.casefold()))
    return all(a == b for a, b in zip_longest(words, found))


def _names(value: object, field: str) -> tuple[str, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Iterable):
        raise ValueError(f"`{field}` must be a list of strings.")
    names = []
    for index, item in enumerate(value):
        if type(item) is not str:
            raise ValueError(f"`{field}[{index}]` must be a string.")
        names.append(require_clean_nonblank(item, f"{field}[{index}]"))
    return tuple(dict.fromkeys(names))


class SimilarNoteRule(BaseModel):
    """Refuse a new note whose words overlap a kept or pending entry's.

    The overlap is ``LexicalKnowledgeSimilarity``'s: the share of words of four or more
    letters, in title and text, that two entries have in common. The same words in the same
    order always count as the same note. There is no default threshold: Cayu's own
    (``DEFAULT_WORD_OVERLAP_THRESHOLD``) groups notes for a person who still decides, and a
    refusal has nobody to correct it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    #: Overlap of words, above 0 and at most 1, from which a note is refused.
    word_threshold: float
    #: Label keys whose values the two must share, such as ``("module", "repository")``. A
    #: note without one of them is compared with the entries that lack it too.
    scope_labels: tuple[str, ...] = ()
    #: Compare only with entries of these kinds, or with ``"same"`` only with entries of the
    #: kind the note is written with; ``None`` compares with every kind.
    kinds: tuple[str, ...] | Literal["same"] | None = None
    #: Compare with the proposals a reviewer turned down as well, so one doesn't come back in
    #: other words. They are never trimmed, so what a check reads grows with them;
    #: ``scope_labels`` narrows it. An entry archived after it was kept doesn't count.
    rejected: StrictBool = False

    @field_validator("word_threshold", mode="before")
    @classmethod
    def validate_threshold(cls, value: Any) -> float:
        return _unit_threshold(value, "word_threshold")

    @field_validator("scope_labels", mode="before")
    @classmethod
    def copy_scope_labels(cls, value: object) -> tuple[str, ...]:
        return _names(value, "scope_labels")

    @field_validator("kinds", mode="before")
    @classmethod
    def copy_kinds(cls, value: object) -> object:
        if value is None or value == "same":
            return value
        kinds = _names(value, "kinds")
        if not kinds:
            raise ValueError("`kinds` cannot be empty; leave it out to compare every kind.")
        return kinds

    def scores(
        self, note: KnowledgeEntry, rows: Iterable[tuple[str, str, str | None, str]]
    ) -> Iterator[_Match | None]:
        """How each of ``rows``, as ``(id, status, title, text)``, matches ``note``, or
        ``None``. Holds one row at a time."""

        subject = knowledge_words(KnowledgeComparable(text=note.text, title=note.title))
        words = _ANY_WORD.findall(note.text.casefold())
        for entry_id, status, title, text in rows:
            score = (
                1.0
                if _same_words(words, text)
                else _jaccard(subject, knowledge_words(KnowledgeComparable(text=text, title=title)))
            )
            yield None if score < self.word_threshold else _match(-score, entry_id, status)


class PendingNoteCap(BaseModel):
    """At most ``most`` notes waiting for review among those with the same label values.

    ``PendingNoteCap(labels=("module",), most=5)`` lets five wait per module, whatever other
    labels they carry; no ``labels`` caps the whole namespace. Entries that lack a named
    label are counted together, so leaving a label off finds a cap of its own. Every pending
    entry its writer may read counts, whatever its kind and whoever proposed it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    labels: tuple[str, ...] = ()
    most: StrictInt

    @field_validator("labels", mode="before")
    @classmethod
    def copy_labels(cls, value: object) -> tuple[str, ...]:
        return _names(value, "labels")

    @field_validator("most")
    @classmethod
    def validate_most(cls, value: int) -> int:
        if value < 1:
            raise ValueError("`most` must be a positive integer.")
        return value


class KnowledgeNoteRules(BaseModel):
    """The rules one write is checked against; empty ones check nothing."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    similar: SimilarNoteRule | None = None
    pending_caps: tuple[PendingNoteCap, ...] = ()

    def __bool__(self) -> bool:
        return self.similar is not None or bool(self.pending_caps)


class KnowledgeNoteRefused(ValueError):
    """A store refused a note under its ``KnowledgeNoteRules``; nothing was written.

    ``similar`` names the closest entry (``entry_id``, its ``status`` and the ``score``);
    ``pending_cap`` gives the ``cap`` that is full. Neither carries an entry's text.
    """

    def __init__(
        self,
        reason: Literal["similar", "pending_cap"],
        *,
        entry_id: str | None = None,
        status: KnowledgeStatus | None = None,
        score: float | None = None,
        cap: PendingNoteCap | None = None,
    ) -> None:
        self.reason = reason
        self.entry_id = entry_id
        self.status = status
        self.score = score
        self.cap = cap
        super().__init__(
            f"The note repeats knowledge entry {entry_id!r}."
            if reason == "similar"
            else "As many notes as may wait for review already do."
        )


@dataclass(frozen=True)
class _NoteCheck:
    """One rule applied to one note: which entries to read, and what they decide."""

    note: KnowledgeEntry
    #: Each label key of the rule with the note's value, or ``None`` where it has none.
    labels: tuple[tuple[str, str | None], ...]
    statuses: tuple[KnowledgeStatus, ...]
    similar: SimilarNoteRule | None = None
    cap: PendingNoteCap | None = None
    #: Whether the note's own entry is compared too, if its current revision was turned down.
    own_entry: bool = False

    @property
    def rejected(self) -> bool:
        """Whether archived entries count, those a reviewer turned down and no others."""

        return KnowledgeStatus.ARCHIVED in self.statuses

    def reads_through(self, scope: KnowledgeAccessScope) -> KnowledgeAccessScope:
        """The scope the entries are read with, for a writer who reads through ``scope``."""

        return knowledge_review_scope(scope) if self.rejected else scope

    @property
    def visibilities(self) -> list[KnowledgeVisibility] | None:
        return None if self.similar is None else [self.note.visibility]

    @property
    def kinds(self) -> list[str] | None:
        if self.similar is None or self.similar.kinds is None:
            return None
        return [self.note.kind] if self.similar.kinds == "same" else list(self.similar.kinds)

    @property
    def present_labels(self) -> dict[str, str]:
        return {key: value for key, value in self.labels if value is not None}

    @property
    def absent_labels(self) -> tuple[str, ...]:
        return tuple(key for key, value in self.labels if value is None)

    @property
    def lock_identity(self) -> str:
        """The same for every note that must be checked after this one is written."""

        material = [self.note.namespace, [list(item) for item in sorted(self.labels)]]
        return sha256(canonical_durable_json_bytes(material, "knowledge note group")).hexdigest()

    def holds(self, entry: KnowledgeEntry, now: datetime) -> bool:
        """Whether ``entry`` counts in the note's group, whatever its kind. An archived one
        counts only if its store finds too that a reviewer turned it down."""

        return (
            entry.namespace == self.note.namespace
            and entry.status in self.statuses
            and (
                entry.status is not KnowledgeStatus.ARCHIVED
                or (_records_a_rejection(entry) and not merges_entries(entry))
            )
            and (entry.expires_at is None or entry.expires_at > now)
            and (self.visibilities is None or entry.visibility in self.visibilities)
            and all(entry.labels.get(key) == value for key, value in self.labels)
        )

    def closest(
        self, rows: Iterable[tuple[str, str, str | None, str]], best: _Match | None = None
    ) -> _Match | None:
        """The closest match among ``rows`` and ``best``, reading one row at a time."""

        assert self.similar is not None
        for match in self.similar.scores(self.note, rows):
            if match is not None and (best is None or match < best):
                best = match
        return best

    def require_none(self, best: _Match | None) -> None:
        if best is not None:
            score, _, entry_id, status = best
            raise KnowledgeNoteRefused(
                "similar", entry_id=entry_id, status=KnowledgeStatus(status), score=-score
            )

    def require_room(self, waiting: int) -> None:
        assert self.cap is not None
        if waiting >= self.cap.most:
            raise KnowledgeNoteRefused("pending_cap", cap=self.cap)


def proposes_rejected_again(rules: KnowledgeNoteRules, previous: KnowledgeEntry) -> bool:
    """Whether a note over ``previous`` brings back what a reviewer turned down, which
    ``rules`` compare.

    The writer often may not change that entry any more: an agent's scope rarely admits
    archived ones. The stores check the rules before they say so, since the refusal tells
    the writer what happened and the denial doesn't.
    """

    return rules.similar is not None and rules.similar.rejected and _records_a_rejection(previous)


def note_checks(
    rules: KnowledgeNoteRules,
    note: KnowledgeEntry,
    previous: KnowledgeEntry | None,
    *,
    now: datetime,
) -> list[_NoteCheck]:
    """What ``rules`` ask about writing ``note`` over ``previous`` (its current revision).

    Only what the write adds is checked: a note that is already live with this text is not
    compared again, and one that already waits in a cap's group takes no further place in
    it. An archived, deleted or expired entry proposed again is a new note to both; with
    ``SimilarNoteRule(rejected=True)`` one a reviewer turned down is compared with itself.
    """

    def check(keys: tuple[str, ...], statuses: tuple[KnowledgeStatus, ...], **rule: Any):
        labels = tuple((key, note.labels.get(key)) for key in keys)
        return _NoteCheck(note=note, labels=labels, statuses=statuses, **rule)

    checks: list[_NoteCheck] = []
    if rules.similar is not None and note.status in _LIVE:
        again = previous is not None and proposes_rejected_again(rules, previous)
        similar = check(
            rules.similar.scope_labels,
            _STANDING if rules.similar.rejected else _LIVE,
            similar=rules.similar,
            own_entry=again,
        )
        if (
            previous is None
            or again
            or previous.text != note.text
            or (rules.similar.kinds == "same" and previous.kind != note.kind)
            or not similar.holds(previous, now)
        ):
            checks.append(similar)
    if note.status is KnowledgeStatus.PENDING:
        for cap in rules.pending_caps:
            capped = check(cap.labels, (KnowledgeStatus.PENDING,), cap=cap)
            if previous is None or not capped.holds(previous, now):
                checks.append(capped)
    return checks
