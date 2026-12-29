"""How sure a model may say it is of a note, by the evidence it cites.

Give ``RememberKnowledgePolicy`` an ``EvidenceConfidence`` and the ``confidence`` a model
states for a note is lowered to what the note's evidence supports. The application chooses
the numbers; without one, a stated confidence is stored as given.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from cayu._validation import require_finite
from cayu.knowledge.records import KnowledgeEntry

#: The entry metadata key that says which confidence was asked for and what the evidence
#: supported, on an entry written under an ``EvidenceConfidence``.
KNOWLEDGE_CONFIDENCE_METADATA_KEY = "cayu:confidence"


class EvidenceConfidence(BaseModel):
    """The highest confidence a note may have, by the evidence cited for and against it.

    ``levels[n]`` is the highest with ``n`` supporting sources that count, so ``levels[0]``
    is for a note that cites none; the last holds for more. ``contradicted`` is the highest
    once any cited source contradicts the note, however many support it.

    A supporting source counts when it is a kept entry, still at the revision cited, and
    ``RememberKnowledgeTool(counts_as_evidence=...)`` says yes, if given. A kind and
    reference that the model names are recorded but never raise the confidence, since
    nothing checks them. Every contradicting source lowers it. The entries are read just
    before the note is built: one revised between that and the write still counts.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    levels: tuple[float, ...]
    contradicted: float

    @field_validator("levels", mode="before")
    @classmethod
    def validate_levels(cls, value: object) -> tuple[float, ...]:
        if not isinstance(value, list | tuple) or not value:
            raise ValueError("`levels` must be a non-empty list of numbers.")
        levels = tuple(unit_confidence(item, f"levels[{i}]") for i, item in enumerate(value))
        if list(levels) != sorted(levels):
            raise ValueError("`levels` cannot fall as supporting sources are added.")
        return levels

    @field_validator("contradicted", mode="before")
    @classmethod
    def validate_contradicted(cls, value: object) -> float:
        return unit_confidence(value, "contradicted")

    def highest(self, *, supporting: int, contradicting: int) -> float:
        """The highest confidence with this many sources that count."""

        level = self.levels[min(supporting, len(self.levels) - 1)]
        return min(level, self.contradicted) if contradicting else level


def unit_confidence(value: Any, name: str) -> float:
    """``value`` as a confidence from 0.0 to 1.0, or ``ValueError``."""

    if type(value) not in (int, float):
        raise ValueError(f"`{name}` must be a number.")
    number = require_finite(float(value), name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"`{name}` must be between 0.0 and 1.0.")
    return number


def capped_confidence_metadata(
    requested: float, *, highest: float, supporting: int, contradicting: int
) -> dict[str, Any]:
    """What an entry's metadata keeps beside its confidence."""

    return {
        "requested": requested,
        "highest": highest,
        "supporting": supporting,
        "contradicting": contradicting,
    }


def requested_confidence(entry: KnowledgeEntry) -> float | None:
    """The confidence the writer asked for: the entry's own, unless it was lowered."""

    recorded = entry.metadata.get(KNOWLEDGE_CONFIDENCE_METADATA_KEY)
    if isinstance(recorded, dict) and type(recorded.get("requested")) in (int, float):
        return float(recorded["requested"])
    return entry.confidence


def lowered_from(entry: KnowledgeEntry) -> float | None:
    """The confidence asked for, when the evidence lowered it to the entry's own."""

    requested = requested_confidence(entry)
    if entry.confidence is None or requested is None or not entry.confidence < requested <= 1:
        return None
    return requested


def confidence_for_new_text(entry: KnowledgeEntry) -> dict[str, Any]:
    """The ``confidence`` and ``metadata`` of a revision that rebuilds ``entry``'s text.

    Such a revision has none of the evidence, so a confidence that the evidence limited
    goes with it. One that the application set itself carries over.
    """

    metadata = dict(entry.metadata)
    if metadata.pop(KNOWLEDGE_CONFIDENCE_METADATA_KEY, None) is None:
        return {"confidence": entry.confidence, "metadata": metadata}
    return {"confidence": None, "metadata": metadata}


__all__ = [
    "KNOWLEDGE_CONFIDENCE_METADATA_KEY",
    "EvidenceConfidence",
    "confidence_for_new_text",
    "requested_confidence",
]
