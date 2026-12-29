"""How the CLI prints the notes that a proposed merge was made from."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def merged_note_rows(notes: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    """Each note's heading and text. The heading names the note and says what a keep does to it,
    or how it differs from the one that was merged. The caller escapes both."""

    can_be_kept = not any(_differs(note) for note in notes)
    return [(_heading(note, can_be_kept), note.get("text") or "") for note in notes]


def _differs(note: dict[str, Any]) -> bool:
    return bool(note.get("changed")) or note.get("current_revision") is None


def _heading(note: dict[str, Any], can_be_kept: bool) -> str:
    named = f"{note.get('entry_id')} revision {note.get('revision')}"
    title = f" ({note['title']})" if isinstance(note.get("title"), str) else ""
    if note.get("withheld"):
        return (
            f"Merges {named}: changed since, and you may not read it as it is now, so the merge "
            "can't be kept, only dropped"
        )
    if note.get("current_revision") is None:
        return f"Merges {named}: it can't be read any more, so the merge can't be kept"
    if note.get("changed"):
        return (
            f"Merges {named}{title}: now revision {note['current_revision']}, "
            f"{note.get('status')}, so the merge can't be kept"
        )
    if not can_be_kept:
        return f"Merges {named}{title}: unchanged"
    kept = "a keep archives it" if note.get("kept") == "archives" else "a keep leaves it as it is"
    return f"Merges {named}{title}: {kept}"
