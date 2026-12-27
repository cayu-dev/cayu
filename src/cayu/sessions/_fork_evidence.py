"""The events that prove how a fork was made.

Whoever writes a fork, checks one or prunes a fork's events reads this one list, so an
event a repeated request needs can't be written without being checked and kept.
"""

from __future__ import annotations

GRANT_RESET_EVENT_SUFFIX = ":targeted-tool-grants-reset"
SUCCESSOR_SEED_EVENT_SUFFIX = ":successor-seed"
#: Each of these events has the id of the ``session.forked`` event with a suffix.
FORK_EVIDENCE_EVENT_SUFFIXES = (GRANT_RESET_EVENT_SUFFIX, SUCCESSOR_SEED_EVENT_SUFFIX)


def fork_evidence_event_ids(
    fork_event_id: str, *, decision_event_id: str | None, seeded: bool
) -> tuple[str, ...]:
    """The ids of one fork's evidence, in the order they were written."""

    decided = () if decision_event_id is None else (decision_event_id,)
    suffixes = tuple(
        suffix
        for suffix in FORK_EVIDENCE_EVENT_SUFFIXES
        if seeded or suffix != SUCCESSOR_SEED_EVENT_SUFFIX
    )
    return (*decided, fork_event_id, *(f"{fork_event_id}{suffix}" for suffix in suffixes))
