"""Asking a person when an agent's recheck answered that it couldn't tell.

``KnowledgeChecks(ask_on_cannot_tell=True)`` raises one flag on the revision, for the
reason :data:`RECHECK_CANNOT_TELL_REASON`, whose text is what the recheck said. What the
model is shown for the entry stays the registry's ``unchecked``. The flag record decides,
not process memory: a revision is asked about once, and a person's answer stands for it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from typing import Any

from cayu.knowledge.flag_maintenance import KnowledgeFlagFinding
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    knowledge_flag_key,
    raise_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.notices import Notice, NoticeStore

_LOG = logging.getLogger(__name__)

#: The reason of the flag raised when an agent's recheck answered that it couldn't tell.
#: The registry owns it: no check may.
RECHECK_CANNOT_TELL_REASON = "recheck_cannot_tell"
#: That flag's title.
RECHECK_CANNOT_TELL_TITLE = "A recheck couldn't tell whether this still holds."


def _agent(check: Any) -> bool:
    # Imported here: the agent checks build on the checks module, which imports this one.
    from cayu.knowledge.agent_checks import AgentRecheck

    return isinstance(check.run, AgentRecheck)


def asks(checks: Any, check: Any, verdict: Any) -> bool:
    """Whether ``verdict`` asks a person: the registry asks, and an agent's recheck's model
    answered "can't tell" and said why (``evidence``, which nothing else carries)."""

    return (
        checks.ask_on_cannot_tell
        and verdict.outcome == "cannot_tell"
        and verdict.evidence is not None
        and _agent(check)
    )


def cannot_tell_finding(ref: KnowledgeRevisionRef, verdict: Any) -> KnowledgeFlagFinding:
    evidence = verdict.evidence
    return KnowledgeFlagFinding(
        ref=ref,
        reason=RECHECK_CANNOT_TELL_REASON,
        title=RECHECK_CANNOT_TELL_TITLE,
        text=f"{evidence.source} said: {evidence.summary}",
        audience=verdict.audience,
    )


async def may_ask(
    notices: NoticeStore, ref: KnowledgeRevisionRef, known: Iterable[KnowledgeFlag] | None
) -> bool:
    """Whether ``ref`` may be asked about: it has no such flag yet, or one that was
    resolved without a person answering it. An open flag is asked already, and one a
    person acknowledged stays their answer for the revision, resolved since or not.
    ``known`` is the revision's open and acknowledged flags as just read, when they were."""

    if known is not None and any(flag.reason == RECHECK_CANNOT_TELL_REASON for flag in known):
        return False
    current = await notices.get_notice(knowledge_flag_key(ref, RECHECK_CANNOT_TELL_REASON))
    return _askable(current)


def _askable(current: Notice | None) -> bool:
    return current is None or (current.status == "resolved" and current.acknowledged_at is None)


async def ask_about_cannot_tell(
    writer: NoticeWriter | None,
    notices: NoticeStore | None,
    ref: KnowledgeRevisionRef,
    verdict: Any,
    *,
    known: Iterable[KnowledgeFlag] | None = None,
) -> KnowledgeFlag | None:
    """Ask a person about ``ref`` when :func:`may_ask`, through ``writer`` (the notice
    store when ``None``); the flag raised, or the one already open (as read, nothing
    written), or ``None``. Nothing without a notice store to decide by; a failure is
    logged. Text and audience are written together."""

    if notices is None:
        return None
    try:
        listed = [flag for flag in known or () if flag.reason == RECHECK_CANNOT_TELL_REASON]
        if listed:
            return listed[0] if listed[0].status == "open" else None
        current = await notices.get_notice(knowledge_flag_key(ref, RECHECK_CANNOT_TELL_REASON))
        if current is not None and current.status == "open":
            # Asked by another use since this one read its flags: already open.
            return KnowledgeFlag(ref=ref, reason=RECHECK_CANNOT_TELL_REASON, notice=current)
        if not _askable(current):
            return None
        finding = cannot_tell_finding(ref, verdict)
        return await raise_knowledge_flag(
            writer if writer is not None else notices,
            ref,
            finding.reason,
            finding.title,
            text=finding.text,
            audience=finding.audience,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        _LOG.warning(
            "A recheck couldn't tell on %s@%d but no person could be asked: %s",
            ref.entry_id,
            ref.revision,
            type(error).__name__,
        )
        return None
