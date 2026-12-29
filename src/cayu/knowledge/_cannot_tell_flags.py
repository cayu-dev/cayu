"""Asking a person when an agent's recheck answered that it couldn't tell.

``KnowledgeChecks(ask_on_cannot_tell=True)`` raises one flag on the revision, for the
reason :data:`RECHECK_CANNOT_TELL_REASON`, whose text is what the recheck said. What the
model is shown for the entry stays the registry's ``unchecked``. The flag record decides,
not process memory: a revision is asked about once, and a person's answer stands for it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cayu._task_wait import (
    _consume_detached_task_outcome,
    await_shielded_task_outcome,
    restore_task_cancellation_requests,
)
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    StoreFlags,
    knowledge_flag,
    knowledge_flag_store_id,
    resolve_knowledge_flag,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
from cayu.notices import Notice, NoticeStore

if TYPE_CHECKING:
    from cayu.knowledge.flag_maintenance import KnowledgeFlagFinding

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
    from cayu.knowledge.flag_maintenance import KnowledgeFlagFinding

    evidence = verdict.evidence
    return KnowledgeFlagFinding(
        ref=ref,
        reason=RECHECK_CANNOT_TELL_REASON,
        title=RECHECK_CANNOT_TELL_TITLE,
        text=f"{evidence.source} said: {evidence.summary}",
        audience=verdict.audience,
    )


async def may_ask(
    flags: StoreFlags,
    ref: KnowledgeRevisionRef,
    known: Iterable[KnowledgeFlag] | None,
) -> bool:
    """Whether ``ref`` may be asked about in ``flags``' store: it has no such flag yet, or
    one that was resolved without a person answering it. An open flag is asked already,
    and one a person acknowledged stays their answer for the revision, resolved since or
    not; the question raised before questions named their store counts too. ``known`` is
    the revision's open and acknowledged flags as just read, when they were; another
    store's are not this store's."""

    if known is not None and any(
        flag.reason == RECHECK_CANNOT_TELL_REASON and flags.owns(flag) for flag in known
    ):
        return False
    return all(
        _askable(current) for current in await flags.notices_for(ref, RECHECK_CANNOT_TELL_REASON)
    )


def _askable(current: Notice) -> bool:
    return current.status == "resolved" and current.acknowledged_at is None


def reviewable(entry: object, ref: KnowledgeRevisionRef) -> bool:
    return (
        isinstance(entry, KnowledgeEntry)
        and entry.id == ref.entry_id
        and entry.revision == ref.revision
        and entry.status is KnowledgeStatus.ACTIVE
    )


def _nothing(flag: KnowledgeFlag, *, asked_now: bool) -> None:
    pass


async def publish_question(
    flags: StoreFlags,
    finding: KnowledgeFlagFinding,
    read: Callable[[str], Awaitable[Any]],
    review: Callable[[str], Awaitable[Any]] | None = None,
    *,
    saw: Callable[..., None] = _nothing,
) -> KnowledgeFlag | None:
    """The knowledge reader and notice writer may be in different stores or processes.

    Skip a verdict already out of date. If the edit's settlement ran before the write
    committed, the read after it sees the change and settles the question here. A later
    edit sees the committed question itself. A writer may commit even when cancelled.
    ``saw`` is told of the question as soon as it is written, and when it is settled here.
    """
    ref = finding.ref
    if not reviewable(await read(ref.entry_id), ref):
        return None

    async def verify() -> bool:
        entry = await read(ref.entry_id)
        if entry is None and review is not None:
            # A normal reader may lose sight of an entry as soon as it is archived.
            entry = await review(ref.entry_id)
        current = reviewable(entry, ref)
        # An inaccessible entry isn't proof it changed. Don't settle another reader's
        # question on that evidence. The maintenance pass can also check for deletion.
        if not current and isinstance(entry, KnowledgeEntry) and entry.id == ref.entry_id:
            settled = await flags.resolve(ref, finding.reason)
            if settled is not None:
                saw(settled, asked_now=True)
        return current

    async def finish(write_error: BaseException | None = None) -> bool:
        # Imported here because at_use builds on the checks that ask this question.
        from cayu.knowledge.at_use import DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS

        # After cancellation allow one flag lookup window to check and settle the write.
        # Cancellation can reach the writer first or arrive while we wait for the read.
        limit = DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS
        task = asyncio.create_task(verify())
        outcome = await await_shielded_task_outcome(
            task,
            timeout_s=limit if isinstance(write_error, asyncio.CancelledError) else None,
            timeout_after_cancellation_s=limit,
        )
        if outcome.timed_out:
            task.cancel()
            task.add_done_callback(_consume_detached_task_outcome)
        restore_task_cancellation_requests(
            outcome.cancellation_requests_consumed, cancellation=outcome.cancellation
        )
        if outcome.timed_out or (outcome.error is not None and write_error is not None):
            _LOG.warning(
                "The question about %s@%d may need the flag pass to settle it: %s",
                ref.entry_id,
                ref.revision,
                "verification timed out" if outcome.timed_out else type(outcome.error).__name__,
            )
        if write_error is not None:
            return False  # The caller re-raises the original write failure.
        if outcome.cancellation is not None:
            raise outcome.cancellation
        if outcome.error is not None:
            # The question is written, and nothing says that the entry changed since.
            _LOG.warning(
                "The question about %s@%d was asked but the entry couldn't be read again: %s",
                ref.entry_id,
                ref.revision,
                type(outcome.error).__name__,
            )
            return True
        return bool(outcome.result)

    try:
        flag = await flags.raise_flag(
            ref,
            finding.reason,
            finding.title,
            text=finding.flag_text,
            severity=finding.severity,
            audience=finding.audience,
        )
    except BaseException as error:
        # A failed write may have committed. Its cancellation or failure must survive
        # even if the follow-up read fails too.
        await finish(error)
        raise
    saw(flag, asked_now=True)
    return flag if await finish() else None


async def ask_about_cannot_tell(
    writer: NoticeWriter | None,
    notices: NoticeStore | None,
    ref: KnowledgeRevisionRef,
    verdict: Any,
    *,
    knowledge: Any,
    known: Iterable[KnowledgeFlag] | None = None,
    saw: Callable[..., None] = _nothing,
) -> None:
    """Ask a person about ``ref`` when :func:`may_ask`, through ``writer`` (the notice
    store when ``None``). ``saw`` is told of the open question as soon as it is known, and
    whether this call raised it (``asked_now``); one that was open already is not written
    again. Nothing without a notice store to decide by; a failure is logged. Text and
    audience are written together."""

    if notices is None:
        return
    try:
        flags = await StoreFlags.of(notices, knowledge, writer=writer)
        listed = [
            flag
            for flag in known or ()
            if flag.reason == RECHECK_CANNOT_TELL_REASON and flags.owns(flag)
        ]
        if listed:
            if listed[0].status == "open":
                saw(listed[0], asked_now=False)
            return
        # An open one that was found holds, even if another key couldn't be read.
        questions, failed = await flags.notices_found(ref, RECHECK_CANNOT_TELL_REASON)
        for current in questions:
            if current.status == "open":
                # Asked by another use since this one read its flags: already open.
                already = knowledge_flag(current)
                if already is not None:
                    saw(already, asked_now=False)
                return
        if failed is not None:
            raise failed
        if not all(_askable(current) for current in questions):
            return
        await publish_question(
            flags,
            cannot_tell_finding(ref, verdict),
            knowledge.get_entry,
            getattr(knowledge, "get_review_entry", None),
            saw=saw,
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


@dataclass(frozen=True)
class CannotTellSettlement:
    """Resolves the question asked about a revision its entry has just left (a new
    revision, archived) through ``writer``, as the flag maintenance pass would later: it
    leaves the inbox, and with the application as the writer a session waiting on it wakes
    at once. Open and acknowledged flags alike, as the pass resolves both."""

    notices: NoticeStore
    writer: NoticeWriter

    async def __call__(self, ref: KnowledgeRevisionRef, store: object) -> None:
        """Call once the change is durable, with the store the entry changed in (or the
        reader it changed through). A read per key, and a write only when there is a
        question; never raises but for cancellation: the pass settles what this didn't.
        The question raised in that store, and one raised before questions named their
        store, are settled."""

        try:
            flags = await StoreFlags.of(self.notices, store, writer=self.writer)
            for current in await flags.notices_for(ref, RECHECK_CANNOT_TELL_REASON):
                if current.status != "resolved":
                    # Each key as it is: the unnamed question and this store's alike.
                    await resolve_knowledge_flag(
                        flags.writer,
                        ref,
                        RECHECK_CANNOT_TELL_REASON,
                        store_id=knowledge_flag_store_id(current.key),
                        reader=flags.notices,
                    )
        except Exception as error:
            _LOG.warning(
                "The question about %s@%d stays until the flag pass settles it: %s",
                ref.entry_id,
                ref.revision,
                type(error).__name__,
            )


def cannot_tell_settlement(
    notices: NoticeStore | None, writer: NoticeWriter | None = None, checks: Any = None
) -> CannotTellSettlement | None:
    """The settlement for questions kept in ``notices``, or ``None`` when there can be
    none: no notice store, or ``checks`` that don't ask (``ask_on_cannot_tell``). Without
    ``checks`` (a local store) each settled revision costs that one read."""

    if notices is None or (checks is not None and not checks.ask_on_cannot_tell):
        return None
    return CannotTellSettlement(notices, notices if writer is None else writer)
