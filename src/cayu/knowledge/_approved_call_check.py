"""Whether an approved call may still run, given the knowledge it rests on.

A call that waited for approval has a record of the knowledge it rests on
(``cayu.knowledge.reliance``). Two reads of that record decide whether it runs once
approved:

- When a person approves it, the runtime reads how that knowledge stands, the same read
  the approval card shows, and keeps the doubts it found (a flag, a newer revision, a
  retired or missing entry) as the doubts the approval covers. They go under a checkpoint
  key of their own (``KNOWLEDGE_COVERAGE_CHECKPOINT_KEY``), in the same write that records
  the decision, so a worker that picks the call up later reads the same answer.
- When the approved call is dispatched, after its hooks and before its last authority
  checks, the runtime reads it again. A doubt the approval didn't cover stops the call
  before it runs: the call ends with an error naming those doubts, and no effect intent
  is begun for it. The run goes on. If the model proposes the call again, the usual
  approval policy decides whether it waits for approval, and a card then shows the
  doubts.

Only a doubt the approval didn't cover stops the call. When the answer may be
incomplete (the record says so, a store or the notice store can't be read now, or the
approval kept no doubts to compare with), the call runs and its terminal event names
what was missing (``knowledge_check_incomplete``).

A person may approve a call without being allowed to see all the knowledge it rests on.
Their approval still covers every doubt standing then: one they can't see would
otherwise stop each new proposal, with nobody shown why. The record says that something
was withheld from them, and the call's terminal event says so in place of any other
reason (``withheld_from_approver``). Anyone who reads the session reads its events and
results, so a call such a person approved is stopped without naming the doubt.

A person who sends what their card showed (``knowledge_seen``) approves only that. After
the read that says what the approval covers, their card is read once more, with their own
access, so nothing covered is newer than what is compared. One that differs, or that can't
be read, refuses the approval (``KnowledgeChangedSinceSeen``) with the call still waiting. Without it an approval covers what stands when it is given, seen or not.

A doubt raised after the approval's read and before its write is not covered, so it
stops the call. A call approved by a release that kept no covered doubts runs, marked
``coverage_unrecorded``: nothing says who approved it or what they were shown.

Every read is bounded by a deadline the work already has: at the approval, the one the
continuation runs under; at dispatch, the call's own time limit. What isn't read by
then leaves the answer incomplete.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from cayu.knowledge.reliance import (
    KnowledgeRelianceNow,
    knowledge_reliance_from_checkpoint,
    knowledge_reliance_now,
    knowledge_relied_on,
)
from cayu.tools.base import ToolResult

_LOG = logging.getLogger(__name__)

#: The checkpoint key the covered doubts are kept under, beside the resolution intent.
#: A key of its own, not a field of the intent: that model refuses fields it doesn't
#: know, and a release rolled back to would refuse the claimed approval.
KNOWLEDGE_COVERAGE_CHECKPOINT_KEY = "approval_resolution_knowledge"

#: What the terminal event of a call that ran on an incomplete answer names.
KNOWLEDGE_CHECK_INCOMPLETE_FIELD = "knowledge_check_incomplete"

#: The reason named there when part of the knowledge was withheld from the approver.
WITHHELD_FROM_APPROVER = "withheld_from_approver"

#: The ``error`` of the result a stopped call ends with.
KNOWLEDGE_CHANGED_ERROR = "knowledge_changed_since_approval"


class KnowledgeChangedSinceSeen(RuntimeError):
    """An approval named what its approver was shown, and that isn't what stands now."""

    def __init__(self) -> None:
        super().__init__(
            "What this call rests on is not what you were shown when you decided. "
            "Nothing was approved: read it again, then decide."
        )


class KnowledgeDoubt(BaseModel):
    """One doubt on one revision: ``replaced``, ``retired``, ``not_found``, or
    ``flag:<reason>`` for an open flag."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    store_id: str | None
    entry_id: str
    revision: StrictInt = Field(ge=1)
    doubt: str
    #: For ``replaced``, the revision that replaced it, so a note replaced again after
    #: the approval is a doubt the approval didn't cover.
    current_revision: StrictInt | None = None


class KnowledgeCoverage(BaseModel):
    """The doubts one approval covered, read when it was given."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    approval_id: str
    covered: tuple[KnowledgeDoubt, ...]
    #: Whether that read was complete; ``incomplete_because`` says why not.
    complete: bool
    incomplete_because: tuple[str, ...] = ()
    #: Whether the approver's access to knowledge is limited, so nothing about a doubt
    #: may be written where they read it.
    approver_limited: bool = False
    #: Whether part of what the call rests on was withheld from the approver.
    withheld: bool = False


def knowledge_doubts(now: KnowledgeRelianceNow) -> tuple[KnowledgeDoubt, ...]:
    """The doubts standing on the revisions of ``now``. A revision whose store can't be
    read here is no doubt: nothing about it is known, and the answer says it is
    incomplete."""

    doubts: dict[KnowledgeDoubt, None] = {}
    for revision in now.revisions:
        kinds: list[str] = (
            [revision.state] if revision.state in {"replaced", "retired", "not_found"} else []
        )
        kinds.extend(f"flag:{reason}" for reason in revision.flags)
        for kind in kinds:
            doubt = KnowledgeDoubt(
                store_id=revision.store_id,
                entry_id=revision.entry_id,
                revision=revision.revision,
                doubt=kind,
                current_revision=revision.current_revision if kind == "replaced" else None,
            )
            doubts[doubt] = None
    return tuple(doubts)


async def approval_knowledge_coverage(
    app: Any,
    session_id: str,
    approval_id: str,
    withheld_from_approver: Callable[[KnowledgeRelianceNow], Awaitable[bool]] | None = None,
    within_seconds: float | None = None,
    as_seen_by_approver: Callable[[], Awaitable[bool]] | None = None,
) -> dict[str, Any] | None:
    """The covered-doubts record to write with the approval of ``approval_id``, or
    ``None`` when the call isn't waiting or rests on no record. A read that fails covers
    nothing, so any doubt at dispatch stops the call.

    ``withheld_from_approver`` comes from the route a person of limited access approved
    through and says, of the same read, whether part of it is withheld from them;
    ``None`` when nothing is. When it can't say, part of it counts as withheld.

    ``within_seconds`` is what the approval's own deadline leaves; what isn't read by
    then isn't covered (see ``knowledge_reliance_now``).

    ``as_seen_by_approver`` reads the approver's card again and says whether it is what
    they were shown. When it isn't, or nothing can say, as when the call has no record,
    ``KnowledgeChangedSinceSeen`` is raised."""

    limited = withheld_from_approver is not None
    started = asyncio.get_running_loop().time()

    try:
        now = await knowledge_relied_on(app, session_id, approval_id, within_seconds=within_seconds)
    except Exception as error:
        _LOG.warning("An approval's knowledge unread: %s", type(error).__name__)
        if as_seen_by_approver is not None:
            raise KnowledgeChangedSinceSeen from None
        coverage = KnowledgeCoverage(
            approval_id=approval_id,
            covered=(),
            complete=False,
            incomplete_because=("read_failed",),
            approver_limited=limited,
            withheld=limited,
        )
        return coverage.model_dump(mode="json")
    if now is None and as_seen_by_approver is not None:
        raise KnowledgeChangedSinceSeen
    if now is None:
        return None
    withheld = False
    left = (
        None
        if within_seconds is None
        else within_seconds - (asyncio.get_running_loop().time() - started)
    )
    if as_seen_by_approver is not None:
        try:
            async with asyncio.timeout(left):
                as_seen = await as_seen_by_approver()
        except Exception as error:
            _LOG.warning("What an approver was shown unread: %s", type(error).__name__)
            as_seen = False
        if not as_seen:
            raise KnowledgeChangedSinceSeen
    if withheld_from_approver is not None:
        try:
            async with asyncio.timeout(left):
                withheld = await withheld_from_approver(now)
        except Exception as error:
            _LOG.warning("An approver's access to knowledge unread: %s", type(error).__name__)
            withheld = True
    coverage = KnowledgeCoverage(
        approval_id=approval_id,
        covered=knowledge_doubts(now),
        complete=now.complete,
        incomplete_because=now.incomplete_because,
        approver_limited=limited,
        withheld=withheld,
    )
    return coverage.model_dump(mode="json")


def knowledge_coverage_from_checkpoint(
    checkpoint: Mapping[str, Any] | None, approval_id: str
) -> KnowledgeCoverage | None:
    """The covered doubts kept for ``approval_id``, or ``None`` when none were kept."""

    value = None if checkpoint is None else checkpoint.get(KNOWLEDGE_COVERAGE_CHECKPOINT_KEY)
    if type(value) is not dict:
        return None
    coverage = KnowledgeCoverage.model_validate(value)
    return coverage if coverage.approval_id == approval_id else None


@dataclass(frozen=True, slots=True)
class ApprovedCallCheck:
    """What the check before an approved call's dispatch found.

    ``withheld`` is the result the call ends with instead of running, when a doubt the
    approval didn't cover stands. ``incomplete_because`` says what the check couldn't
    read or, as ``withheld_from_approver``, that the approver wasn't shown everything.
    """

    withheld: ToolResult | None = None
    incomplete_because: tuple[str, ...] = ()


async def check_approved_call(
    app: Any, session_id: str, approval_id: str, within_seconds: float | None = None
) -> ApprovedCallCheck:
    """Compare the doubts standing now on the knowledge the approved call rests on with
    the doubts its approval covered. Never raises: a read that fails, or isn't done
    within ``within_seconds`` (what the call's own time limit allows), is an incomplete
    answer, and the call goes ahead. So is an approval that kept no doubts: nothing says
    who gave it or what they were shown."""

    try:
        checkpoint = await app.session_store.load_checkpoint(session_id)
        record = knowledge_reliance_from_checkpoint(checkpoint, approval_id)
        if record is None:
            return ApprovedCallCheck()
        coverage = knowledge_coverage_from_checkpoint(checkpoint, approval_id)
        if coverage is None:
            return ApprovedCallCheck(incomplete_because=("coverage_unrecorded",))
        now = await knowledge_reliance_now(app, record, within_seconds=within_seconds)
    except Exception as error:
        _LOG.warning("An approved call's knowledge unchecked: %s", type(error).__name__)
        return ApprovedCallCheck(incomplete_because=("check_failed",))
    covered = set(coverage.covered)
    uncovered = [doubt for doubt in knowledge_doubts(now) if doubt not in covered]
    gaps = _reported_gaps(now, coverage)
    if uncovered:
        return ApprovedCallCheck(
            withheld=_unnamed_result()
            if coverage.approver_limited
            else _withheld_result(uncovered),
            incomplete_because=gaps,
        )
    return ApprovedCallCheck(incomplete_because=gaps)


def _reported_gaps(now: KnowledgeRelianceNow, coverage: KnowledgeCoverage) -> tuple[str, ...]:
    """What the terminal event says was missing. The approver can read that event, so it
    says no more of what was withheld from them than their approval card did."""

    if coverage.withheld:
        return (WITHHELD_FROM_APPROVER,)
    if coverage.approver_limited:
        # One that wasn't there at the approval tells of a flag raised since.
        return tuple(
            reason
            for reason in now.incomplete_because
            if reason != "flag_store_unnamed" or reason in coverage.incomplete_because
        )
    return now.incomplete_because


def _unnamed_result() -> ToolResult:
    return ToolResult(
        content=(
            "Not run: knowledge this call relied on has changed since it was approved. "
            "Nothing was done. Reassess what the call rests on before proposing another; "
            "if the call needs approval, it will be asked for again."
        ),
        structured={"error": KNOWLEDGE_CHANGED_ERROR, "executed": False},
        is_error=True,
    )


def _withheld_result(uncovered: list[KnowledgeDoubt]) -> ToolResult:
    named = "; ".join(
        f"{doubt.entry_id}@{doubt.revision} ({doubt.doubt.removeprefix('flag:')})"
        for doubt in uncovered
    )
    return ToolResult(
        content=(
            "Not run: knowledge this call relied on has changed since it was approved: "
            f"{named}. Nothing was done. Reassess the changed knowledge before proposing "
            "another call; if the call needs approval, it will be asked for again."
        ),
        structured={
            "error": KNOWLEDGE_CHANGED_ERROR,
            "executed": False,
            "knowledge_in_doubt": [doubt.model_dump(mode="json") for doubt in uncovered],
        },
        is_error=True,
    )
