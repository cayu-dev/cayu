"""``flag_knowledge``: the model flags a kept entry it was shown that turned out wrong.

A user tells the agent that something it knows is wrong, or the agent's own work shows it.
``remember_knowledge`` can only propose a new note, so the wrong entry would stay kept and
keep being recalled beside it. This tool names the exact revision the session was shown
and says why, and:

- raises a flag on that revision (``cayu.knowledge.flags``), so every later use shows it
  "May be out of date" until a person confirms, edits or archives it, as with any flag;
- with a correction, proposes it as a check's correction is proposed
  (``cayu.knowledge.corrections``): a pending entry linked to the flagged revision, written
  by the model, kept with ``cayu knowledge keep`` as an edit of the entry.
It never changes the entry itself: ``ReviseKnowledgeTool`` and ``RetireKnowledgeTool``
(``cayu.tools.knowledge_changes``) do that, under a rule of the application's.

It acts only on a revision this session was recently shown as text or a preview (what it
read, what a search or listing answered with, what automatic recall admitted), read from the
session's own ``knowledge.lookup`` events, and only while that revision is still the entry's
current kept one in the session's knowledge scope. The same call again raises one flag and
writes one proposal, and one session raises at most ``max_flags_per_window`` flags within
any ``flag_window`` (10 in 24 hours by default). Nothing here runs unless the application
registers the tool.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from cayu.knowledge._flag_settlement import PERSON_CONFIRMED_REASON
from cayu.knowledge.access import knowledge_not_admitted
from cayu.knowledge.checks import KnowledgeCorrection, current_knowledge_checks
from cayu.knowledge.corrections import (
    ModelCorrectionOutcome,
    find_knowledge_correction,
    knowledge_correction_target,
    model_correction_author,
    reviewed_entry,
    settle_model_knowledge_correction,
)
from cayu.knowledge.flags import (
    NoticeWriter,
    StoreFlags,
    knowledge_flag_reason,
)
from cayu.knowledge.maintenance import (
    MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES,
    KnowledgeContradictionEvidence,
)
from cayu.knowledge.outcomes import _current_knowledge_session_reads
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.usage import KnowledgeShownAs
from cayu.notices import NoticeStore
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
from cayu.tools._knowledge_change import (
    CHANGE_SHOWN,
    MAX_CHANGE_REASON_CHARS,
    bounded,
    confirmed_by_person,
    current_entry,
    optional_text,
    reason_arg,
    refusal,
    revision_arg,
    writes_refused,
)
from cayu.tools._redaction import active_secret_redactor
from cayu.tools._terminal_bounds import (
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    bounded_terminal_result,
    spec_with_terminal_payload_bound,
)
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.display import ToolDisplay
from cayu.tools.knowledge import (
    DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES,
    MAX_REMEMBER_KNOWLEDGE_MAX_BYTES,
    _knowledge_not_admitted_result,
    _missing_knowledge_store_result,
    _optional_arg_string,
    _require_knowledge_store,
    _validate_bounded_positive_int,
)

#: The reason code of the flags this tool raises unless the application names its own.
FLAG_KNOWLEDGE_REASON = "reported_wrong"
#: Who a correction this tool writes is attributed to, after ``knowledge-check:``, as a
#: check's correction names its check (``cayu.knowledge.corrections``); its record says a
#: model wrote it.
FLAG_KNOWLEDGE_CORRECTOR = "flag_knowledge"
#: Longest reason the model may give, in characters; it is also held to the evidence bound.
MAX_FLAG_KNOWLEDGE_REASON_CHARS = MAX_CHANGE_REASON_CHARS
#: What the session must have been shown a revision as: its text or a preview of it.
FLAG_KNOWLEDGE_SHOWN: frozenset[KnowledgeShownAs] = CHANGE_SHOWN
#: How many flags one session raises within ``flag_window`` unless the application says
#: otherwise: sessions can serve a user for months, so the bound rolls.
DEFAULT_MAX_FLAGS_PER_WINDOW = 10
MAX_MAX_FLAGS_PER_WINDOW = 1000
DEFAULT_FLAG_WINDOW = timedelta(hours=24)
MIN_FLAG_WINDOW = timedelta(minutes=1)
MAX_FLAG_WINDOW = timedelta(days=30)

# The agent's report, which the tool can't verify: worded as such.
_FLAG_TITLES = {
    "user": "The agent reports a user said this is wrong",
    "work": "The agent reports its work showed this is wrong",
}
_EVIDENCE_SOURCES = {"user": "user", "work": "agent"}
_FLAG_KNOWLEDGE_STORE_METHODS = ("get_entry",)

FlagState = Literal["raised", "already_open", "confirmed"]


class FlagKnowledgeTool(Tool):
    spec = ToolSpec(
        display=ToolDisplay(verb="Flagged", noun="knowledge entry", plural="knowledge entries"),
        name="flag_knowledge",
        # Writes flags and proposals; never overlaps other tools in a round.
        parallel_safe=False,
        # A flag, a proposal and an archive each have one identity per revision and reason,
        # so the same call again changes nothing.
        effect=ToolEffect.IDEMPOTENT,
        description=(
            "Flag a kept knowledge entry you were shown in this conversation as wrong, when "
            "the user tells you it is wrong or your own work shows it. Give the exact "
            "entry_id and revision you were shown and say why. Every later use then shows it "
            "as 'May be out of date' until a person settles it. If you know what it should "
            "say, give the corrected text: it is proposed for review and isn't used until a "
            "person keeps it. Only flag an entry you read or were shown; don't guess a "
            "revision. People reviewing the flag read your reason, so leave out personal "
            "details such as names, contact details or account numbers."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "entry_id": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "The id of the knowledge entry you were shown.",
                },
                "revision": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_KNOWLEDGE_REVISION,
                    "description": "The exact revision you were shown.",
                },
                "source": {
                    "type": "string",
                    "enum": ["user", "work"],
                    "description": (
                        "Who showed it is wrong: `user` when the user said so, `work` when "
                        "your own work found it."
                    ),
                },
                "reason": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_FLAG_KNOWLEDGE_REASON_CHARS,
                    "pattern": "\\S",
                    "description": (
                        "One or two sentences on what is wrong: what the user said or what "
                        "you found, without personal details."
                    ),
                },
                "corrected_text": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": (
                        "Optional: the whole entry as it should read, when you know it."
                    ),
                },
                "corrected_title": {
                    "type": "string",
                    "minLength": 1,
                    "pattern": "\\S",
                    "description": "Optional: a new title, with corrected_text.",
                },
            },
            "required": ["entry_id", "revision", "source", "reason"],
        },
    )

    def __init__(
        self,
        spec: ToolSpec | None = None,
        *,
        flags: NoticeStore | None = None,
        reason: str = FLAG_KNOWLEDGE_REASON,
        max_flags_per_window: int = DEFAULT_MAX_FLAGS_PER_WINDOW,
        flag_window: timedelta = DEFAULT_FLAG_WINDOW,
        max_text_bytes: int = DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        """``flags`` is where flags are kept; by default the application's notice store, which
        the runtime binds. ``reason`` is the flags' reason code; it must not be one a
        registered check owns. One session raises at most ``max_flags_per_window`` flags
        within any ``flag_window`` (10 in 24 hours by default)."""

        if flags is not None and not isinstance(flags, NoticeStore):
            raise TypeError("flags must be a NoticeStore or None.")
        self._flags = flags
        self._reason = knowledge_flag_reason(reason)
        if self._reason == PERSON_CONFIRMED_REASON:
            raise ValueError(f"reason {PERSON_CONFIRMED_REASON!r} marks a person's confirmation.")
        self._max_flags = _validate_bounded_positive_int(
            max_flags_per_window, "max_flags_per_window", maximum=MAX_MAX_FLAGS_PER_WINDOW
        )
        if type(flag_window) is not timedelta or not (
            MIN_FLAG_WINDOW <= flag_window <= MAX_FLAG_WINDOW
        ):
            raise ValueError("flag_window must be a timedelta from 1 minute to 30 days.")
        self._flag_window = flag_window
        self._max_text_bytes = _validate_bounded_positive_int(
            max_text_bytes, "max_text_bytes", maximum=MAX_REMEMBER_KNOWLEDGE_MAX_BYTES
        )
        super().__init__(
            spec=spec_with_terminal_payload_bound(
                type(self).spec if spec is None else spec,
                max_terminal_payload_bytes,
                default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
            )
        )

    @property
    def _publish_arguments(self) -> bool:
        """Keep the reason and corrected text out of terminal audit and transcript
        projections, as ``remember_knowledge`` keeps its text."""

        return False

    @property
    def retain_arguments_for_model(self) -> bool:
        return True

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        store = _require_knowledge_store(
            ctx, methods=_FLAG_KNOWLEDGE_STORE_METHODS, tool_name=self.spec.name
        )
        if store is None:
            return _missing_knowledge_store_result()
        if await knowledge_not_admitted("read"):
            return _knowledge_not_admitted_result()
        with tool_argument_validation():
            ref = revision_arg(args)
            source = args.get("source")
            if source not in _FLAG_TITLES:
                raise ValueError("Tool argument `source` must be `user` or `work`.")
            reason = reason_arg(args)
            text = optional_text(args, "corrected_text")
            title = _optional_arg_string(args, "corrected_title")
            if title is not None and text is None:
                raise ValueError("Tool argument `corrected_title` requires `corrected_text`.")
            if text is not None and len(text.encode("utf-8")) > self._max_text_bytes:
                raise ValueError(f"`corrected_text` must be at most {self._max_text_bytes} bytes.")
            # The corrected text and title are stored as given, as remember_knowledge
            # stores a note; the reason goes into the inbox and records, so it is redacted.
            correction = (
                None
                if text is None
                else KnowledgeCorrection(text=text, title=title, session_id=ctx.session_id)
            )
            reason = bounded(
                active_secret_redactor(ctx).redact_text(reason),
                MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES,
            )
        binding = current_knowledge_checks()
        if binding is not None and self._reason in binding.checks.reasons:
            return refusal(
                "reason_owned_by_check",
                ref,
                "Nothing was flagged: this tool's reason code belongs to a registered check.",
            )
        if self._flags is not None:
            notices: NoticeStore | None = self._flags
            writer: NoticeWriter | None = self._flags
        elif binding is not None and binding.notices is not None:
            notices, writer = binding.notices, binding.writer or binding.notices
        else:
            notices = writer = None
        # Where a person's confirmation may be: the tool's own store and the application's,
        # whose inbox is where people answer flags.
        confirmations = list(
            dict.fromkeys(
                store_
                for store_ in (notices, None if binding is None else binding.notices)
                if store_ is not None
            )
        )
        if notices is None or writer is None:
            return refusal(
                "no_flag_store",
                ref,
                "Nothing was flagged: this application keeps no knowledge flags.",
            )
        # Every flag this call reads or writes is the tool's store's, or names none.
        store_flags = await StoreFlags.of(notices, store, writer=writer)
        confirmation_flags = [StoreFlags(listed, store_flags.store_id) for listed in confirmations]
        session = _current_knowledge_session_reads()
        if session is None:
            return refusal(
                "shown_unknown",
                ref,
                "Nothing was flagged: what this session was shown can't be told here.",
            )
        if not await session.was_shown(ref, FLAG_KNOWLEDGE_SHOWN):
            return refusal(
                "not_shown",
                ref,
                f"Nothing was flagged: revision {ref.revision} of {ref.entry_id!r} wasn't "
                "shown to you recently in this session. Read it again with read_knowledge, "
                "then flag the revision you read.",
            )
        entry = await current_entry(store, ref.entry_id)
        if entry is not None and entry.status is KnowledgeStatus.PENDING:
            what = (
                "a correction waiting for review"
                if knowledge_correction_target(entry) is not None
                else "a proposal waiting for review"
            )
            return refusal(
                "proposal",
                ref,
                f"Nothing was flagged: {ref.entry_id!r} is {what}, not kept knowledge. A "
                "person keeps or drops it; say what is wrong with it in your answer instead.",
            )
        if (
            entry is None
            or entry.status is not KnowledgeStatus.ACTIVE
            or entry.revision != ref.revision
        ):
            return refusal(
                "not_current",
                ref,
                f"Nothing was flagged: revision {ref.revision} of {ref.entry_id!r} is no longer "
                "the entry's current kept revision. Read it again and flag what it says now, "
                "if that is still wrong.",
            )
        # Flagging and proposing write in the entry's name: the work must be able to create
        # knowledge with the entry's labels, as the store requires of a write.
        denied = await writes_refused(ref, "create", entry.labels, nothing="Nothing was flagged")
        if denied is not None:
            return denied
        flags = await store_flags.current([ref], statuses=("open", "acknowledged"))
        mine = next((flag for flag in flags.get(ref, []) if flag.reason == self._reason), None)
        person_confirmed = await confirmed_by_person(confirmation_flags, store, ref)
        if mine is None:
            now = _now(ctx)
            # Counted on the app's clock, the one each result records its time with.
            recent = await session.completed_since(
                now - self._flag_window,
                limit=self._max_flags,
                structured={"flag": "raised"},
            )
            if len(recent) >= self._max_flags:
                again = recent[self._max_flags - 1] + self._flag_window
                return refusal(
                    "too_many_flags",
                    ref,
                    f"Nothing was flagged: this session already raised {self._max_flags} flags "
                    f"in the last {_window_words(self._flag_window)}, the most it may. It can "
                    f"flag again after {again.isoformat(timespec='seconds')}. Tell the user what "
                    "else looks wrong instead.",
                )
            raised = await store_flags.raise_flag(
                ref,
                self._reason,
                _FLAG_TITLES[source],
                text=f"The agent reported this in session {ctx.session_id}.",
            )
            # Raised meanwhile by another call and confirmed by a person: it stays confirmed.
            flag_state: FlagState = "confirmed" if raised.status == "acknowledged" else "raised"
        else:
            flag_state = "already_open" if mine.status == "open" else "confirmed"
        person_confirmed = person_confirmed or flag_state == "confirmed"
        evidence = KnowledgeContradictionEvidence(source=_EVIDENCE_SOURCES[source], summary=reason)

        outcome: ModelCorrectionOutcome | None = None
        if correction is not None:
            outcome = await settle_model_knowledge_correction(
                store,
                entry,
                correction,
                reason=self._reason,
                tool=FLAG_KNOWLEDGE_CORRECTOR,
                evidence=evidence,
                at=datetime.now(UTC),
                author=model_correction_author(ctx.agent_name or "model"),
                title=_FLAG_TITLES[source],
            )
        proposal_id = None
        if outcome in ("proposed", "already_proposed"):
            proposal_id, _ = await find_knowledge_correction(
                lambda entry_id: reviewed_entry(store, entry_id), entry, self._reason
            )
        return _result(
            ref,
            self._reason,
            flag_state,
            outcome,
            reason_text=reason,
            at=_now(ctx),
            person_confirmed=person_confirmed,
            proposal_id=proposal_id,
        )


def _now(ctx: ToolContext) -> datetime:
    now = ctx.now()
    return now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)


def _window_words(window: timedelta) -> str:
    seconds = int(window.total_seconds())
    if seconds % 3600 == 0:
        hours = seconds // 3600
        return "hour" if hours == 1 else f"{hours} hours"
    minutes = seconds // 60
    return "minute" if minutes == 1 else f"{minutes} minutes"


_FLAG_LINES: dict[FlagState, str] = {
    "raised": (
        "Flagged revision {revision} of {entry_id!r}. Every later use shows it as 'May be out "
        "of date' until a person confirms, edits or archives it."
    ),
    "already_open": (
        "Revision {revision} of {entry_id!r} is already flagged; the flag stands as it was."
    ),
    "confirmed": (
        "A person already confirmed revision {revision} of {entry_id!r} is still correct "
        "after it was flagged, so it isn't flagged again. Tell the user, so a person can look "
        "at it again."
    ),
}
_CORRECTION_LINES = {
    "proposed": (
        "Your correction waits for review as {proposal_id}; it isn't used until a person keeps it."
    ),
    "already_proposed": (
        "A correction of this revision was already proposed ({proposal_id}); yours was not added."
    ),
    "unchanged": "The correction says what the revision already says, so nothing was written.",
    "not_written": "The correction couldn't be written; the flag stands alone.",
}


def _result(
    ref: KnowledgeRevisionRef,
    reason: str,
    flag: FlagState,
    correction: ModelCorrectionOutcome | None,
    *,
    proposal_id: str | None,
    reason_text: str,
    at: datetime,
    person_confirmed: bool,
) -> ToolResult:
    values = {
        "entry_id": ref.entry_id,
        "revision": ref.revision,
        "proposal_id": proposal_id,
    }
    lines = [_FLAG_LINES[flag].format(**values)]
    if correction is not None:
        lines.append(_CORRECTION_LINES[correction].format(**values))
    structured: dict[str, Any] = {
        "entry_id": ref.entry_id,
        "revision": ref.revision,
        "reason": reason,
        # What the model gave as its reason, redacted: kept in the session, not the inbox.
        "reason_text": reason_text,
        # When, on the app's clock: what the session's flag limit counts by.
        "at": at.isoformat(),
        "flag": flag,
        "person_confirmed": person_confirmed,
        "correction": correction,
        "proposal_id": proposal_id,
    }
    return ToolResult(content="\n".join(lines), structured=structured)


__all__ = [
    "DEFAULT_FLAG_WINDOW",
    "DEFAULT_MAX_FLAGS_PER_WINDOW",
    "FLAG_KNOWLEDGE_CORRECTOR",
    "FLAG_KNOWLEDGE_REASON",
    "FLAG_KNOWLEDGE_SHOWN",
    "MAX_FLAG_KNOWLEDGE_REASON_CHARS",
    "FlagKnowledgeTool",
]
