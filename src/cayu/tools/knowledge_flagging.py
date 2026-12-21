"""``flag_knowledge``: the model flags a kept entry it was shown that turned out wrong.

A user tells the agent that something it knows is wrong, or the agent's own work shows it.
``remember_knowledge`` can only propose a new note, so the wrong entry would stay kept and
keep being recalled beside it. This tool names the exact revision the session was shown
and says why, and:

- raises a flag on that revision (``cayu.knowledge.flags``), so every later use shows it
  "May be out of date" until a person confirms, edits or archives it, as with any flag;
- with a correction, proposes it as a check's correction is proposed
  (``cayu.knowledge.corrections``): a pending entry linked to the flagged revision, written
  by the model, kept with ``cayu knowledge keep`` as an edit of the entry;
- changes the entry itself only when the application grants it: with
  ``correct_directly=True`` and a rule for new knowledge (``governance`` and
  ``activation_policy``) that keeps the model's replacement without review, the correction
  is published as the entry's next revision; with ``allow_archive=True`` the model may
  archive the entry. Neither ever touches a revision a person confirmed.

It acts only on a revision this session was recently shown as text or a preview (what it
read, what a search or listing answered with, what automatic recall admitted), read from the
session's own ``knowledge.lookup`` events, and only while that revision is still the entry's
current kept one in the session's knowledge scope. The same call again raises one flag and
writes one proposal, and one session raises at most ``max_flags_per_window`` flags within
any ``flag_window`` (10 in 24 hours by default). Nothing here runs unless the application
registers the tool.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import require_clean_nonblank, require_unicode_scalar_text
from cayu.knowledge._cannot_tell_flags import cannot_tell_settlement
from cayu.knowledge._flag_settlement import PERSON_CONFIRMED_REASON
from cayu.knowledge.access import knowledge_not_admitted
from cayu.knowledge.activation_contracts import (
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.checks import KnowledgeCorrection, current_knowledge_checks
from cayu.knowledge.corrections import (
    ModelCorrectionOutcome,
    knowledge_correction_applied,
    knowledge_correction_id,
    knowledge_correction_target,
    model_correction_author,
    settle_model_knowledge_correction,
)
from cayu.knowledge.flags import (
    NoticeWriter,
    StoreFlags,
    knowledge_flag_reason,
)
from cayu.knowledge.governance import KnowledgeActivationPolicy
from cayu.knowledge.maintenance import (
    MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES,
    KnowledgeContradictionEvidence,
)
from cayu.knowledge.outcomes import KNOWLEDGE_RELIED_ON, _current_knowledge_session_reads
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.knowledge.usage import KnowledgeShownAs
from cayu.notices import NoticeStore
from cayu.tools._errors import structured_invalid_arguments, tool_argument_validation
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
    _require_arg_string,
    _require_bool,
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
MAX_FLAG_KNOWLEDGE_REASON_CHARS = 500
#: What the session must have been shown a revision as: its text or a preview of it.
FLAG_KNOWLEDGE_SHOWN: frozenset[KnowledgeShownAs] = KNOWLEDGE_RELIED_ON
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
# Where an archive this tool made says so, beside the reviewer's decision.
_ARCHIVED_BY = "flagged_by"
_FLAG_KNOWLEDGE_STORE_METHODS = ("get_entry",)
_LOG = logging.getLogger(__name__)

FlagState = Literal["raised", "already_open", "confirmed", "resolved"]


def _direct_correction_rule(
    correct_directly: object, governance: object, activation_policy: object
) -> tuple[KnowledgeGovernanceConfig | None, KnowledgeActivationPolicy | None]:
    """The rule that may keep the model's replacement without review: given only with
    ``correct_directly=True``, which needs it, and checked as ``remember_knowledge`` checks
    its rule."""

    if not _require_bool(correct_directly, "correct_directly"):
        if governance is not None or activation_policy is not None:
            raise ValueError(
                "governance and activation_policy decide direct corrections; give them with "
                "correct_directly=True."
            )
        return None, None
    if type(governance) is not KnowledgeGovernanceConfig:
        raise TypeError("correct_directly=True needs governance, a KnowledgeGovernanceConfig.")
    if governance.mode is KnowledgeGovernanceMode.REVIEWED:
        raise ValueError("correct_directly=True needs automatic or autonomous governance.")
    if activation_policy is None or not callable(
        getattr(activation_policy, "decide_activation", None)
    ):
        raise ValueError(
            "correct_directly=True needs activation_policy, which implements `decide_activation`."
        )
    return governance, cast("KnowledgeActivationPolicy", activation_policy)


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
        correct_directly: bool = False,
        governance: KnowledgeGovernanceConfig | None = None,
        activation_policy: KnowledgeActivationPolicy | None = None,
        allow_archive: bool = False,
        flags: NoticeStore | None = None,
        reason: str = FLAG_KNOWLEDGE_REASON,
        max_flags_per_window: int = DEFAULT_MAX_FLAGS_PER_WINDOW,
        flag_window: timedelta = DEFAULT_FLAG_WINDOW,
        max_text_bytes: int = DEFAULT_REMEMBER_KNOWLEDGE_MAX_BYTES,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        """Corrections wait for a person unless ``correct_directly=True``, which needs
        ``governance`` and ``activation_policy``: the rule asked whether the model's
        replacement of the revision may be kept without review. It is shown the
        replacement as a model wrote it, never as the revision's own author, so write the
        rule for that; a rule that keeps whatever a model writes lets the model rewrite any
        entry it was shown. ``allow_archive=True`` lets the model archive the entry it flags
        (``archive`` then appears among the arguments). Neither changes a revision a person
        confirmed. ``flags`` is where flags are kept; by default the application's notice
        store, which the runtime binds. ``reason`` is the flags' reason code; it must not be
        one a registered check owns. One session raises at most ``max_flags_per_window`` flags
        within any ``flag_window`` (10 in 24 hours by default)."""

        self._governance, self._activation_policy = _direct_correction_rule(
            correct_directly, governance, activation_policy
        )
        self._allow_archive = _require_bool(allow_archive, "allow_archive")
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
        if self._allow_archive and "archive" not in self.spec.input_schema["properties"]:
            schema = json.loads(json.dumps(self.spec.input_schema))
            schema["properties"]["archive"] = {
                "type": "boolean",
                "description": (
                    "Optional: archive the entry instead of correcting it, when it should no "
                    "longer be used at all. Not with corrected_text."
                ),
            }
            self.spec = self.spec.model_copy(update={"input_schema": schema})
            self._validate_spec()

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
            ref = _revision_arg(args)
            source = args.get("source")
            if source not in _FLAG_TITLES:
                raise ValueError("Tool argument `source` must be `user` or `work`.")
            reason = _reason_arg(args)
            text = _optional_text(args, "corrected_text")
            title = _optional_arg_string(args, "corrected_title")
            if title is not None and text is None:
                raise ValueError("Tool argument `corrected_title` requires `corrected_text`.")
            if text is not None and len(text.encode("utf-8")) > self._max_text_bytes:
                raise ValueError(f"`corrected_text` must be at most {self._max_text_bytes} bytes.")
            archive = args.get("archive", False)
            if "archive" in args and not self._allow_archive:
                raise ValueError("Tool argument `archive` is not allowed here.")
            if type(archive) is not bool:
                raise ValueError("Tool argument `archive` must be a boolean.")
            if archive and text is not None:
                raise ValueError("Give `corrected_text` or `archive`, not both.")
            # The corrected text and title are stored as given, as remember_knowledge
            # stores a note; the reason goes into the inbox and records, so it is redacted.
            correction = (
                None
                if text is None
                else KnowledgeCorrection(text=text, title=title, session_id=ctx.session_id)
            )
            reason = _bounded(
                active_secret_redactor(ctx).redact_text(reason),
                MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES,
            )
        binding = current_knowledge_checks()
        if binding is not None and self._reason in binding.checks.reasons:
            return _refused(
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
            return _refused(
                "no_flag_store",
                ref,
                "Nothing was flagged: this application keeps no knowledge flags.",
            )
        # Every flag this call reads or writes is the tool's store's, or names none.
        store_flags = await StoreFlags.of(notices, store, writer=writer)
        confirmation_flags = [StoreFlags(listed, store_flags.store_id) for listed in confirmations]
        session = _current_knowledge_session_reads()
        if session is None:
            return _refused(
                "shown_unknown",
                ref,
                "Nothing was flagged: what this session was shown can't be told here.",
            )
        if not await session.was_shown(ref, FLAG_KNOWLEDGE_SHOWN):
            return _refused(
                "not_shown",
                ref,
                f"Nothing was flagged: revision {ref.revision} of {ref.entry_id!r} wasn't "
                "shown to you recently in this session. Read it again with read_knowledge, "
                "then flag the revision you read.",
            )
        entry = await _current(store, ref.entry_id)
        if entry is not None and entry.status is KnowledgeStatus.PENDING:
            what = (
                "a correction waiting for review"
                if knowledge_correction_target(entry) is not None
                else "a proposal waiting for review"
            )
            return _refused(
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
            replayed = await self._replayed(store, store_flags, entry, ref, correction, archive)
            if replayed is not None:
                return replayed
            return _refused(
                "not_current",
                ref,
                f"Nothing was flagged: revision {ref.revision} of {ref.entry_id!r} is no longer "
                "the entry's current kept revision. Read it again and flag what it says now, "
                "if that is still wrong.",
            )
        # Flagging and proposing write in the entry's name: the work must be able to create
        # knowledge with the entry's labels, as the store requires of a write.
        refused = await _writes_refused(ref, "create", entry.labels)
        if refused is not None:
            return refused
        flags = await store_flags.current([ref], statuses=("open", "acknowledged"))
        mine = next((flag for flag in flags.get(ref, []) if flag.reason == self._reason), None)
        person_confirmed = await _person_confirmed(confirmation_flags, store, ref)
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
                return _refused(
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

        async def may_change() -> bool:
            # Read again just before a direct change: a person may have confirmed the
            # revision, or the work lost its knowledge writes, since the checks above.
            return (
                not await _person_confirmed(confirmation_flags, store, ref)
                and await _writes_refused(ref, "modify", entry.labels) is None
            )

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
                governance=None if person_confirmed else self._governance,
                activation_policy=None if person_confirmed else self._activation_policy,
                may_publish=may_change,
            )
        archived: bool | None = None
        if archive:
            archived = (
                not person_confirmed
                and await may_change()
                and await self._archive(store, entry, ref, reason, ctx)
            )
        if outcome == "applied" or archived is True:
            # The revision it is about is no longer current: the change settled it, so it
            # asks no one anything more. It stays, resolved, as the record of why.
            await store_flags.resolve(ref, self._reason)
        if archived is True and binding is not None:
            # A published correction resolved the question a recheck asked about the
            # revision (``revise_knowledge_entry``); an archive resolves it here.
            settle = cannot_tell_settlement(binding.notices, binding.writer, binding.checks)
            if settle is not None:
                await settle(ref, store)
        return _result(
            ref,
            self._reason,
            flag_state,
            outcome,
            archived,
            reason_text=reason,
            at=_now(ctx),
            person_confirmed=person_confirmed,
            proposal_id=knowledge_correction_id(ref, self._reason),
        )

    async def _archive(
        self,
        store: Any,
        entry: KnowledgeEntry,
        ref: KnowledgeRevisionRef,
        reason: str,
        ctx: ToolContext,
    ) -> bool:
        """Archive ``entry``'s revision as ``cayu knowledge archive`` does, in the agent's
        name, with the reason. True when it is archived."""

        from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

        raw, scope = store.knowledge_check_identity()
        try:
            workflow = KnowledgeReviewWorkflow(raw, access_scope=scope)
            await workflow.archive_reviewed(
                entry.id,
                expected_revision=entry.revision,
                operation_id=_archive_operation_id(ref, self._reason),
                reviewer_identity=ctx.agent_name or "model",
                reviewer_version=FLAG_KNOWLEDGE_CORRECTOR,
                reason=reason,
                annotations={
                    _ARCHIVED_BY: FLAG_KNOWLEDGE_CORRECTOR,
                    "flag_reason": self._reason,
                    "session_id": ctx.session_id,
                },
            )
        except Exception as error:
            # A store that can't archive this way, a scope that can't write it, or an entry
            # that changed meanwhile: the flag stands alone.
            _LOG.info(
                "flag_knowledge couldn't archive %s@%d: %s",
                ref.entry_id,
                ref.revision,
                type(error).__name__,
            )
            return False
        return True

    async def _replayed(
        self,
        store: Any,
        store_flags: StoreFlags,
        entry: KnowledgeEntry | None,
        ref: KnowledgeRevisionRef,
        correction: KnowledgeCorrection | None,
        archive: bool,
    ) -> ToolResult | None:
        """The result of this same call made before, which already moved the entry past
        ``ref``: the same correction published as the next revision, or an archive the
        call asked for. ``None`` for anything else, which the model must read again."""

        flags = await store_flags.current([ref], statuses=("open", "acknowledged", "resolved"))
        mine = next((flag for flag in flags.get(ref, []) if flag.reason == self._reason), None)
        if mine is None:
            return None
        state = _FLAG_STATES[mine.status]
        proposal_id = knowledge_correction_id(ref, self._reason)
        if correction is not None:
            applied = None if entry is None else knowledge_correction_applied(entry)
            if (
                entry is None
                or entry.status is not KnowledgeStatus.ACTIVE
                or applied is None
                or applied.applied_by != "model"
                or applied.check_id != FLAG_KNOWLEDGE_CORRECTOR
                or (applied.corrected, applied.reason) != (ref, self._reason)
                or entry.text != correction.text
                or (correction.title is not None and entry.title != correction.title)
            ):
                return None
            return _result(
                ref, self._reason, state, "applied", None, proposal_id=proposal_id, replayed=True
            )
        if not archive:
            return None
        from cayu.storage._knowledge_rejection import ARCHIVE_METADATA_KEY

        try:
            archived = await store.get_review_entry(ref.entry_id)
        except Exception:
            return None
        if (
            not isinstance(archived, KnowledgeEntry)
            or archived.status is not KnowledgeStatus.ARCHIVED
            or archived.revision != ref.revision + 1
        ):
            return None
        decision = archived.metadata.get(ARCHIVE_METADATA_KEY)
        annotations = decision.get("annotations") if isinstance(decision, dict) else None
        if not isinstance(annotations, dict) or (
            annotations.get(_ARCHIVED_BY),
            annotations.get("flag_reason"),
        ) != (FLAG_KNOWLEDGE_CORRECTOR, self._reason):
            return None
        return _result(ref, self._reason, state, None, True, proposal_id=proposal_id, replayed=True)


async def _writes_refused(
    ref: KnowledgeRevisionRef, action: str, labels: Mapping[str, str]
) -> ToolResult | None:
    """Why the running work may not ``create`` (flag and propose) or ``modify`` (correct or
    archive) the entry with ``labels``, or ``None`` when nothing here refuses it: work
    admitted before its policy granted knowledge, or, under a resource binding, a grant
    whose rules for reading and for ``action`` don't both match the entry's labels, in what
    the work was admitted with and in what its policy grants now, as the store checks a
    write. Outside a binding nothing is refused here; the store still checks each write."""

    if await knowledge_not_admitted(action):
        return _knowledge_not_admitted_result()
    from cayu.resource_access import _active, effective_bounds

    execution = _active.get()
    if execution is None:
        return None
    try:
        bounds = await effective_bounds(execution.binding, execution.policy, "knowledge")
    except ResourceAccessDenied:
        return _refused(
            "access_denied",
            ref,
            "Nothing was flagged: this work's access to knowledge couldn't be confirmed.",
        )
    if all(
        scope.matches(needed, labels)
        for scope in (bounds.admitted, bounds.current)
        for needed in ("read", action)
    ):
        return None
    return _refused(
        "not_allowed",
        ref,
        "Nothing was flagged: this work isn't allowed to change knowledge."
        if action == "create"
        else "This work isn't allowed to change the entry itself.",
    )


async def _person_confirmed(
    notices: list[StoreFlags], store: Any, ref: KnowledgeRevisionRef
) -> bool:
    """Whether a person confirmed the revision: any of its flags acknowledged in any of
    ``notices`` (the mark ``cayu knowledge confirm`` leaves among them), or its latest
    confirmation a person's."""

    for listed in notices:
        flags = await listed.current([ref], statuses=("acknowledged",))
        if flags.get(ref):
            return True
    try:
        confirmation = await store.read_confirmation(ref.entry_id, revision=ref.revision)
    except (KeyError, PermissionError, NotImplementedError):
        return False
    confirmer = getattr(confirmation, "confirmed_by", None)
    return confirmer is not None and confirmer.type is KnowledgeActorType.USER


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


def _revision_arg(args: dict) -> KnowledgeRevisionRef:
    entry_id = require_unicode_scalar_text(
        require_clean_nonblank(_require_arg_string(args, "entry_id"), "entry_id"), "entry_id"
    )
    revision = args.get("revision")
    if type(revision) is not int or not 1 <= revision <= MAX_KNOWLEDGE_REVISION:
        raise ValueError("Tool argument `revision` must be the revision you were shown.")
    return KnowledgeRevisionRef(entry_id=entry_id, revision=revision)


def _reason_arg(args: dict) -> str:
    # One line, so it reads as one in the inbox and on the records.
    reason = " ".join(_require_arg_string(args, "reason").split())
    if len(reason) > MAX_FLAG_KNOWLEDGE_REASON_CHARS:
        raise ValueError(
            f"Tool argument `reason` must be at most {MAX_FLAG_KNOWLEDGE_REASON_CHARS} characters."
        )
    if len(reason.encode("utf-8")) > MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES:
        raise ValueError(
            "Tool argument `reason` must be at most "
            f"{MAX_KNOWLEDGE_CONTRADICTION_EVIDENCE_BYTES} UTF-8 bytes."
        )
    return reason


def _optional_text(args: dict, key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str or not value.strip():
        raise ValueError(f"Tool argument `{key}` must be a nonblank string.")
    return value


def _bounded(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip() + "..."


async def _current(store: Any, entry_id: str) -> KnowledgeEntry | None:
    """The entry's current revision in the session's scope, or ``None`` when it can't
    read one."""

    try:
        found = await store.get_entry(entry_id)
    except (KeyError, PermissionError):
        return None
    return found if isinstance(found, KnowledgeEntry) else None


def _archive_operation_id(ref: KnowledgeRevisionRef, reason: str) -> str:
    material = json.dumps(
        ["flag_knowledge.archive", ref.entry_id, ref.revision, reason],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"flag_knowledge_archive_{hashlib.sha256(material.encode('utf-8')).hexdigest()[:32]}"


def _refused(code: str, ref: KnowledgeRevisionRef, message: str) -> ToolResult:
    return ToolResult(
        content=message,
        structured={"error": code, "entry_id": ref.entry_id, "revision": ref.revision},
        is_error=True,
    )


_FLAG_STATES: dict[str, FlagState] = {
    "open": "already_open",
    "acknowledged": "confirmed",
    "resolved": "resolved",
}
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
    "resolved": "The flag on revision {revision} of {entry_id!r} was resolved.",
}
_PERSON_CONFIRMED_LINE = (
    "A person confirmed this revision, so it is not changed directly; a correction only waits "
    "for review."
)
_CORRECTION_LINES = {
    "proposed": (
        "Your correction waits for review as {proposal_id}; it isn't used until a person keeps it."
    ),
    "already_proposed": (
        "A correction of this revision was already proposed ({proposal_id}); yours was not added."
    ),
    "applied": (
        "Your correction is now revision {next_revision} of {entry_id!r}: the application lets "
        "it through without review."
    ),
    "rejected": "The application's rule for new knowledge refused the correction.",
    "unchanged": "The correction says what the revision already says, so nothing was written.",
    "not_written": "The correction couldn't be written; the flag stands alone.",
}


def _result(
    ref: KnowledgeRevisionRef,
    reason: str,
    flag: FlagState,
    correction: ModelCorrectionOutcome | None,
    archived: bool | None,
    *,
    proposal_id: str,
    reason_text: str | None = None,
    at: datetime | None = None,
    person_confirmed: bool = False,
    replayed: bool = False,
) -> ToolResult:
    values = {
        "entry_id": ref.entry_id,
        "revision": ref.revision,
        "next_revision": ref.revision + 1,
        "proposal_id": proposal_id,
    }
    if replayed:
        lines = [
            (
                f"Revision {ref.revision} of {ref.entry_id!r} was already "
                + ("archived" if archived else f"corrected; it is now revision {ref.revision + 1}")
                + " by this same call earlier. Nothing more was changed."
            )
        ]
    else:
        lines = [_FLAG_LINES[flag].format(**values)]
        if person_confirmed and flag != "confirmed" and (correction or archived is not None):
            lines.append(_PERSON_CONFIRMED_LINE)
        if correction is not None:
            lines.append(_CORRECTION_LINES[correction].format(**values))
        if archived is True:
            lines.append(f"Archived {ref.entry_id!r}; it is no longer used.")
        elif archived is False:
            lines.append(
                "The entry was not archived"
                + (": a person confirmed it." if person_confirmed else "; the flag stands.")
            )
    structured: dict[str, Any] = {
        "entry_id": ref.entry_id,
        "revision": ref.revision,
        "reason": reason,
        # What the model gave as its reason, redacted: kept in the session, not the inbox.
        "reason_text": reason_text,
        # When, on the app's clock: what the session's flag limit counts by.
        "at": None if at is None else at.isoformat(),
        "flag": flag,
        "person_confirmed": person_confirmed,
        "correction": correction,
        "proposal_id": proposal_id if correction in ("proposed", "already_proposed") else None,
        "corrected_revision": ref.revision + 1 if correction == "applied" else None,
        "archived": archived,
        "replayed": replayed,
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
