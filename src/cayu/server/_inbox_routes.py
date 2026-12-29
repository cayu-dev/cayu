"""HTTP routes for the agent's inbox: list, read and settle what waits on a person.

An item id is a locator, never authority: it names the session (by its public
alias), the source event of the pause and its human-attention identity, or a
knowledge entry and revision, or a notice key and occurrence. Every read
re-derives the exact pending action, proposal or notice from durable state,
and every settle goes through the Runtime's exact-action APIs with the
verified caller as the decider. Recovering a recovery item reconciles its call
through the tool's reconciler, or records the outcome a person gives for a call
with no effect record, and continues its session. Dismissing a
recovery item abandons its session (``CayuApp.abandon_session``), and
dismissing an approval or question closes its session
(``CayuApp.close_session``), recording the person and reason either way.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import count
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from fastapi import APIRouter, Header, HTTPException, Path, Query, Response
from pydantic import ValidationError

from cayu._application_provider_registry import ProviderNotRegistered
from cayu._command_summary import merged_command_summary, stored_command_summary
from cayu._event_schema import private_event_linkage_value
from cayu._notice_details import shown_details
from cayu.approvals._recorded_decision import (
    APPROVAL_DECISION_EVENT_TYPES,
    ApprovalDecision,
    approval_ended_with_session,
    closed_approval_decision,
    recorded_approval_decision,
)
from cayu.approvals.actors import (
    RESOLUTION_DECISION_DIGEST_FIELD,
    ResolutionActor,
    ResolutionActorSource,
    resolution_actor_payload,
    resolution_decision_digest,
)
from cayu.approvals.review import HumanReviewContext, HumanReviewDenied
from cayu.approvals.revisions import approval_revision_metadata
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import (
    USER_INPUT_DECISION_REASON_KEY,
    UserInputRecoveryRequest,
    UserInputResponse,
    pending_user_input_from_checkpoint,
    user_input_answer_request_digest,
    user_input_lifecycle_authority_from_checkpoint,
    user_input_resolution_request_digest,
)
from cayu.events import Event, EventType
from cayu.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileComponentClass,
)
from cayu.knowledge._approved_call_check import KnowledgeChangedSinceSeen
from cayu.knowledge._change_evidence import evidence_change_note
from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_METADATA_KEY,
    knowledge_correction_target,
    proposed_change_reason,
    proposed_edit_record,
    proposes_retirement,
)
from cayu.knowledge.flags import knowledge_flag
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceConflict
from cayu.knowledge.publication_contracts import KnowledgePublicationConflict
from cayu.knowledge.records import KnowledgeRevisionConflict, KnowledgeStatus
from cayu.knowledge.search import decode_knowledge_list_cursor, encode_knowledge_list_cursor
from cayu.notices import NOTICE_ROLE_MAX_BYTES, NoticeConflict, notice_role
from cayu.runtime._approval_support import approval_resolution_request_digest
from cayu.runtime._event_projection import public_event_id
from cayu.runtime._inbox_continuation import controlled_inbox_continuation
from cayu.runtime._session_abandonment import (
    SESSION_CLOSED_REASON,
    abandoned_after_failure,
    abandoned_session_failure_payload,
    abandoned_session_from_checkpoint,
    abandonment_settles,
    stranded_approval_denial,
)
from cayu.runtime._tool_effect_state import ToolEffectRecord, ToolEffectStateOwner
from cayu.runtime.execution_profiles import (
    ExecutionProfileMismatchError,
    ExecutionProfileRunSettingsMismatch,
)
from cayu.runtime.human_attention import (
    AttentionKind,
    HumanAttentionReference,
    HumanAttentionRequest,
    UserInputDecision,
    approval_decision_record,
    manual_recovery_settlement,
    observe_human_attention,
    recorded_user_input_decision,
    user_input_decision_record,
)
from cayu.runtime.tool_effects import (
    ToolEffectConflict,
    ToolEffectReceipt,
    ToolEffectReconciliationRequest,
)
from cayu.server._artifact_query import read_titles
from cayu.server._inbox_access import PENDING_KINDS, InboxAccessGate, has_full_access
from cayu.server._inbox_ask import InboxAsk
from cayu.server._inbox_counts import conditional_counts, count_inbox
from cayu.server._inbox_cursor import InboxCursorSeal
from cayu.server._inbox_merges import can_be_kept, merge_detail, unlisted_merges
from cayu.server._inbox_reliance import inbox_knowledge_reliance, with_approver_access
from cayu.server._inbox_review_lines import review_context, with_review
from cayu.server._kept_knowledge import (
    KNOWLEDGE_REVIEWER_VERSION,
    earlier_drop,
    knowledge_decider,
    settle_kept_correction,
)
from cayu.server._knowledge_preview import INBOX_DETAIL_CHARS, knowledge_excerpt
from cayu.server.contracts import ApiErrorResponse
from cayu.server.inbox import (
    INBOX_DECISIONS,
    InboxApproval,
    InboxApprovalCall,
    InboxAskConversation,
    InboxAskRequest,
    InboxCommandSummary,
    InboxConflict,
    InboxConflictCode,
    InboxConflictResponse,
    InboxCounts,
    InboxDecider,
    InboxIssue,
    InboxItem,
    InboxItemKind,
    InboxItemState,
    InboxItemStatus,
    InboxKnowledgeEarlierDrop,
    InboxKnowledgeProposal,
    InboxNotice,
    InboxPage,
    InboxPlannedRun,
    InboxProfileAdoption,
    InboxRecovery,
    InboxSettledDecision,
    InboxSettlement,
    InboxSettlementEvidence,
    InboxSettleRequest,
    InboxSettleResponse,
    InboxTaintSource,
    MergedKnowledgeNote,
    inbox_decisions,
)
from cayu.sessions._inbox_item_ids import (
    INBOX_ITEM_ID_PREFIX,
    INBOX_ITEM_ID_VERSION,
    INBOX_ITEM_KIND_CODES,
    encode_inbox_id,
    inbox_knowledge_item_id,
    inbox_notice_item_id,
    inbox_session_item_id,
)
from cayu.sessions._pending_approval_reader import (
    approval_resolution_intent_from_checkpoint,
    pending_approval_from_checkpoint,
)
from cayu.sessions._pending_tool_round_reader import pending_tool_round_from_checkpoint
from cayu.sessions._staged_tool_terminal_reader import staged_terminal_events
from cayu.sessions.checkpoints import CheckpointCompatibilityError
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.fork_overlays import carries_fork_overlay
from cayu.sessions.pending_action_contracts import (
    PendingActionQuery,
    PendingActionRecord,
    PendingActionResultTooLarge,
    PendingActionSession,
    PendingApprovalCall,
    human_attention_id,
)
from cayu.sessions.pending_actions import (
    manual_recovery_action_id,
    manual_recovery_identity,
    pending_action_evidence_round_from_checkpoint,
)
from cayu.sessions.queries import decode_session_cursor
from cayu.sessions.records import (
    EventRecord,
    PendingActionKind,
    Session,
    SessionStatusConflict,
)
from cayu.storage._knowledge_merge import (
    KnowledgeMergeOutOfDate,
    closed_out_of_date,
    merged_notes_json,
)
from cayu.storage._knowledge_rejection import verified_rejection
from cayu.tools.rounds import ToolRoundRecoveryRequest

if TYPE_CHECKING:
    from fastapi.params import Depends

    from cayu.knowledge.records import KnowledgeEntry
    from cayu.notices import Notice, NoticeStore
    from cayu.runtime.loop_policies import LoopPolicy
    from cayu.server.auth import AuthContext
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.sessions.store import SessionStore
    from cayu.storage._knowledge_merge import KnowledgeMergeNote
    from cayu.storage._knowledge_rejection import KnowledgeReviewRejection
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

_ITEM_ID_PREFIX = INBOX_ITEM_ID_PREFIX
_CURSOR_PREFIX = "inboxcursor_"
_LOCATOR_VERSION = INBOX_ITEM_ID_VERSION
_SEALED = "sealed"
_ITEM_ID_PATTERN = r"^inbox_[A-Za-z0-9_-]{1,8192}$"
_KIND_CODES = cast("dict[InboxItemKind, str]", INBOX_ITEM_KIND_CODES)
_KINDS_BY_CODE = {code: kind for kind, code in _KIND_CODES.items()}
_ATTENTION_KINDS: dict[InboxItemKind, AttentionKind] = {
    "approval": "tool_approval",
    "question": "user_input",
    "recovery": "manual_recovery",
}
_ACTION_LINKAGE = {"approval": "approval_id", "question": "input_id"}
# The abandonment reason a dismissed recovery item's session fails with; the
# person and their reason are its metadata.
_DISMISSAL_REASON = "inbox_dismissed"
# Kinds whose dismissal closes the session that waits on the person.
_CLOSABLE_KINDS = frozenset({"approval", "question"})
_RESOLVED_DECISIONS: dict[str, InboxSettledDecision] = {
    "approval": "approve",
    "question": "answer",
    "recovery": "recover",
}
_APPROVAL_DECISIONS: dict[ApprovalDecision, InboxSettledDecision] = {
    "approved": "approve",
    "denied": "deny",
    "expired": "expire",
}
_QUESTION_DECISIONS: dict[UserInputDecision, InboxSettledDecision] = {
    "answered": "answer",
    "expired": "expire",
}
# A pause is resolved once, so the resumption that claimed it is the first
# matching one after the pause; a bounded scan finds it without reading history.
_CLAIM_SCAN_PAGE = 50
_CLAIM_SCAN_PAGES = 20
_PENDING_SCAN_LIMIT = 200
_KNOWLEDGE_PAGE_MAX_BYTES = 262_144
_KNOWLEDGE_SCAN_PAGES = 10
_NO_STORE = {"Cache-Control": "private, no-store"}
_NOT_FOUND = "Inbox item not found."
_ZERO_COUNTS: dict[InboxItemKind, int] = {
    "approval": 0,
    "question": 0,
    "recovery": 0,
    "knowledge": 0,
    "notice": 0,
}

ItemIdPath = Annotated[str, Path(pattern=_ITEM_ID_PATTERN)]
InboxRoleQuery = Annotated[str | None, Query(max_length=NOTICE_ROLE_MAX_BYTES)]


@dataclass(frozen=True, slots=True)
class _SessionLocator:
    kind: InboxItemKind
    public_session_id: str
    sequence: int
    attention_id: str


@dataclass(frozen=True, slots=True)
class _KnowledgeLocator:
    entry_id: str
    revision: int


@dataclass(frozen=True, slots=True)
class _NoticeLocator:
    key: str
    occurrence: int


@dataclass(frozen=True, slots=True)
class _CheckedNotice:
    """An occurrence the caller may see: the record that was checked, its state, and what
    it said when it no longer waits. ``notice`` is a newer one when it wasn't kept."""

    locator: _NoticeLocator
    notice: Notice
    state: InboxItemState
    past: InboxItem | None


@dataclass(frozen=True, slots=True)
class _ClaimedQuestion:
    """The answer a call's question already received, as its claim binds it."""

    # The claimed answer's digest, which a rebuilt answer must equal; ``None`` when
    # the claim doesn't decode, so nothing can be rebuilt.
    digest: str | None = None
    # The fields of that answer, when its round's result reads it back.
    answer: dict[str, Any] | None = None
    # Who answered and why, from each resume naming the question: what a person
    # restating an answer the round can't read back is checked against.
    attributions: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class _RecoveryRoute:
    """How a recovery item's call is recovered: with no effect record, by the
    person's outcome; with one, through its matching registered reconciler."""

    offer: InboxRecovery
    record: ToolEffectRecord | None = None
    # The registered reconciler's detached spec, for a call with an effect record.
    spec: dict[str, Any] | None = None
    # The answer the call's question already received, for a call in its round.
    question: _ClaimedQuestion | None = None


@dataclass(frozen=True, slots=True)
class _SessionItem:
    """One pause re-derived from durable state, with its exact attention reference."""

    kind: InboxItemKind
    session: Session
    reference: HumanAttentionReference
    pending: PendingActionRecord | None


_encode = encode_inbox_id


def _decode(prefix: str, value: str) -> list[Any] | None:
    if not value.startswith(prefix):
        return None
    encoded = value.removeprefix(prefix)
    try:
        raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        document = json.loads(raw.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    if type(document) is not list or not document or document[0] != _LOCATOR_VERSION:
        return None
    return document


def _session_item_id(locator: _SessionLocator) -> str:
    return inbox_session_item_id(
        locator.kind, locator.public_session_id, locator.sequence, locator.attention_id
    )


def _knowledge_item_id(locator: _KnowledgeLocator) -> str:
    return inbox_knowledge_item_id(locator.entry_id, locator.revision)


def _decode_item_id(
    value: str,
) -> _SessionLocator | _KnowledgeLocator | _NoticeLocator | None:
    document = _decode(_ITEM_ID_PREFIX, value)
    if document is None or len(document) < 2 or type(document[1]) is not str:
        return None
    kind = _KINDS_BY_CODE.get(document[1])
    if kind in {"knowledge", "notice"} and len(document) == 4:
        name, number = document[2], document[3]
        if type(name) is str and name and type(number) is int and number >= 1:
            return (
                _KnowledgeLocator(name, number)
                if kind == "knowledge"
                else _NoticeLocator(name, number)
            )
        return None
    if kind is None or kind in {"knowledge", "notice"} or len(document) != 5:
        return None
    public_session_id, sequence, attention_id = document[2], document[3], document[4]
    if (
        type(public_session_id) is str
        and public_session_id
        and type(sequence) is int
        and sequence >= 1
        and type(attention_id) is str
    ):
        return _SessionLocator(kind, public_session_id, sequence, attention_id)
    return None


_Phase = Literal["actions", "notices", "knowledge"]


def _encode_cursor(phase: _Phase, after: str | None, *, sealed: bool = False) -> str:
    """A plain position, or with ``sealed`` one only this server's key can open."""

    return _encode(
        _CURSOR_PREFIX, [_LOCATOR_VERSION, phase, after, *((_SEALED,) if sealed else ())]
    )


def _decode_cursor(value: str) -> tuple[_Phase, str | None, bool]:
    """The phase, its position and whether that position is sealed."""

    document = _decode(_CURSOR_PREFIX, value)
    if document is not None and len(document) == 4 and document[3] == _SEALED:
        phase, after = document[1], document[2]
        # A decoded document can hold any JSON value, so check the type before
        # set membership: a list phase is unhashable.
        if (
            type(phase) is str
            and phase in {"actions", "notices", "knowledge"}
            and type(after) is str
        ):
            return cast("_Phase", phase), after, True
    elif document is not None and len(document) == 3:
        phase, after = document[1], document[2]
        try:
            if after is None and phase in ("knowledge", "notices"):
                return cast("_Phase", phase), None, False
            if phase == "notices" and type(after) is str and after:
                return "notices", after, False
            if phase == "knowledge" and type(after) is str:
                decode_knowledge_list_cursor(after)
                return "knowledge", after, False
            if phase == "actions" and type(after) is str:
                decode_session_cursor(after)
                return "actions", after, False
        except ValueError:
            pass
    raise HTTPException(
        status_code=422,
        detail="Invalid or expired inbox cursor. Restart the inbox listing.",
        headers=_NO_STORE,
    )


def _filter_fingerprint(filters: list[str | None]) -> str:
    # Keep the envelope bounded even for long valid filter values.
    return hashlib.sha256(json.dumps(filters, ensure_ascii=False).encode("utf-8")).hexdigest()


def _filtered_cursor(cursor: str | None, filters: list[str | None]) -> str | None:
    if cursor is None or not any(filters):
        return cursor
    document = _decode(_CURSOR_PREFIX, cursor)
    assert document is not None
    return _encode(_CURSOR_PREFIX, [*document, {"filters": _filter_fingerprint(filters)}])


def _unfilter_cursor(cursor: str, filters: list[str | None]) -> str:
    document = _decode(_CURSOR_PREFIX, cursor)
    if document is not None:
        bound = document[-1] if type(document[-1]) is dict else None
        if bound == {"filters": _filter_fingerprint(filters)}:
            return _encode(_CURSOR_PREFIX, document[:-1])
        if bound is None and not any(filters):
            return cursor
    raise HTTPException(
        status_code=422,
        detail="Invalid or expired inbox cursor. Restart the inbox listing.",
        headers=_NO_STORE,
    )


def _knowledge_operation_id(locator: _KnowledgeLocator, decision: str = "keep") -> str:
    """One reviewed approval per exact proposal revision, so a retry replays it."""

    digest = hashlib.sha256(
        json.dumps(
            [f"cayu.inbox.knowledge-{decision}.v1", locator.entry_id, locator.revision]
        ).encode("utf-8")
    ).hexdigest()
    return f"cayu-inbox-{decision}-{digest}"


def _decider(value: object) -> InboxDecider | None:
    if not isinstance(value, dict):
        return None
    try:
        actor = ResolutionActor.model_validate(value)
    except ValidationError:
        return None
    return InboxDecider(subject=actor.subject, tenant=actor.tenant, source=actor.source)


def _receipt_evidence(value: object) -> InboxSettlementEvidence | None:
    """The public receipt fields a reconciled terminal event recorded, or ``None``."""

    if not isinstance(value, dict):
        return None
    recorded = {key: item for key, item in value.items() if isinstance(key, str)}
    try:
        return InboxSettlementEvidence.model_validate(
            {name: recorded.get(name) for name in InboxSettlementEvidence.model_fields}
        )
    except ValidationError:
        return None


def _inbox_actor(auth_context: AuthContext | None) -> ResolutionActor | None:
    """The verified caller without claims, so a refreshed token repeats the same request."""

    if auth_context is None:
        return None
    try:
        return ResolutionActor(
            subject=auth_context.subject,
            tenant=auth_context.tenant,
            source=ResolutionActorSource.HTTP_AUTH,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_OPEN_ACCESS_ADOPTION_SUBJECT = "unauthenticated-local-development"


def _inbox_profile_adoption(
    auth_context: AuthContext | None, body: InboxProfileAdoption | None
) -> ExecutionProfileAdoptionIntent | None:
    """The adoption intent of the person settling, named the way the decision is."""

    if body is None:
        return None
    if auth_context is not None and body.requested_by is not None:
        raise HTTPException(
            status_code=400,
            detail="profile_adoption.requested_by is the authenticated caller and cannot be supplied.",
        )
    # Without authentication the request names its requester, or is recorded as
    # unauthenticated local development; it never claims verified provenance.
    requested_by = (
        _inbox_actor(auth_context)
        if auth_context is not None
        else ResolutionActor(
            subject=body.requested_by or _OPEN_ACCESS_ADOPTION_SUBJECT,
            source=ResolutionActorSource.REQUEST,
        )
    )
    assert requested_by is not None
    return ExecutionProfileAdoptionIntent(
        idempotency_key=body.idempotency_key, reason=body.reason, requested_by=requested_by
    )


def _conflict(code: InboxConflictCode, message: str, item: InboxItemState | None) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail=InboxConflict(code=code, message=message, item=item).model_dump(mode="json"),
        headers=_NO_STORE,
    )


# Adoption covers neither a changed tool set nor a changed provider or model.
_NOT_ADOPTABLE = frozenset(
    {ExecutionProfileComponentClass.DIRECT_TOOLS, ExecutionProfileComponentClass.PROVIDER_TARGET}
)
_QUESTION_PROFILE_CHANGED = (
    "This question was asked before the application changed ({changes}), and a question "
    "can't continue under the update the way an approval can. Answer it from a server "
    "running the configuration it was asked under, or dismiss it, which closes the session."
)


_RECOVERY_PROFILE_CHANGED = (
    "This call was made before the application changed ({changes}), and a recovery "
    "can't continue under the update. Recover it from a server running the configuration "
    "it was made under, or dismiss it, which ends the session."
)


def _refused_settlement(
    kind: str, exc: HTTPException, body: InboxSettleRequest
) -> tuple[InboxConflictCode, str]:
    """The conflict code and message for a decision the Runtime refused.

    Only an approval whose change can be adopted is offered ``profile_changed``,
    to be settled again with ``profile_adoption``. A refused adoption, or one
    already requested, stays a plain conflict. A question adopts a
    change to Cayu alone by itself and no other, and a session whose provider this server doesn't have can't continue here.
    A recovery adopts no change either.
    """

    cause = exc.__cause__
    if isinstance(cause, ProviderNotRegistered):
        return "not_settleable", str(exc.detail)
    if isinstance(cause, KnowledgeChangedSinceSeen):
        return "knowledge_changed", str(cause)
    # A run-settings mismatch is the same refusal with a narrower cause.
    if not isinstance(cause, ExecutionProfileMismatchError) or type(cause) not in (
        ExecutionProfileMismatchError,
        ExecutionProfileRunSettingsMismatch,
    ):
        return "conflict", str(exc.detail)
    if kind in ("question", "recovery"):
        changes = ", ".join(component.value for component in cause.changed_component_classes)
        template = _QUESTION_PROFILE_CHANGED if kind == "question" else _RECOVERY_PROFILE_CHANGED
        return "not_settleable", template.format(changes=changes)
    if body.profile_adoption is None and not _NOT_ADOPTABLE.intersection(
        cause.changed_component_classes
    ):
        return "profile_changed", str(exc.detail)
    return "conflict", str(exc.detail)


def _require_review_recipient(body: InboxSettleRequest, auth_context: AuthContext | None) -> None:
    review = body.review_reference
    if review is not None and (
        auth_context is None
        or review.context.recipient != auth_context.subject
        or review.context.tenant != auth_context.tenant
    ):
        raise HTTPException(
            status_code=403, detail="Human-review recipient does not match authentication."
        )


def _state_conflict(state: InboxItemState) -> HTTPException:
    if state.settlement is not None and state.settlement.decision == "expire":
        if state.kind in ("notice", "question"):
            return _conflict("expired", "The question expired before anyone answered it.", state)
        return _conflict("expired", "The approval expired before anyone decided it.", state)
    if state.settlement is not None:
        return _conflict("already_settled", "This item was already settled.", state)
    if state.status == "superseded":
        return _conflict("superseded", "This item was replaced before it was settled.", state)
    return _conflict(
        "unavailable", "The item's current state can't be read right now. Try again.", state
    )


def _knowledge_item(
    entry: KnowledgeEntry,
    cayu_app: Any,
    dropped: dict[str, Any] | None = None,
    merged: tuple[KnowledgeMergeNote, ...] | None = None,
    *,
    listed: bool = False,
) -> InboxItem:
    """The item of pending ``entry``; ``dropped`` is what ``earlier_drop`` found, and
    ``merged`` the notes it was made from, whose text a ``listed`` item leaves out."""

    redacted = cayu_app.redact_json(entry.text)
    detail = redacted
    edit = proposed_edit_record(entry)
    if edit is not None:
        # Which entry it edits, who proposed it and why come before the new text.
        why = cayu_app.redact_json(
            f"Edit of {edit['entry_id']} proposed by {edit['proposer']}: {edit['reason']}"
        )
        detail = f"{why}\n\n{redacted}"
    note = evidence_change_note(
        entry.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY), retires=proposes_retirement(entry)
    )
    if note is not None:
        # Also for a new text that came with a flag, which has no reason of its own here.
        detail = f"{note}\n\n{redacted}"
    changed, change_reason = knowledge_correction_target(entry), proposed_change_reason(entry)
    if changed is not None and change_reason is not None:
        # A model's change of a kept entry: what it asks for and why, before the text.
        asks = "Retire" if proposes_retirement(entry) else "Revise"
        why = cayu_app.redact_json(
            f"{asks} {changed[0].entry_id}, proposed by the agent: {change_reason}"
        )
        detail = f"{why}\n\n{detail}"
    before = None
    if dropped is not None:
        before = InboxKnowledgeEarlierDrop(**cayu_app.redact_json(dropped))
        # First, for whoever is shown only the detail. The whole reason is in the field.
        by = "" if before.decided_by is None else f" by {before.decided_by}"
        reason = "" if before.reason is None else f": {knowledge_excerpt(before.reason)}"
        detail = f"Dropped before{by}{reason}\n\n{detail}"
    preview = knowledge_excerpt(detail, INBOX_DETAIL_CHARS)
    decisions = list(INBOX_DECISIONS["knowledge"])
    if merged is not None:
        preview = merge_detail(preview, merged, listed=listed)
        if not can_be_kept(merged):
            decisions.remove("keep")
    title = cayu_app.redact_json(entry.title) or knowledge_excerpt(redacted)
    return InboxItem(
        id=_knowledge_item_id(_KnowledgeLocator(entry.id, entry.revision)),
        kind="knowledge",
        created_at=entry.updated_at,
        title=title or "Knowledge proposal",
        detail=preview or None,
        knowledge=InboxKnowledgeProposal(
            entry_id=entry.id,
            revision=entry.revision,
            kind=entry.kind,
            merges=None
            if merged is None or listed
            else [
                MergedKnowledgeNote(**note)
                for note in merged_notes_json(merged, cayu_app.redact_json)
            ],
            dropped_before=before,
        ),
        decisions=decisions,
    )


def _notice_item(notice: Notice, cayu_app: Any) -> InboxItem:
    text = None if notice.text is None else cayu_app.redact_json(notice.text)
    title, question = cayu_app.redact_json(notice.title), notice.question
    return InboxItem(
        id=inbox_notice_item_id(notice.key, notice.occurrence),
        kind="notice",
        created_at=notice.raised_at,
        title=title,
        # The whole text: a notice is one bounded record (``NOTICE_RECORD_MAX_BYTES``).
        detail=text,
        notice=InboxNotice(
            key=notice.key,
            occurrence=notice.occurrence,
            severity=notice.severity,
            **shown_details(notice, cayu_app.redact_json),
            answer_by=None if question is None else question.answer_by,
        ),
        question=None if question is None else title,
        options=[] if question is None else [cayu_app.redact_json(c) for c in question.choices],
        decisions=["acknowledge" if question is None else "answer"],
    )


def _notice_state(
    notice: Notice | None, locator: _NoticeLocator, cayu_app: Any
) -> InboxItemState | None:
    """The occurrence's state; ``None`` when the store never had it."""

    if notice is None or notice.occurrence < locator.occurrence:
        return None
    item_id = inbox_notice_item_id(locator.key, locator.occurrence)
    if notice.occurrence > locator.occurrence:
        # It was raised again, and the store didn't keep this occurrence.
        return InboxItemState(id=item_id, kind="notice", status="superseded")
    if notice.waits_on_person:
        return _pending_state(_notice_item(notice, cayu_app))
    if notice.question_state == "expired":
        assert notice.question is not None and notice.question.answer_by is not None
        settlement = InboxSettlement(decision="expire", decided_at=notice.question.answer_by)
    elif notice.acknowledged_at is not None:
        settlement = InboxSettlement(
            decision="acknowledge" if notice.answer is None else "answer",
            answer=None if notice.answer is None else cayu_app.redact_json(notice.answer.text),
            reason=notice.acknowledged_reason,
            decided_by=None
            if notice.acknowledged_by is None
            else InboxDecider(subject=notice.acknowledged_by),
            decided_at=notice.acknowledged_at,
        )
    elif notice.resolved_at is None:
        # Asked again, as a new occurrence, before anyone settled this one.
        return InboxItemState(id=item_id, kind="notice", status="superseded")
    else:
        settlement = InboxSettlement(
            decision="resolve",
            reason=cayu_app.redact_json(notice.resolved_reason),
            decided_at=notice.resolved_at,
        )
    return InboxItemState(id=item_id, kind="notice", status="settled", settlement=settlement)


def _inbox_approval(
    context: dict[str, Any] | None,
    action: PendingActionRecord,
    cayu_app: Any,
    *,
    unchecked: bool = False,
) -> InboxApproval | None:
    """The inbox's view of a pending action's redacted ``approval_context``."""

    if context is None:
        return None
    return InboxApproval(
        tool_effect=context["tool_effect"],
        policy=context.get("policy"),
        matched_taint_labels=context.get("matched_taint_labels", []),
        taint_sources=[
            InboxTaintSource(
                tool_name=source["tool_name"],
                event_id=(
                    None
                    if source.get("event_sequence") is None
                    else public_event_id(source["event_sequence"])
                ),
                taint_labels=source["taint_labels"],
            )
            for source in context.get("taint_sources", [])
        ],
        calls=_inbox_calls(action.approval_calls, cayu_app, unchecked=unchecked),
    )


def _inbox_calls(
    calls: tuple[PendingApprovalCall, ...] | None,
    cayu_app: Any,
    *,
    unchecked: bool = False,
) -> list[InboxApprovalCall] | None:
    if calls is None:
        return None
    return [
        InboxApprovalCall(
            tool_name=cayu_app.redact_json(call.tool_name),
            on_grant="unchecked" if unchecked and call.on_grant == "eligible" else call.on_grant,
            reason=cayu_app.redact_json(call.reason),
            planned_runs=[
                InboxPlannedRun(**cayu_app.redact_json(run.model_dump()))
                for run in call.planned_runs
            ],
        )
        for call in calls
    ]


def _with_revalidated_calls(item: InboxItem, revalidation: Any, cayu_app: Any) -> InboxItem:
    """Replace profile-mismatched ``unchecked`` outcomes with read-only revalidation results."""

    if revalidation is None:
        return item
    listed = (
        item.question_calls
        if item.kind == "question"
        else None
        if item.approval is None
        else item.approval.calls
    )
    if listed is None or len(listed) != len(revalidation.settled_call_ids):
        return item
    updated: list[InboxApprovalCall] = []
    for call_id, call in zip(revalidation.settled_call_ids, listed, strict=True):
        if call.on_grant not in {"eligible", "unchecked"}:
            updated.append(call)
        elif call_id in revalidation.refusals:
            updated.append(
                call.model_copy(
                    update={
                        "on_grant": "refused",
                        "reason": cayu_app.redact_json(revalidation.refusals[call_id]),
                        "planned_runs": [],
                    }
                )
            )
        elif call_id in revalidation.unchecked:
            updated.append(call.model_copy(update={"on_grant": "unchecked"}))
        else:
            updated.append(call.model_copy(update={"on_grant": "eligible"}))
    if item.kind == "question":
        return item.model_copy(update={"question_calls": updated})
    assert item.approval is not None
    return item.model_copy(update={"approval": item.approval.model_copy(update={"calls": updated})})


def _inbox_item_matches_query(item: InboxItem, q: str | None) -> bool:
    """Match only the redacted public projection, never quarantined source fields."""
    if q is None:
        return True
    values = [
        item.kind,
        item.session_id,
        item.agent_name,
        item.title,
        item.detail,
        item.tool_name,
        item.question,
        *item.options,
        *(() if item.approval is None else item.approval.matched_taint_labels),
    ]
    listed = item.question_calls if item.approval is None else item.approval.calls
    for call in listed or ():
        values.extend((call.tool_name, call.reason))
        for run in call.planned_runs:
            values.extend((run.tool_name, run.place, run.reason))
    if item.knowledge is not None:
        values.extend((item.knowledge.entry_id, item.knowledge.kind))
    if item.notice is not None:
        values.extend((item.notice.key, item.notice.role, item.notice.agent))
        values.extend(field.value for field in item.notice.fields)
    folded_query = q.casefold()
    return any(value is not None and folded_query in value.casefold() for value in values)


def _listed_kind(action: PendingActionRecord) -> InboxItemKind | None:
    # A delegated parent is navigation to its child, which is listed itself, and a
    # legacy action without an incarnation has no exact identity to settle.
    kind = PENDING_KINDS.get(action.kind)
    return None if kind is None or action.attention_id is None else kind


def _event_reference(
    kind: InboxItemKind, session: Session, record: EventRecord, attention_id: str
) -> HumanAttentionReference | None:
    """The exact reference of a pause that is no longer pending, from its source event.

    A recovery item is read with the recovery-specific fields, as pending-action
    reads project it: a sibling call that crashed in an ``ask_user`` round names
    its own call, not the question's.
    """

    assert session.instance_id is not None
    event = record.event
    if kind == "recovery":
        identity = manual_recovery_identity(event.payload)
        if identity is None:
            return None
        round_id, tool_call_id = identity.round_id, identity.tool_call_id
        action_id = manual_recovery_action_id(session.id, record, identity)
    else:
        action_id = private_event_linkage_value(event, field_name=_ACTION_LINKAGE[kind])
        round_id = private_event_linkage_value(event, field_name="tool_round_id")
        tool_call_id = private_event_linkage_value(event, field_name="tool_call_id")
        if action_id is None:
            return None
    try:
        return HumanAttentionReference(
            attention_id=attention_id,
            session_id=session.id,
            session_instance_id=session.instance_id,
            kind=_ATTENTION_KINDS[kind],
            action_id=action_id,
            round_id=round_id,
            tool_call_id=tool_call_id,
            source_sequence=record.sequence,
        )
    except ValidationError:
        # The locator names another incarnation of the session or another action.
        return None


def _proposal_content(entry: KnowledgeEntry) -> dict[str, Any]:
    """Everything a status change leaves as it was."""

    return entry.model_dump(exclude={"revision", "status", "updated_at"})


def _pending_state(item: InboxItem) -> InboxItemState:
    return InboxItemState(
        id=item.id,
        kind=item.kind,
        status="pending",
        session_id=item.session_id,
        agent_name=item.agent_name,
        item=item,
    )


@dataclass(frozen=True, slots=True)
class InboxOperations:
    """The inbox's list, count, read and settle, for one store and access gate.

    The control plane's inbox routes call them, and so does the scoped inbox of
    ``cayu.server.scoped_inbox``. Each takes the verified caller (``None`` under
    open local access) and raises ``HTTPException`` as the routes answer.
    """

    page: Callable[..., Awaitable[InboxPage]]
    counts: Callable[..., Awaitable[InboxCounts]]
    state: Callable[[str, AuthContext | None], Awaitable[InboxItemState]]
    settle: Callable[[str, InboxSettleRequest, AuthContext | None], Awaitable[InboxSettleResponse]]
    pending_item: Callable[..., InboxItem]
    ask: Callable[[str, str, AuthContext | None], Awaitable[InboxAskConversation]]
    conversation: Callable[[str, AuthContext | None], Awaitable[InboxAskConversation]]


def inbox_operations(
    *,
    cayu_app: Any,
    session_store: SessionStore,
    knowledge_review_workflow: Callable[[], KnowledgeReviewWorkflow] | None,
    continuation_loop_policies: Callable[[str], Awaitable[tuple[LoopPolicy, ...]]],
    inbox_gate: InboxAccessGate,
    inbox_cursor: InboxCursorSeal,
    control_plane_roles: ControlPlaneRoles | None = None,
    notice_store: NoticeStore | None = None,
) -> InboxOperations:
    """Build the inbox's operations over ``cayu_app``'s sessions, notices and knowledge.

    ``control_plane_roles`` says which callers have full access; without it, every
    caller has. ``notice_store`` is the application's (``cayu_app.notice_store``);
    without it the inbox lists no notices.
    """

    from cayu.server.routes import (
        _accepted_detached_mutation,
        _clean_optional_query_value,
        _knowledge_reviewer_attribution,
        _serialize_pending_action,
        _serialize_session_base,
        _serialize_session_cursor,
    )

    async def session_titles(actions: list[PendingActionRecord]) -> dict[str, str | None]:
        """The page's session titles in one store read; none when it can't say."""

        ids = tuple(dict.fromkeys(action.session.id for action in actions))
        try:
            return await read_titles(session_store, ids, cayu_app.redact_json)
        except HTTPException:
            return {}

    def pending_item(
        kind: InboxItemKind,
        action: PendingActionRecord,
        titles: dict[str, str | None] | None = None,
        recovery: InboxRecovery | None = None,
    ) -> InboxItem:
        assert action.attention_id is not None
        projected = _serialize_pending_action(cayu_app, action)
        stored = projected.get("decision") if kind == "approval" else None
        title = projected["title"]
        if stored:
            actor = f" by {stored['decided_by']}" if stored.get("decided_by") else ""
            when = f" at {stored['decided_at']}" if stored.get("decided_at") else ""
            title = (
                f"Decision recorded ({stored['decision']}){actor}{when}. Waiting to finish. {title}"
            )
        locator = _SessionLocator(
            kind, projected["session"]["id"], action.event.sequence, action.attention_id
        )
        differs = getattr(cayu_app, "_session_execution_profile_differs", None)
        unchecked = (
            kind in {"approval", "question"}
            and differs is not None
            and bool(differs(action.session))
        )
        return InboxItem(
            id=_session_item_id(locator),
            kind=kind,
            attention_id=action.attention_id,
            session_id=locator.public_session_id,
            session_title=(titles or {}).get(action.session.id),
            agent_name=projected["session"]["agent_name"],
            created_at=action.event.event.timestamp,
            title=title,
            detail=projected["detail"],
            tool_name=projected["tool_name"],
            arguments_unavailable_reason=(
                None
                if kind not in {"approval", "recovery"}
                else "quarantined"
                if cayu_app.human_review_configured
                else "no_review_policy"
            ),
            approval=_inbox_approval(
                projected.get("approval_context"), action, cayu_app, unchecked=unchecked
            )
            if kind == "approval"
            else None,
            question=projected["question"],
            options=projected["options"],
            question_calls=_inbox_calls(action.question_calls, cayu_app, unchecked=unchecked),
            decisions=(
                []
                if stored
                else ["dismiss"]
                if kind == "recovery" and recovery is None
                else inbox_decisions(kind, action.session.execution_deadline)
            ),
            recovery=recovery,
            execution_deadline=action.session.execution_deadline,
        )

    async def listed_item(
        kind: InboxItemKind,
        action: PendingActionRecord,
        titles: dict[str, str | None] | None = None,
    ) -> InboxItem:
        """A pending item; a recovery item says whether and how it can be recovered."""

        recovery = None
        if kind == "recovery" and action.round_id is not None and action.tool_call_id is not None:
            try:
                # The listed identity, so a page never loads its sessions one by one.
                route = await recovery_route(
                    action.session,
                    action.round_id,
                    action.tool_call_id,
                    input_id=action.input_id,
                )
            except (RuntimeError, ValueError):
                # A record or checkpoint that doesn't decode leaves the item to dismiss;
                # it never fails the listing.
                route = None
            recovery = None if route is None else route.offer
        return pending_item(kind, action, titles, recovery)

    async def recovery_command_summary(action: PendingActionRecord) -> InboxCommandSummary | None:
        """What the call's runner commands ran, from their ``runner.exec.started`` events.

        The newest starts of the tool are read back to the call's own
        ``tool.call.started``, so the read stays bounded however long the session is.
        """

        try:
            records = await session_store.query_events(
                EventQuery(
                    session_id=action.session.id,
                    event_types=(EventType.TOOL_CALL_STARTED, EventType.RUNNER_EXEC_STARTED),
                    tool_name=action.tool_name,
                    order_by=EventOrder.SEQUENCE_DESC,
                    limit=_PENDING_SCAN_LIMIT,
                )
            )
        except (RuntimeError, TypeError, ValueError):
            return None
        summaries = []
        reached_start = False
        for record in records:
            payload = record.event.payload
            if (
                payload.get("tool_call_id") != action.tool_call_id
                or payload.get("tool_round_id") != action.round_id
            ):
                continue
            if record.event.type is EventType.TOOL_CALL_STARTED:
                reached_start = True
                break
            summary = stored_command_summary(payload.get("command"))
            if summary is not None:
                summaries.append(summary)
        if not reached_start and (summaries or len(records) >= _PENDING_SCAN_LIMIT):
            # Earlier commands of the call may lie past the rows read back: their
            # names are withheld and the class can't be narrower than unknown.
            summaries.append({"programs": [], "effect_class": "unknown", "programs_withheld": True})
        merged = merged_command_summary(summaries[::-1])
        return None if merged is None else InboxCommandSummary.model_validate(merged)

    def retains_paused_round(checkpoint: dict[str, Any] | None) -> bool:
        """Whether the checkpoint keeps a paused round recovery can continue: one that
        recorded its invocation's step bound, as manual recovery requires."""

        try:
            for read in (
                pending_tool_round_from_checkpoint,
                pending_approval_from_checkpoint,
                pending_user_input_from_checkpoint,
            ):
                pending = read(checkpoint)
                if pending is not None:
                    return pending.max_steps is not None or pending.max_steps_unbounded is True
        except (RuntimeError, TypeError, ValueError):
            return False
        return False

    async def recovery_route(
        session: Session | PendingActionSession,
        round_id: str,
        tool_call_id: str,
        *,
        input_id: str | None = None,
    ) -> _RecoveryRoute | None:
        """How the call can be recovered, or ``None`` when it can only be dismissed.

        A call with no effect record (a lost terminal write, a crashed approval or
        question round) takes the person's outcome. An external call takes evidence
        only when the tool's reconciler is registered here with the fingerprint the
        call was dispatched under; a person's word alone never settles it. A call in
        an answered question's round carries that answer: read back from the round,
        or, for an external call, restated by the person and checked against who
        answered it.
        """

        try:
            record = await ToolEffectStateOwner(session_store).resolve_call(
                session, tool_round_id=round_id, tool_call_id=tool_call_id
            )
        except ToolEffectConflict:
            return None

        async def checkpoint() -> dict[str, Any] | None:
            try:
                return await session_store.load_checkpoint(session.id)
            except (RuntimeError, TypeError, ValueError):
                return None

        if record is None:
            # Manual recovery continues the paused round the checkpoint keeps; a session
            # that failed without one can only be dismissed.
            loaded = await checkpoint()
            if not retains_paused_round(loaded):
                return None
            question = (
                None if input_id is None else await answered_question(session, loaded, input_id)
            )
            if question is not None and question.answer is None:
                return None
            return _RecoveryRoute(
                InboxRecovery(
                    evidence="outcome", answer_required=input_id is not None and question is None
                ),
                question=question,
            )
        agent = cayu_app._agents.get(record.intent.agent_name)
        tool = None if agent is None else agent.tools.get(record.intent.tool_name)
        reconciler = None if tool is None else tool.effect_reconciler
        if reconciler is None or reconciler.fingerprint != record.intent.reconciler_fingerprint:
            return None
        pause_id = record.intent.pause_id
        question = (
            None
            if pause_id is None
            else await answered_question(session, await checkpoint(), pause_id)
        )
        if question is not None and question.answer is None and not question.attributions:
            return None
        spec = reconciler.material()
        return _RecoveryRoute(
            InboxRecovery(
                evidence="lookup" if spec["supports_lookup"] else "structured",
                evidence_schema=spec["result_schema"],
                answer_required=pause_id is not None
                and (question is None or question.answer is None),
            ),
            record,
            spec,
            question,
        )

    async def answered_question(
        session: Session | PendingActionSession,
        checkpoint: dict[str, Any] | None,
        input_id: str,
    ) -> _ClaimedQuestion | None:
        """The answer the round's question already received, or ``None`` before one.

        It is read back from the question's call result and the resume naming who
        answered and why, so the person recovering a crashed call needn't repeat
        someone else's. A claim that doesn't decode, or names another question,
        has no answer to read back or restate.
        """

        try:
            _pending, intent = user_input_lifecycle_authority_from_checkpoint(checkpoint)
        except (RuntimeError, TypeError, ValueError):
            return _ClaimedQuestion()
        if intent is None:
            return None
        if intent.input_id != input_id:
            return _ClaimedQuestion(digest=intent.answer_request_digest)
        try:
            pending_round = pending_action_evidence_round_from_checkpoint(checkpoint)
            records = await session_store.query_events(
                EventQuery(
                    session_id=session.id,
                    event_types=(EventType.TOOL_CALL_COMPLETED, EventType.SESSION_RESUMED),
                    model_step_id=intent.model_step_id,
                )
            )
        except (RuntimeError, TypeError, ValueError):
            return _ClaimedQuestion(digest=intent.answer_request_digest)
        answered = [
            *(record.event for record in records),
            *(() if pending_round is None else staged_terminal_events(pending_round)),
        ]
        # The answer's own resume names who answered and why; a later recovery's
        # resume names the recoverer, which the claim's digest tells apart.
        attributions = tuple(
            {
                "resolved_by": event.payload.get("resolved_by"),
                "reason": event.payload.get("reason"),
            }
            for event in answered
            if event.type is EventType.SESSION_RESUMED and event.payload.get("input_id") == input_id
        )
        question = _ClaimedQuestion(digest=intent.answer_request_digest, attributions=attributions)
        result = next(
            (
                event.payload.get("result")
                for event in answered
                if event.type is EventType.TOOL_CALL_COMPLETED
                and event.payload.get("tool_call_id") == intent.tool_call_id
                and event.payload.get("input_id") == input_id
            ),
            None,
        )
        if not isinstance(result, dict):
            return question
        answer = claimed_answer(
            session,
            question,
            input_id,
            answer=result.get("content"),
            structured=result.get("structured"),
            artifacts=result.get("artifacts") or [],
        )
        # An answer read back that rebuilds under none of its attributions (a reviewed
        # one, or one whose recorded reason was redacted) can't be restated either.
        return replace(question, answer=answer, attributions=() if answer is None else attributions)

    def claimed_answer(
        session: Session | PendingActionSession,
        question: _ClaimedQuestion,
        input_id: str,
        *,
        answer: Any,
        structured: Any = None,
        artifacts: list[Any] | None = None,
    ) -> dict[str, Any] | None:
        """The answer's fields under whichever of its attributions the claim binds,
        or ``None`` when none rebuilds the claimed answer exactly."""

        for attribution in question.attributions:
            reason = attribution["reason"]
            fields = {
                "session_id": cayu_app.project_session_id_for_exposure(session.id),
                "input_id": input_id,
                "answer": answer,
                "structured": structured,
                "artifacts": artifacts or [],
                "metadata": {} if reason is None else {USER_INPUT_DECISION_REASON_KEY: reason},
                "resolved_by": attribution["resolved_by"],
            }
            try:
                # The claim binds the private session id, which recovery resolves to.
                digest = user_input_answer_request_digest(
                    UserInputResponse.model_validate({**fields, "session_id": session.id})
                )
            except ValueError:
                continue
            if digest == question.digest:
                return fields
        return None

    # ── Approvals, questions and recovery items ──────────────────────────────

    async def resolve_session_item(locator: _SessionLocator) -> _SessionItem | None:
        try:
            session_id = await cayu_app._resolve_public_session_id(locator.public_session_id)
        except ValueError:
            return None
        session = await session_store.load(session_id)
        if session is None or session.instance_id is None or carries_fork_overlay(session.metadata):
            # A controller's fork waits for its controller: none of its items is a person's.
            return None
        try:
            page = await session_store.query_pending_actions(
                PendingActionQuery(session_id=session.id, limit=_PENDING_SCAN_LIMIT)
            )
        except (CheckpointCompatibilityError, PendingActionResultTooLarge):
            page = None
        for action in () if page is None else page.actions:
            if (
                action.attention_id == locator.attention_id
                and action.event.sequence == locator.sequence
                and PENDING_KINDS.get(action.kind) == locator.kind
            ):
                request = HumanAttentionRequest.from_pending_action(action)
                assert request is not None
                return _SessionItem(locator.kind, session, request.reference, action)
        records = await session_store.query_events(
            EventQuery(session_id=session.id, after_sequence=locator.sequence - 1, limit=1)
        )
        if not records or records[0].sequence != locator.sequence:
            return None
        reference = _event_reference(locator.kind, session, records[0], locator.attention_id)
        if reference is None and locator.kind == "recovery":
            reference = await round_call_reference(session, records[0], locator.attention_id)
        if reference is None:
            return None
        return _SessionItem(locator.kind, session, reference, None)

    async def round_call_reference(
        session: Session, record: EventRecord, attention_id: str
    ) -> HumanAttentionReference | None:
        """A recovery item whose source event names its round but not the call.

        A session interrupted by recovery after its worker died names only the round;
        the pending-action read took the call from the round itself. Once the item is
        settled the round is gone, so the call is the one of the round's started calls
        whose attention identity the locator names.
        """

        assert session.instance_id is not None
        round_id = record.event.payload.get("tool_round_id")
        if not isinstance(round_id, str):
            return None
        started = await session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=(EventType.TOOL_CALL_STARTED,),
                before_sequence=record.sequence,
                order_by=EventOrder.SEQUENCE_DESC,
                limit=_PENDING_SCAN_LIMIT,
            )
        )
        for candidate in started:
            payload = candidate.event.payload
            tool_call_id = payload.get("tool_call_id")
            if (
                payload.get("tool_round_id") == round_id
                and isinstance(tool_call_id, str)
                and human_attention_id(
                    session_id=session.id,
                    session_instance_id=session.instance_id,
                    kind=PendingActionKind.MANUAL_RECOVERY,
                    discriminator=round_id,
                    tool_call_id=tool_call_id,
                )
                == attention_id
            ):
                return HumanAttentionReference(
                    attention_id=attention_id,
                    session_id=session.id,
                    session_instance_id=session.instance_id,
                    kind="manual_recovery",
                    action_id=round_id,
                    round_id=round_id,
                    tool_call_id=tool_call_id,
                    source_sequence=record.sequence,
                )
        return None

    async def claimed_record(
        item: _SessionItem,
    ) -> tuple[EventRecord, InboxSettledDecision] | None:
        """The durable decision event and the decision it records, including recovered
        sibling calls."""

        reference = item.reference
        after = reference.source_sequence
        event_types = (
            # An abandoned session's failure dismisses the calls it left unknown.
            (
                EventType.TOOL_CALL_COMPLETED,
                EventType.TOOL_CALL_FAILED,
                EventType.TOOL_CALL_BLOCKED,
                EventType.SESSION_FAILED,
            )
            if item.kind == "recovery"
            # A denial that ended its session after a profile change has no
            # resumption; its denial event is the decision. Closing or stopping the
            # session while it waited dismisses the item.
            else (*APPROVAL_DECISION_EVENT_TYPES, EventType.SESSION_INTERRUPTED)
            if item.kind == "approval"
            else (EventType.SESSION_RESUMED, EventType.SESSION_FAILED)
        )
        for _page in range(_CLAIM_SCAN_PAGES):
            records = await session_store.query_events(
                EventQuery(
                    session_id=item.session.id,
                    event_types=event_types,
                    after_sequence=after,
                    limit=_CLAIM_SCAN_PAGE,
                )
            )
            for record in records:
                payload = record.event.payload
                decision: InboxSettledDecision | None = None
                if item.kind == "approval":
                    if payload.get("approval_id") == reference.action_id:
                        recorded = recorded_approval_decision(record.event)
                        decision = None if recorded is None else _APPROVAL_DECISIONS[recorded]
                    if (
                        decision is None
                        and approval_ended_with_session(record.event) == reference.action_id
                    ):
                        # The request may have paused again after its decision.
                        earlier = await approval_decision_record(
                            session_store, reference, after=None, before=reference.source_sequence
                        )
                        if earlier is not None:
                            return earlier[0], _APPROVAL_DECISIONS[earlier[1]]
                        decision = "dismiss"
                elif item.kind == "question":
                    recorded_question = recorded_user_input_decision(
                        record.event, reference.action_id
                    )
                    if recorded_question is not None:
                        decision = _QUESTION_DECISIONS[recorded_question]
                    elif record.event.type == EventType.SESSION_FAILED and abandonment_settles(
                        payload, reference
                    ):
                        # The request may have paused again after its answer or expiry.
                        earlier = await user_input_decision_record(
                            session_store, reference, after=None, before=reference.source_sequence
                        )
                        if earlier is not None:
                            return earlier[0], _QUESTION_DECISIONS[earlier[1]]
                        decision = "dismiss"
                elif record.event.type is EventType.SESSION_FAILED:
                    if abandonment_settles(payload, reference):
                        decision = "dismiss"
                elif (
                    item.kind == "recovery"
                    and payload.get("tool_round_id") == reference.round_id
                    and payload.get("tool_call_id") == reference.tool_call_id
                    and manual_recovery_settlement(record.event) is not None
                ):
                    decision = _RESOLVED_DECISIONS[item.kind]
                if decision is not None:
                    return record, decision
            if len(records) < _CLAIM_SCAN_PAGE:
                break
            after = records[-1].sequence
        if item.kind == "question":
            receipt = await session_store.load_runtime_publication_receipt(
                item.session.id, f"user-input-close:{reference.action_id}"
            )
            if (
                receipt is not None
                and receipt.kind == "user-input-close"
                and receipt.intent.get("input_id") == reference.action_id
            ):
                earlier = await user_input_decision_record(
                    session_store, reference, after=None, before=reference.source_sequence
                )
                if earlier is not None:
                    return earlier[0], _QUESTION_DECISIONS[earlier[1]]
        return None

    async def claimed_settlement(item: _SessionItem) -> InboxSettlement | None:
        """The durable decision and its attribution, or a failed session's dismissal."""

        claimed = await claimed_record(item)
        if claimed is None:
            return await failed_round_dismissal(item) if item.kind == "recovery" else None
        record, decision = claimed
        attribution = record.event.payload
        decider = "resolved_by"
        decided_at = record.event.timestamp
        closed = closed_approval_decision(record.event) if item.kind == "approval" else None
        if record.event.type is EventType.SESSION_INTERRUPTED:
            decider = "requested_by"
        elif closed is not None:
            # Decided before the close, by somebody whose decision no other event names.
            attribution = closed
            if type(closed.get("decided_at")) is str:
                decided_at = datetime.fromisoformat(closed["decided_at"])
        elif record.event.type is EventType.SESSION_FAILED and decision == "deny":
            # The denial ended its session, and its own event was never written.
            attribution = (
                stranded_approval_denial(
                    await session_store.load_checkpoint(item.session.id), item.reference.action_id
                )
                or {}
            )
        elif record.event.type is EventType.SESSION_FAILED:
            metadata = attribution.get("metadata")
            attribution = metadata if isinstance(metadata, dict) else {}
        return InboxSettlement(
            decision=decision,
            decided_by=_decider(cayu_app.redact_json(attribution.get(decider))),
            decided_at=decided_at,
            reason=cayu_app.redact_json(attribution.get("reason"))
            if type(attribution.get("reason")) is str
            else None,
            evidence=_receipt_evidence(
                cayu_app._project_persisted_event_record_for_exposure(record).event.payload.get(
                    "receipt_evidence"
                )
            )
            if decision == "recover" and record.event.payload.get("effect_reconciled") is True
            else None,
        )

    async def failed_round_dismissal(item: _SessionItem) -> InboxSettlement | None:
        """The dismissal of a call whose session had already failed when it was abandoned.

        Such a session keeps its own failure as its terminal evidence, so no
        ``session.failed`` names the call: its abandonment record does, with the person
        and reason as its metadata.
        """

        record = abandoned_session_from_checkpoint(
            await session_store.load_checkpoint(item.session.id)
        )
        if (
            record is None
            or not abandoned_after_failure(record)
            or not abandonment_settles(abandoned_session_failure_payload(record), item.reference)
        ):
            return None
        metadata = record["metadata"]
        reason = metadata.get("reason")
        return InboxSettlement(
            decision="dismiss",
            decided_by=_decider(cayu_app.redact_json(metadata.get("resolved_by"))),
            decided_at=datetime.fromisoformat(record["after_failure"]["abandoned_at"]),
            reason=cayu_app.redact_json(reason) if type(reason) is str else None,
        )

    async def session_item_state(item: _SessionItem) -> InboxItemState:
        if item.pending is not None:
            titles = await session_titles([item.pending])
            return _pending_state(await listed_item(item.kind, item.pending, titles))
        public_session_id = cayu_app.project_session_id_for_exposure(item.session.id)
        locator = _SessionLocator(
            item.kind,
            public_session_id,
            item.reference.source_sequence,
            item.reference.attention_id,
        )

        def state(
            status: InboxItemStatus, settlement: InboxSettlement | None = None
        ) -> InboxItemState:
            return InboxItemState(
                id=_session_item_id(locator),
                kind=item.kind,
                status=status,
                session_id=public_session_id,
                agent_name=_serialize_session_base(cayu_app, item.session)["agent_name"],
                settlement=settlement,
            )

        settlement = await claimed_settlement(item)
        if settlement is not None:
            return state("settled", settlement)
        observation = await observe_human_attention(session_store, item.reference)
        observed: dict[str, InboxSettledDecision] = {
            "resolved": _RESOLVED_DECISIONS[item.kind],
            "cancelled": "recover" if item.kind == "recovery" else "deny",
            "expired": "expire",
        }
        if observation.state in observed:
            # It may have settled after the first read, which says who decided and how.
            settlement = await claimed_settlement(item)
            return state(
                "settled",
                settlement or InboxSettlement(decision=observed[observation.state]),
            )
        if observation.state == "superseded":
            return state("superseded")
        return state("unavailable")

    async def same_request_recorded(
        item: _SessionItem, request: ToolApprovalRequest | UserInputResponse
    ) -> bool:
        """Whether the Runtime already holds exactly this decision, by digest."""

        session_id = item.session.id
        action_id = item.reference.action_id
        if isinstance(request, ToolApprovalRequest):
            close_kind = "approval-close"
            digest = approval_resolution_request_digest(request)
        else:
            close_kind = "user-input-close"
            digest = user_input_resolution_request_digest(request)
        receipt = await session_store.load_runtime_publication_receipt(
            session_id, f"{close_kind}:{action_id}"
        )
        if receipt is not None:
            return (
                receipt.kind == close_kind
                and receipt.intent.get("resolution_request_digest") == digest
            )
        # Still carrying on: the claim's intent holds the digest until closure.
        try:
            checkpoint = await session_store.load_checkpoint(session_id)
            if isinstance(request, ToolApprovalRequest):
                denial = stranded_approval_denial(checkpoint, action_id)
                if denial is not None:
                    return denial["resolution_request_digest"] == digest
                intent = approval_resolution_intent_from_checkpoint(checkpoint)
                claimed = None if intent is None else (intent.approval_id, intent)
            else:
                _pause, input_intent = user_input_lifecycle_authority_from_checkpoint(checkpoint)
                claimed = None if input_intent is None else (input_intent.input_id, input_intent)
        except (TypeError, ValueError):
            return False
        return (
            claimed is not None
            and claimed[0] == action_id
            and claimed[1].resolution_request_digest == digest
        )

    async def settled_answer(
        item: _SessionItem, request: ToolApprovalRequest | UserInputResponse
    ) -> InboxSettleResponse:
        """Answer a settle of an item that is no longer pending."""

        if isinstance(request, ToolApprovalRequest):
            denial = stranded_approval_denial(
                await session_store.load_checkpoint(item.session.id), item.reference.action_id
            )
            if denial is not None and denial["resolution_request_digest"] == (
                approval_resolution_request_digest(request)
            ):
                # The session ends before its denial events are written. Replaying
                # the same denial writes whichever are missing before it's reported.
                await _accepted_detached_mutation(
                    cayu_app.resolve_tool_approval(request),
                    cayu_app=cayu_app,
                    session_id=item.session.id,
                    until=lambda event: event.type == EventType.SESSION_FAILED,
                    conflict_error_types=(RuntimeError, ValueError),
                )
        state = await session_item_state(item)
        if (
            state.settlement is not None
            and state.settlement.decision != "expire"
            and await same_request_recorded(item, request)
        ):
            return InboxSettleResponse(replayed=True, item=state)
        raise _state_conflict(state)

    def settlement_request(
        item: _SessionItem,
        body: InboxSettleRequest,
        auth_context: AuthContext | None,
        loop_policies: tuple[LoopPolicy, ...],
    ) -> ToolApprovalRequest | UserInputResponse:
        """The exact Runtime request for a decision, with private identities."""

        reference = item.reference
        actor = _inbox_actor(auth_context)
        if item.kind == "question":
            assert body.answer is not None
            return UserInputResponse(
                review_reference=body.review_reference,
                session_id=item.session.id,
                task_worker_id=body.task_worker_id,
                task_handoff_id=body.task_handoff_id,
                input_id=reference.action_id,
                answer=body.answer,
                metadata={}
                if body.reason is None
                else {USER_INPUT_DECISION_REASON_KEY: body.reason},
                resolved_by=actor,
                loop_policies=loop_policies,
            )
        assert reference.round_id is not None and reference.tool_call_id is not None
        return ToolApprovalRequest(
            review_reference=body.review_reference,
            session_id=item.session.id,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            approval_id=reference.action_id,
            tool_round_id=reference.round_id,
            tool_call_id=reference.tool_call_id,
            decision=ToolApprovalDecision(body.decision),
            arguments=body.arguments,
            reason=body.reason,
            metadata=(
                {}
                if body.approval_revision is None
                else approval_revision_metadata(
                    proposed_digest=body.approval_revision.proposed_digest,
                    approved_digest=body.approval_revision.approved_digest,
                )
            ),
            resolved_by=actor,
            profile_adoption=_inbox_profile_adoption(auth_context, body.profile_adoption),
            loop_policies=loop_policies,
        )

    async def settle_session_item(
        item: _SessionItem,
        body: InboxSettleRequest,
        auth_context: AuthContext | None,
    ) -> InboxSettleResponse:
        if body.decision == "dismiss" and item.kind in _CLOSABLE_KINDS:
            # Not offered among the item's decisions: it ends the session, for an
            # approval or question whose session can't resume.
            return await dismiss_waiting_item(item, body, auth_context)
        if body.decision not in INBOX_DECISIONS[item.kind]:
            raise HTTPException(
                status_code=422,
                detail=f"A {item.kind} accepts {' or '.join(INBOX_DECISIONS[item.kind])}.",
            )
        if item.kind == "recovery":
            if body.decision == "recover":
                return await recover_recovery_item(item, body, auth_context)
            return await dismiss_recovery_item(item, body, auth_context)
        if item.kind == "approval" and (
            item.reference.round_id is None or item.reference.tool_call_id is None
        ):
            raise _conflict(
                "unavailable",
                "This approval has no durable round identity. Open it in the Developer dashboard.",
                await session_item_state(item),
            )
        _require_review_recipient(body, auth_context)
        try:
            await cayu_app.require_human_review_resolution_authority(
                item.session.id, body.review_reference
            )
        except HumanReviewDenied:
            raise HTTPException(
                status_code=403, detail="Human-review decision is not authorized."
            ) from None
        if (
            item.kind == "approval"
            and body.review_reference is None
            and item.pending is not None
            and item.pending.decision is not None
            and body.decision != item.pending.decision.decision.value
        ):
            raise _conflict(
                "conflict",
                f"This approval already has a stored decision ({item.pending.decision.decision.value}). "
                "Finish the stored decision or use close_session to end the session.",
                await session_item_state(item),
            )
        request = settlement_request(
            item, body, auth_context, await continuation_loop_policies(item.session.id)
        )
        if item.pending is None:
            return await settled_answer(item, request)
        if isinstance(request, ToolApprovalRequest):
            request = with_approver_access(
                request,
                app=cayu_app,
                person=auth_context,
                gate=inbox_gate,
                workflow=(
                    None if knowledge_review_workflow is None else knowledge_review_workflow()
                ),
                roles=control_plane_roles,
                seen=body.knowledge_seen,
            )
        stream = (
            controlled_inbox_continuation(cayu_app, request, item.reference)
            if body.task_continuation == "claim"
            else cayu_app.resolve_tool_approval(request)
            if isinstance(request, ToolApprovalRequest)
            else cayu_app.resolve_user_input(request)
        )
        try:
            await _accepted_detached_mutation(
                stream,
                cayu_app=cayu_app,
                session_id=item.session.id,
                # The resumption is the durable claim that names the decision and the person.
                until=lambda event: event.type == EventType.SESSION_RESUMED,
                conflict_error_types=(RuntimeError, TimeoutError, ValueError),
            )
        except HTTPException as exc:
            if exc.status_code != 409:
                raise
            # Another decision won the claim, the pause changed first, or the
            # Runtime refused this decision and the item is still pending.
            current = await resolve_session_item(
                _SessionLocator(
                    item.kind,
                    cayu_app.project_session_id_for_exposure(item.session.id),
                    item.reference.source_sequence,
                    item.reference.attention_id,
                )
            )
            if current is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND) from exc
            if current.pending is not None:
                code, message = _refused_settlement(item.kind, exc, body)
                raise _conflict(code, message, await session_item_state(current)) from exc
            return await settled_answer(current, request)
        settled = await session_item_state(replace(item, pending=None))
        if settled.settlement is None or settled.settlement.decision == "expire":
            # The Runtime stopped before recording the decision, or recorded expiry instead.
            raise _state_conflict(settled)
        return InboxSettleResponse(replayed=False, item=settled)

    async def recover_recovery_item(
        item: _SessionItem, body: InboxSettleRequest, auth_context: AuthContext | None
    ) -> InboxSettleResponse:
        """Recover a recovery item's call with the evidence its ``recovery`` names.

        An external call goes to ``CayuApp.reconcile_tool_effect``: a lookup, or the
        person's ``structured`` pointer as an operator receipt the tool's reconciler
        checks. Its id and time come from the item, the person and the pointer, so a
        retry is the same request. A call with no effect record takes the person's
        outcome through ``CayuApp.recover_tool_round``. Either way the person and
        reason are recorded on the call's terminal event and the session continues.
        """

        assert body.reason is not None
        actor = _inbox_actor(auth_context)
        _require_review_recipient(body, auth_context)
        if item.pending is None:
            return await settled_recovery(item, actor, body.reason)
        reference = item.reference
        route = (
            None
            if reference.round_id is None or reference.tool_call_id is None
            else await recovery_route(
                item.session,
                reference.round_id,
                reference.tool_call_id,
                input_id=item.pending.input_id,
            )
        )
        if route is None:
            raise _conflict(
                "not_settleable",
                "This call can't be recovered here: it is an external call whose tool has no "
                "reconciler registered for it, or its session kept no paused round to "
                "continue. Dismiss it, or register a reconciler for later calls.",
                await session_item_state(item),
            )
        if route.offer.answer_required and body.answer is None:
            raise _conflict(
                "not_settleable",
                "This call was in a question's round: send the question's answer with it.",
                await session_item_state(item),
            )
        loop_policies = await continuation_loop_policies(item.session.id)
        stream = (
            manual_recovery(item, route, body, actor, loop_policies)
            if route.record is None
            else cayu_app.reconcile_tool_effect(
                reconciliation_request(item, route, body, actor, loop_policies)
            )
        )
        ended: list[Event] = []
        started = False
        # A check that couldn't finish in a paused round interrupts the session
        # instead of raising: the interruption after the check started is its outcome.
        interrupted: list[Event] = []

        def until(event: Event) -> bool:
            nonlocal started
            if event.type in (
                EventType.TOOL_EFFECT_RECONCILIATION_OBSERVED,
                EventType.TOOL_EFFECT_RECONCILIATION_CONFLICT,
            ):
                ended.append(event)
            elif event.type is EventType.TOOL_EFFECT_RECONCILIATION_STARTED:
                started = True
            elif event.type is EventType.SESSION_INTERRUPTED and started:
                interrupted.append(event)
            # The call's terminal event is the durable claim naming the person.
            return event.type in (
                EventType.TOOL_CALL_COMPLETED,
                EventType.TOOL_CALL_FAILED,
            ) and (
                event.payload.get("effect_reconciled") is True
                or event.payload.get("manual_recovery") is True
            )

        failure: list[Exception] = []

        async def watched() -> AsyncIterator[Event]:
            try:
                async for event in stream:
                    yield event
            except Exception as exc:
                failure.append(exc)
                raise

        try:
            await _accepted_detached_mutation(
                watched(),
                cayu_app=cayu_app,
                session_id=item.session.id,
                until=until,
                conflict_error_types=(RuntimeError, TimeoutError, ValueError, HumanReviewDenied),
            )
        except HTTPException as exc:
            if exc.status_code != 409:
                raise
            failure.append(exc)
        state = await session_item_state(replace(item, pending=None))
        if state.settlement is not None:
            return await settled_recovery(item, actor, body.reason, state, replayed=False)
        # A check that leaves the call unknown interrupts the session again, which
        # raises the same attention under a new item id; the refusal names that item.
        current = await pending_attention(item)
        if current is None:
            if failure:
                # Another recovery of this call holds the session; its outcome is the item's.
                raise _conflict(
                    "conflict",
                    "Another recovery of this call is running. Read the item again for its "
                    "outcome.",
                    state,
                )
            raise _state_conflict(state)
        code, message = recovery_refusal(ended, interrupted, failure, body)
        raise _conflict(code, message, current)

    async def pending_attention(item: _SessionItem) -> InboxItemState | None:
        """The item now pending for the same attention, whichever pause raised it."""

        try:
            page = await session_store.query_pending_actions(
                PendingActionQuery(session_id=item.session.id, limit=_PENDING_SCAN_LIMIT)
            )
        except (CheckpointCompatibilityError, PendingActionResultTooLarge):
            return None
        for action in page.actions:
            if (
                action.attention_id == item.reference.attention_id
                and PENDING_KINDS.get(action.kind) == item.kind
            ):
                titles = await session_titles([action])
                return _pending_state(await listed_item(item.kind, action, titles))
        return None

    def manual_recovery(
        item: _SessionItem,
        route: _RecoveryRoute,
        body: InboxSettleRequest,
        actor: ResolutionActor | None,
        loop_policies: tuple[LoopPolicy, ...],
    ) -> AsyncIterator[Event]:
        """The person's outcome for a call with no effect record, through the entrance
        its pause names: the question's, the approval's or the tool round's."""

        if body.outcome is None or body.message is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "This call has no effect record: say what happened with outcome and "
                    "message (and optionally structured)."
                ),
            )
        if body.answer is not None and not route.offer.answer_required:
            raise HTTPException(
                status_code=422,
                detail="answer applies only to an item whose recovery.answer_required is true.",
            )
        action = item.pending
        assert action is not None
        assert action.round_id is not None and action.tool_call_id is not None
        fields: dict[str, Any] = {
            "session_id": cayu_app.project_session_id_for_exposure(action.session.id),
            "task_worker_id": body.task_worker_id,
            "task_handoff_id": body.task_handoff_id,
            "tool_call_id": action.tool_call_id,
            "outcome": ToolApprovalRecoveryOutcome(body.outcome),
            "message": body.message,
            "structured": body.structured,
            "reason": body.reason,
            "resolved_by": actor,
            "loop_policies": loop_policies,
        }
        if action.input_id is not None:
            # The answer the round resumed with keeps its own identity; the person and
            # reason recovering the call are this request's.
            answered = None if route.question is None else route.question.answer
            accepted = (
                None
                if answered is None
                else UserInputResponse.model_validate({**answered, "loop_policies": loop_policies})
            )
            answer = body.answer if accepted is None else accepted.answer
            assert answer is not None
            return cayu_app.recover_user_input(
                UserInputRecoveryRequest(
                    review_reference=body.review_reference,
                    accepted_answer=accepted,
                    input_id=action.input_id,
                    answer=answer,
                    **fields,
                )
            )
        if action.approval_id is not None:
            return cayu_app.recover_tool_approval(
                ToolApprovalRecoveryRequest(
                    review_reference=body.review_reference,
                    approval_id=action.approval_id,
                    tool_round_id=action.round_id,
                    **fields,
                )
            )
        if body.review_reference is not None:
            raise HTTPException(
                status_code=422,
                detail="review_reference applies to a call in an approval's or question's round.",
            )
        return cayu_app.recover_tool_round(
            ToolRoundRecoveryRequest(round_id=action.round_id, **fields)
        )

    def recovery_answer(
        item: _SessionItem,
        route: _RecoveryRoute,
        body: InboxSettleRequest,
        actor: ResolutionActor | None,
    ) -> dict[str, Any] | None:
        """The answer an external call in a question's round resumes the round with.

        One the round reads back is taken as it is. One it can't is the person's
        restatement under its original answerer's identity and reason, which the
        claim binds; the recoverer's own are the reconciliation's. An unanswered
        question takes the person's answer as theirs.
        """

        assert route.record is not None
        pause_id = route.record.intent.pause_id
        question = route.question
        if pause_id is None or body.answer is None:
            return None if question is None else question.answer
        if question is None:
            return {
                "review_reference": body.review_reference,
                "session_id": cayu_app.project_session_id_for_exposure(item.session.id),
                "input_id": pause_id,
                "answer": body.answer,
                "metadata": {USER_INPUT_DECISION_REASON_KEY: body.reason},
                "resolved_by": actor,
            }
        answer = claimed_answer(item.session, question, pause_id, answer=body.answer)
        if answer is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "answer isn't the answer this question already received: send exactly "
                    "that answer. One given with a review, structured data, artifacts or other "
                    "metadata, or whose recorded reason was redacted or withheld, can't be "
                    "restated, so its call can only be dismissed."
                ),
            )
        return answer

    def reconciliation_request(
        item: _SessionItem,
        route: _RecoveryRoute,
        body: InboxSettleRequest,
        actor: ResolutionActor | None,
        loop_policies: tuple[LoopPolicy, ...],
    ) -> ToolEffectReconciliationRequest:
        """The reconciliation for an external call, from private authority.

        The person's evidence is a pointer: the server fills the receipt's identity,
        schema and outcome, and the reconciler's own answer is the call's result.
        """

        assert route.record is not None and route.spec is not None
        assert item.pending is not None and body.reason is not None
        intent = route.record.intent
        spec = route.spec
        if body.outcome is not None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "This call is checked by its tool's reconciler: send structured naming "
                    "the effect, not outcome and message. The call's result is the "
                    "reconciler's answer."
                ),
            )
        if body.structured is None and not spec["supports_lookup"]:
            raise HTTPException(
                status_code=422,
                detail="This call's reconciler can't look it up: send structured naming the effect.",
            )
        if body.structured is not None:
            from jsonschema import Draft202012Validator

            error = next(
                iter(Draft202012Validator(spec["result_schema"]).iter_errors(body.structured)),
                None,
            )
            if error is not None:
                # Name where it failed and what the schema wanted, never the value.
                where = "/".join(str(part) for part in error.absolute_path) or "the object"
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"structured doesn't match this call's evidence schema at {where} "
                        f"({error.validator}); see the item's recovery.evidence_schema."
                    ),
                )
        if body.answer is not None and not route.offer.answer_required:
            raise HTTPException(
                status_code=422,
                detail=(
                    "answer applies only to an item whose recovery.answer_required is true: "
                    "a call in a question's round whose answer isn't on record."
                ),
            )
        public_session_id = cayu_app.project_session_id_for_exposure(item.session.id)
        answer = recovery_answer(item, route, body, actor)
        receipt = None
        if body.structured is not None:
            decider = resolution_actor_payload(actor)
            receipt = ToolEffectReceipt(
                receipt_id="inbox-"
                + hashlib.sha256(
                    json.dumps(
                        [item.reference.attention_id, decider, body.structured],
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()[:48],
                receipt_schema=spec["receipt_schema"],
                receipt_schema_version=spec["receipt_schema_version"],
                tool_call_id=intent.tool_call_id,
                idempotency_key=intent.idempotency_key,
                tool_name=intent.tool_name,
                outcome="completed",
                message=json.dumps(body.structured, sort_keys=True, separators=(",", ":")),
                structured=body.structured,
                # The recovery item's own time, so a retried submission is the same receipt.
                observed_at=item.pending.event.event.timestamp,
                source="operator",
            )
        return ToolEffectReconciliationRequest(
            review_reference=body.review_reference,
            session_id=public_session_id,
            session_instance_id=intent.session_instance_id,
            tool_round_id=intent.tool_round_id,
            tool_call_id=intent.tool_call_id,
            tool_name=intent.tool_name,
            idempotency_key=intent.idempotency_key,
            expected_run_epoch=item.session.run_epoch,
            expected_revision=route.record.revision,
            receipt=receipt,
            lookup=receipt is None,
            task_worker_id=body.task_worker_id,
            task_handoff_id=body.task_handoff_id,
            resolved_by=actor,
            reason=body.reason,
            loop_policies=loop_policies,
            user_input_response=None
            if answer is None
            else UserInputResponse.model_validate(
                {
                    **answer,
                    "task_worker_id": body.task_worker_id,
                    "task_handoff_id": body.task_handoff_id,
                    "loop_policies": loop_policies,
                }
            ),
        )

    def recovery_refusal(
        ended: list[Event],
        interrupted: list[Event],
        failure: list[Exception],
        body: InboxSettleRequest,
    ) -> tuple[InboxConflictCode, str]:
        """Why a recovery left the item pending, without echoing the person's evidence."""

        if ended:
            result = ended[-1].payload.get("result")
            outcome = result.get("outcome") if isinstance(result, dict) else None
            if ended[-1].type is EventType.TOOL_EFFECT_RECONCILIATION_CONFLICT:
                return (
                    "evidence_rejected",
                    (
                        "The tool's reconciler found what the external system holds "
                        "conflicts with this call."
                        if body.structured is None
                        else "The tool's reconciler found the evidence doesn't match this call."
                    )
                    + " The call's outcome is still unknown and the item waits again.",
                )
            return (
                "outcome_still_unknown",
                f"The tool's reconciler couldn't tell what the call did ({outcome}). The "
                "item waits again: check again later, or send structured naming the effect.",
            )
        if interrupted:
            error = interrupted[-1].payload.get("error")
            # As below: a lookup names what it couldn't read, a pointer check its kind.
            what = (
                cayu_app.redact_json(error)
                if body.structured is None and isinstance(error, str)
                else interrupted[-1].payload.get("error_type", "an interruption")
            )
            return (
                "outcome_still_unknown",
                f"The tool's reconciler couldn't finish: {what.rstrip('.')}. The item waits again.",
            )
        if failure:
            exc = failure[-1]
            if any(isinstance(error, HumanReviewDenied) for error in failure):
                return (
                    "not_settleable",
                    "The application's human-review policy must authorize recovering this "
                    "call: send the review_reference of a review issued to you.",
                )
            if isinstance(exc, HTTPException):
                return _refused_settlement("recovery", exc, body)
            # A lookup's own failure names what it couldn't read; a check of the person's
            # pointer is named only by its kind, so the pointer is never echoed.
            what = cayu_app.redact_json(str(exc)) if body.structured is None else type(exc).__name__
            return (
                "outcome_still_unknown",
                f"The tool's reconciler couldn't finish: {what} The item waits again.",
            )
        return "conflict", "The recovery wasn't recorded. The item stays pending."

    async def settled_recovery(
        item: _SessionItem,
        actor: ResolutionActor | None,
        reason: str,
        state: InboxItemState | None = None,
        *,
        replayed: bool = True,
    ) -> InboxSettleResponse:
        """Answer a recover once the item is settled: this person's recovery with this
        reason replays, and anything else is refused with who settled it.

        The call's terminal event records the decision as a private digest, since the
        reason in the public settlement is redacted.
        """

        if state is None:
            state = await session_item_state(item)
        settled = state.settlement
        if settled is not None and settled.decision == "recover":
            claimed = await claimed_record(item)
            if claimed is not None and claimed[0].event.payload.get(
                RESOLUTION_DECISION_DIGEST_FIELD
            ) == resolution_decision_digest(actor, reason):
                return InboxSettleResponse(replayed=replayed, item=state)
        raise _state_conflict(state)

    async def dismiss_recovery_item(
        item: _SessionItem, body: InboxSettleRequest, auth_context: AuthContext | None
    ) -> InboxSettleResponse:
        """Dismiss a recovery item by abandoning its session.

        The call's unknown outcome stays recorded as unknown and is never run again;
        the session fails as abandoned, with the person and reason as the
        abandonment's metadata. A session abandonment doesn't end (a live owner, a
        task still running, a pause that isn't an unknown tool outcome) is refused,
        and the item stays pending for the Developer dashboard.
        """

        assert body.reason is not None
        resolved_by = resolution_actor_payload(_inbox_actor(auth_context))
        refusal: str | None = None
        accepted = abandoned_session_from_checkpoint(
            await cayu_app.session_store.load_checkpoint(item.session.id)
        )
        retry = (
            accepted is not None
            and accepted["reason"] == _DISMISSAL_REASON
            and accepted["metadata"]
            == cayu_app.redact_json({"reason": body.reason, "resolved_by": resolved_by})
            and abandonment_settles(abandoned_session_failure_payload(accepted), item.reference)
        )
        if item.pending is not None or retry:
            try:
                result = await cayu_app.abandon_session(
                    cayu_app.project_session_id_for_exposure(item.session.id),
                    reason=_DISMISSAL_REASON,
                    metadata={"reason": body.reason, "resolved_by": resolved_by},
                )
            except KeyError as exc:
                if await session_store.load(item.session.id) is None:
                    raise HTTPException(status_code=404, detail=_NOT_FOUND) from None
                # Something the session needs is missing here, not the item itself.
                missing = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
                raise _conflict(
                    "not_settleable",
                    "This recovery item's session can't be abandoned here"
                    + (f": {cayu_app.redact_json(missing)}" if missing else "."),
                    await session_item_state(item),
                ) from exc
            except (RuntimeError, SessionStatusConflict) as exc:
                raise _conflict("not_settleable", str(exc), await session_item_state(item)) from exc
            refusal = None if result.message is None else cayu_app.redact_json(result.message)
        state = await session_item_state(replace(item, pending=None))
        settled = state.settlement
        if settled is None or settled.decision != "dismiss":
            if item.pending is None:
                raise _state_conflict(state)
            current = await resolve_session_item(
                _SessionLocator(
                    item.kind,
                    cayu_app.project_session_id_for_exposure(item.session.id),
                    item.reference.source_sequence,
                    item.reference.attention_id,
                )
            )
            raise _conflict(
                "not_settleable",
                "This recovery item's session can't be abandoned now"
                + (f": {refusal}" if refusal else ".")
                + " Recover it with the evidence of what happened.",
                state if current is None else await session_item_state(current),
            )
        # Repeating the same person's dismissal with the same reason replays it.
        decider = _decider(resolved_by)
        if settled.decided_by == decider and settled.reason == cayu_app.redact_json(body.reason):
            return InboxSettleResponse(replayed=item.pending is None, item=state)
        raise _state_conflict(state)

    async def dismiss_waiting_item(
        item: _SessionItem, body: InboxSettleRequest, auth_context: AuthContext | None
    ) -> InboxSettleResponse:
        """Dismiss an approval or question by closing its session.

        For an item whose session will never continue, such as one stranded by a
        changed execution profile. The session fails as closed with the person and
        reason recorded (``CayuApp.close_session``), and the item settles as
        ``dismiss``. A session that is running, has unfinished tasks or child
        sessions, or was answered first is refused and the item stays as it is.
        """

        assert body.reason is not None
        actor = _inbox_actor(auth_context)
        resolved_by = resolution_actor_payload(actor)
        refusal: str | None = None
        accepted = abandoned_session_from_checkpoint(
            await cayu_app.session_store.load_checkpoint(item.session.id)
        )
        retry = (
            accepted is not None
            and accepted["reason"] == SESSION_CLOSED_REASON
            and accepted["metadata"]
            == cayu_app.redact_json({"reason": body.reason, "resolved_by": resolved_by})
            and abandonment_settles(abandoned_session_failure_payload(accepted), item.reference)
        )
        if item.pending is not None or retry:
            try:
                await cayu_app.close_session(
                    cayu_app.project_session_id_for_exposure(item.session.id),
                    reason=body.reason,
                    closed_by=actor,
                    # A pause that replaced this item's is not closed in its place.
                    waiting_on=item.reference.action_id,
                )
            except KeyError:
                raise HTTPException(status_code=404, detail=_NOT_FOUND) from None
            except (RuntimeError, ValueError) as exc:
                refusal = cayu_app.redact_json(str(exc))
        state = await session_item_state(replace(item, pending=None))
        settled = state.settlement
        if settled is None or settled.decision != "dismiss":
            if item.pending is None or settled is not None:
                raise _state_conflict(state)
            current = await resolve_session_item(
                _SessionLocator(
                    item.kind,
                    cayu_app.project_session_id_for_exposure(item.session.id),
                    item.reference.source_sequence,
                    item.reference.attention_id,
                )
            )
            raise _conflict(
                "not_settleable",
                f"This {item.kind}'s session can't be closed now"
                + (f": {refusal}" if refusal else "."),
                state if current is None else await session_item_state(current),
            )
        decider = _decider(resolved_by)
        if settled.decided_by == decider and settled.reason == cayu_app.redact_json(body.reason):
            return InboxSettleResponse(replayed=item.pending is None, item=state)
        raise _state_conflict(state)

    # ── Knowledge proposals ──────────────────────────────────────────────────

    def drop_settlement(reviewed: KnowledgeReviewRejection) -> InboxSettlement:
        """The settlement of a reviewed drop, from its receipt and recorded decision."""

        return InboxSettlement(
            decision="drop",
            decided_at=reviewed.receipt.committed_at,
            decided_by=knowledge_decider(
                reviewed.decision.annotations, reviewed.decision.reviewer_identity
            ),
            reason=cayu_app.redact_json(reviewed.decision.reason),
        )

    async def knowledge_item_state(
        workflow: KnowledgeReviewWorkflow,
        locator: _KnowledgeLocator,
        auth_context: AuthContext | None,
        *,
        review: bool = False,
    ) -> tuple[InboxItemState, KnowledgeEntry] | None:
        """What happened to one exact proposal revision, from the revision after it.

        Returns the state with the proposal revision itself, which describes the
        item to the inbox access rule. With ``review`` the revisions are read as a
        reviewer reads them (``get_review_entry``), so a proposal the access scope can no
        longer read once dropped (an agent's recall scope) is found.

        The state of a pending proposal carries the item, so it is ``None`` for a caller the
        rule keeps from it or from a note it merges. The rule isn't asked about the others.
        """

        read = workflow.get_review_entry if review else workflow.get_entry
        try:
            proposal = await read(locator.entry_id, revision=locator.revision)
            successor = (
                None
                if proposal is None
                else await read(locator.entry_id, revision=locator.revision + 1)
            )
        except (PermissionError, ValueError):
            return None
        if proposal is None or proposal.status is not KnowledgeStatus.PENDING:
            return None
        # Whatever became of a merge, it is no item for whoever may not read all its notes.
        merges = await workflow.review_merges([proposal])
        merge = merges.get(proposal.id)
        if merge is None and proposal.id in merges:
            return None
        item_id = _knowledge_item_id(locator)
        if successor is None:
            try:
                current = await read(locator.entry_id)
            except (PermissionError, ValueError):
                return None
            if current is not None and current.revision == locator.revision:
                merged = None if merge is None else merge.notes
                if not await inbox_gate.permits_merge_of(auth_context, proposal, merged):
                    return None
                if merged is not None:
                    merged = await inbox_gate.shown_notes(
                        auth_context, workflow, merged, control_plane_roles
                    )
                dropped = await earlier_drop(
                    workflow, proposal, inbox_gate, auth_context, control_plane_roles
                )
                item = _knowledge_item(proposal, cayu_app, dropped, merged)
                return _pending_state(item), proposal
            return InboxItemState(id=item_id, kind="knowledge", status="unavailable"), proposal
        # Ordinary decisions preserve proposal content. Reviewed drops additionally
        # carry annotations authenticated by the exact atomic publication receipt.
        lifecycle_only = _proposal_content(successor) == _proposal_content(proposal)
        # A kept retirement goes from pending to archived, with who kept it on the way.
        applied = lifecycle_only or (
            successor.status is KnowledgeStatus.ARCHIVED and proposes_retirement(proposal)
        )
        kept = (
            await workflow.kept_correction(locator.entry_id)
            if applied and knowledge_correction_target(proposal) is not None
            else None
        )
        kept_merge = (
            await workflow.kept_merge(proposal)
            if merge is not None and successor.status is KnowledgeStatus.ACTIVE
            else None
        )
        if kept_merge is not None:
            settlement = InboxSettlement(
                decision="keep",
                decided_by=knowledge_decider(kept_merge.annotations, kept_merge.reviewer_identity),
                decided_at=kept_merge.kept_at,
                reason=cayu_app.redact_json(kept_merge.reason),
            )
        elif kept is not None:
            # A kept correction is read back from the revision it became, which records the
            # keep: the proposal, archived once applied, may be out of the access scope.
            reason = kept.annotations.get("reason")
            settlement = InboxSettlement(
                decision="keep",
                decided_by=knowledge_decider(kept.annotations, kept.reviewer_identity),
                decided_at=kept.kept_at,
                reason=cayu_app.redact_json(reason) if type(reason) is str else None,
            )
        elif (
            applied
            and proposes_retirement(proposal)
            and (ended := await workflow.archived_decision(successor))["decision"] == "archive"
        ):
            # Kept, and the note that records the keep left this reviewer's sight since.
            settlement = InboxSettlement(
                decision="keep",
                decided_by=knowledge_decider({}, ended["decided_by"]),
                decided_at=successor.updated_at,
                reason=cayu_app.redact_json(ended["reason"]),
            )
        elif lifecycle_only and successor.status is KnowledgeStatus.ACTIVE:
            receipt = await workflow.load_review_approval(_knowledge_operation_id(locator))
            decision = (
                None
                if receipt is None
                or receipt.authority.request.candidate_entry.revision != locator.revision
                else receipt.authority.decision
            )
            settlement = InboxSettlement(
                decision="keep",
                decided_by=(
                    None
                    if decision is None
                    else knowledge_decider(decision.annotations, decision.policy_identity)
                ),
                decided_at=successor.updated_at,
                reason=None
                if decision is None or type(decision.annotations.get("reason")) is not str
                else cayu_app.redact_json(decision.annotations["reason"]),
            )
        elif successor.status is KnowledgeStatus.ARCHIVED:
            try:
                reviewed = await workflow.load_review_rejection(
                    locator.entry_id,
                    expected_revision=locator.revision,
                    operation_id=_knowledge_operation_id(locator, "drop"),
                )
            except PermissionError:
                return None
            except (KnowledgePublicationConflict, TypeError, ValueError):
                return InboxItemState(id=item_id, kind="knowledge", status="unavailable"), proposal
            if reviewed is None:
                # A drop through a knowledge route or the workflow names its own operation.
                reviewed = await verified_rejection(workflow, successor)
            if reviewed is not None and closed_out_of_date(reviewed):
                return InboxItemState(id=item_id, kind="knowledge", status="superseded"), proposal
            if reviewed is not None:
                settlement = drop_settlement(reviewed)
            elif lifecycle_only:
                settlement = InboxSettlement(decision="drop", decided_at=successor.updated_at)
            else:
                return InboxItemState(id=item_id, kind="knowledge", status="superseded"), proposal
        elif successor.status is KnowledgeStatus.DELETED:
            return InboxItemState(id=item_id, kind="knowledge", status="unavailable"), proposal
        else:
            return InboxItemState(id=item_id, kind="knowledge", status="superseded"), proposal
        settled = InboxItemState(
            id=item_id, kind="knowledge", status="settled", settlement=settlement
        )
        return settled, proposal

    def redact_hidden_settlement(
        state: InboxItemState, auth_context: AuthContext | None
    ) -> InboxItemState:
        """Keep who decided a hidden archived revision and why only for that reviewer or
        a full-access caller."""

        settled = state.settlement
        if settled is None:
            return state
        identity, annotations = _knowledge_reviewer_attribution(auth_context)
        mine = settled.decided_by == knowledge_decider(annotations, identity)
        if mine or has_full_access(auth_context, control_plane_roles):
            return state
        return state.model_copy(
            update={"settlement": settled.model_copy(update={"decided_by": None, "reason": None})}
        )

    async def readback(
        workflow: KnowledgeReviewWorkflow,
        locator: _KnowledgeLocator,
        auth_context: AuthContext | None,
    ) -> tuple[InboxItemState, KnowledgeEntry] | None:
        """The proposal's state after a decision. Read in the access scope first, then as a
        reviewer: a kept correction is archived as applied, and a dropped revision whose
        entry later gained a new pending revision has an archived successor, both of which a
        scope without archived entries (an agent's recall scope) can't read back."""

        current = await knowledge_item_state(workflow, locator, auth_context)
        if (
            current is None or current[0].status == "unavailable"
        ) and workflow.review_access_scope != workflow.access_scope:
            reviewed = await knowledge_item_state(workflow, locator, auth_context, review=True)
            if reviewed is not None:
                return redact_hidden_settlement(reviewed[0], auth_context), reviewed[1]
        return current

    async def settle_knowledge_item(
        workflow: KnowledgeReviewWorkflow,
        locator: _KnowledgeLocator,
        state: InboxItemState,
        body: InboxSettleRequest,
        auth_context: AuthContext | None,
    ) -> InboxSettleResponse:
        if body.decision not in INBOX_DECISIONS["knowledge"]:
            raise HTTPException(
                status_code=422, detail="A knowledge proposal accepts keep or drop."
            )
        settled = state.settlement
        if state.status in {"superseded", "unavailable"} or (
            settled is not None and settled.decision != body.decision
        ):
            raise _state_conflict(state)
        dropped = None
        try:
            identity, annotations = _knowledge_reviewer_attribution(auth_context)
            if body.decision == "keep":
                if body.reason is not None:
                    annotations["reason"] = cayu_app.redact_json(body.reason)
                # Keeping a proposed correction edits the entry it corrects.
                await inbox_gate.require_corrected(auth_context, workflow, locator.entry_id)
                # A repeated keep by the same reviewer replays the recorded approval.
                kept = await workflow.keep(
                    locator.entry_id,
                    operation_id=_knowledge_operation_id(locator),
                    reviewer_identity=identity,
                    reviewer_version=KNOWLEDGE_REVIEWER_VERSION,
                    annotations=annotations,
                    expected_revision=locator.revision,
                )
                await settle_kept_correction(cayu_app, kept)
            else:
                dropped = await workflow.reject(
                    locator.entry_id,
                    expected_revision=locator.revision,
                    operation_id=_knowledge_operation_id(locator, "drop"),
                    reviewer_identity=identity,
                    reviewer_version=KNOWLEDGE_REVIEWER_VERSION,
                    reason=cayu_app.redact_json(body.reason),
                    annotations=annotations,
                )
        except (KeyError, PermissionError):
            raise HTTPException(status_code=404, detail=_NOT_FOUND) from None
        except NotImplementedError:
            raise HTTPException(
                status_code=501, detail="Audited knowledge decisions are unsupported by this store."
            ) from None
        except (
            KnowledgeActivationConflict,
            KnowledgeMaintenanceConflict,
            KnowledgePublicationConflict,
            KnowledgeRevisionConflict,
            ValueError,
        ) as exc:
            current = await readback(workflow, locator, auth_context)
            if current is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND) from exc
            if isinstance(exc, KnowledgeMergeOutOfDate):
                raise _conflict("superseded", str(exc), current[0]) from exc
            if current[0].status == "pending":
                raise _conflict("conflict", str(exc), current[0]) from exc
            raise _state_conflict(current[0]) from exc
        current = await readback(workflow, locator, auth_context)
        if current is None and dropped is not None:
            # A scope without the archived status (an agent's recall scope) can't read the
            # proposal back once it is dropped, so answer from the drop just recorded.
            return InboxSettleResponse(
                replayed=dropped.receipt.replayed,
                item=InboxItemState(
                    id=state.id,
                    kind="knowledge",
                    status="settled",
                    settlement=drop_settlement(dropped),
                ),
            )
        if current is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return InboxSettleResponse(replayed=settled is not None, item=current[0])

    # ── Listing ──────────────────────────────────────────────────────────────

    def principal(auth_context: AuthContext | None) -> dict[str, str | None]:
        return {
            "subject": None if auth_context is None else auth_context.subject,
            "tenant": None if auth_context is None else auth_context.tenant,
        }

    async def session_items(
        auth_context: AuthContext | None,
        after: str | None,
        sealed: bool,
        limit: int,
        query: PendingActionQuery,
        filters: list[str | None],
        q: str | None,
        reviewer: HumanReviewContext | None = None,
    ) -> tuple[list[InboxItem], list[InboxIssue], str | None]:
        """One page of session items: items, issues, and the cursor that continues
        them, ``None`` once the page ended the session items.

        A caller the inbox access rule limits gets only items it may see, paged
        from its own items, and none of the store's issues, which name sessions it
        can't see. When its scan ends among other people's items, the cursor seals
        that position, so it can keep paging without learning where they are.
        """

        if sealed:
            assert after is not None
            after = inbox_cursor.open(
                "actions", after, {**principal(auth_context), "filters": filters}
            )

        async def matching(actions: Iterable[PendingActionRecord]) -> list[InboxItem]:
            """The items ``q`` keeps; a review is read, and audited, only for those."""

            actions = list(actions)
            titles = await session_titles(actions)
            items = []
            for action in actions:
                if (kind := _listed_kind(action)) is None:
                    continue
                item = await listed_item(kind, action, titles)
                if _inbox_item_matches_query(item, q):
                    items.append(await with_review(cayu_app, item, action, reviewer))
            return items

        try:
            if inbox_gate.applies(auth_context):
                permitted = await inbox_gate.scan_pending(
                    auth_context, query.model_copy(update={"cursor": after, "limit": limit})
                )
                items = await matching(permitted.actions)
                if permitted.next_cursor is not None:
                    next_cursor = _encode_cursor(
                        "actions", _serialize_session_cursor(cayu_app, permitted.next_cursor)
                    )
                elif permitted.hidden_after is not None:
                    next_cursor = _encode_cursor(
                        "actions",
                        inbox_cursor.seal(
                            "actions",
                            permitted.hidden_after,
                            {**principal(auth_context), "filters": filters},
                        ),
                        sealed=True,
                    )
                else:
                    next_cursor = None
                return items, [], next_cursor
            page = await session_store.query_pending_actions(
                query.model_copy(update={"cursor": after, "limit": limit})
            )
        except CheckpointCompatibilityError as exc:
            raise HTTPException(status_code=409, detail=exc.safe_evidence()) from exc
        except PendingActionResultTooLarge as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        items = await matching(page.actions)
        issues = [
            InboxIssue(
                code=issue.code.value,
                detail=cayu_app.redact_json(issue.detail),
                session_id=cayu_app.project_session_id_for_exposure(issue.session_id),
                agent_name=cayu_app.redact_json(issue.agent_name),
            )
            for issue in page.issues
        ]
        if page.has_more and page.next_cursor is None:
            # Do not turn an unfinished source scan into a complete public page.
            # Custom/wrapped stores may lack continuation evidence; count readers
            # must see incompleteness rather than publish the visible subtotal.
            issues.append(
                InboxIssue(
                    code="inbox_truncated",
                    detail="The pending-action source could not provide a continuation.",
                )
            )
        next_cursor = (
            _encode_cursor("actions", _serialize_session_cursor(cayu_app, page.next_cursor))
            if page.has_more and page.next_cursor is not None
            else None
        )
        return items, issues, next_cursor

    async def knowledge_items(
        auth_context: AuthContext | None,
        limit: int,
        after: str | None = None,
        sealed: bool = False,
        filters: list[str | None] | None = None,
        q: str | None = None,
    ) -> tuple[list[InboxItem], str | None]:
        """Scan bounded store pages, continuing after hidden positions too.

        A caller no access rule limits may see every proposal, so its cursor is a
        plain position. A limited caller's cursor is sealed: it can name a hidden
        proposal.
        """

        assert knowledge_review_workflow is not None
        workflow = knowledge_review_workflow()
        limited = inbox_gate.applies(auth_context)
        binding = {
            **principal(auth_context),
            "filters": filters or [None, None, None, None],
            "query": {
                "status": "pending",
                "namespace": workflow.namespace,
                "labels": workflow.labels,
                "scope": workflow.access_scope.model_dump(mode="json"),
            },
        }
        position = after
        if sealed:
            assert after is not None
            position = inbox_cursor.open("knowledge", after, binding)

        def continuation(position: str) -> str:
            if not limited:
                return _encode_cursor("knowledge", position)
            return _encode_cursor(
                "knowledge", inbox_cursor.seal("knowledge", position, binding), sealed=True
            )

        items: list[InboxItem] = []
        for _page in range(_KNOWLEDGE_SCAN_PAGES):
            listed = await workflow.list_pending(
                cursor=position,
                # Read only what the page still needs; hidden or unmatched
                # proposals are made up from the next store page.
                limit=min(_PENDING_SCAN_LIMIT, limit - len(items)),
                max_bytes=_KNOWLEDGE_PAGE_MAX_BYTES,
                count_total=False,
            )
            more = listed.truncated and (
                listed.total_entries_known is None
                or listed.total_entries_known > len(listed.entries)
            )
            shown = await inbox_gate.reviewable(
                auth_context, workflow, [listed_entry.entry for listed_entry in listed.entries]
            )
            for index, listed_entry in enumerate(listed.entries):
                entry = listed_entry.entry
                position = encode_knowledge_list_cursor(entry)
                if entry.id in shown:
                    dropped = await earlier_drop(
                        workflow, entry, inbox_gate, auth_context, control_plane_roles
                    )
                    item = _knowledge_item(entry, cayu_app, dropped, shown[entry.id], listed=True)
                    if _inbox_item_matches_query(item, q):
                        items.append(item)
                if len(items) == limit:
                    more = more or index + 1 < len(listed.entries)
                    return items, continuation(position) if more else None
            if not more:
                return items, None
            if not listed.entries:
                # A custom store that cannot return even one bounded entry must
                # not return a cursor that repeats forever.
                raise HTTPException(
                    status_code=409,
                    detail="Knowledge inbox scan could not advance.",
                    headers=_NO_STORE,
                )
        assert position is not None
        return items, continuation(position)

    async def notice_items(
        auth_context: AuthContext | None,
        limit: int,
        after: str | None = None,
        sealed: bool = False,
        filters: list[str | None] | None = None,
        q: str | None = None,
        role: str | None = None,
    ) -> tuple[list[InboxItem], str | None]:
        """Open notices by key, scanning bounded store pages as ``knowledge_items`` does.

        A limited caller's page of one role's notices reads on to the next one it may see,
        or to the end, so an empty page with a cursor never tells it that the role has
        notices it may not see.
        """

        assert notice_store is not None
        limited = inbox_gate.applies(auth_context)
        binding = {**principal(auth_context), "filters": filters or [None, None, None, None]}
        position = after
        if sealed:
            assert after is not None
            position = inbox_cursor.open("notices", after, binding)

        def continuation(position: str) -> str:
            if not limited:
                return _encode_cursor("notices", position)
            return _encode_cursor(
                "notices", inbox_cursor.seal("notices", position, binding), sealed=True
            )

        items: list[InboxItem] = []
        whole = limited and role is not None
        for _page in count() if whole else range(_KNOWLEDGE_SCAN_PAGES):
            wanted = _PENDING_SCAN_LIMIT if whole else min(_PENDING_SCAN_LIMIT, limit - len(items))
            listed = await notice_store.list_notices(after=position, limit=wanted, role=role)
            for notice in listed:
                position = notice.key
                if not notice.waits_on_person:
                    # Nobody can answer it any more, and the counts leave it out too.
                    continue
                if await inbox_gate.permits(auth_context, inbox_gate.notice_scope(notice)):
                    item = _notice_item(notice, cayu_app)
                    if _inbox_item_matches_query(item, q):
                        items.append(item)
                if len(items) == limit:
                    # A full page may end the notices; the next page then reads none.
                    return items, continuation(position)
            if len(listed) < wanted:
                return items, None
        assert position is not None
        return items, continuation(position)

    async def stored_notice(locator: _NoticeLocator) -> Notice | None:
        """The occurrence itself when it is kept, or else the one that is there now."""

        assert notice_store is not None
        kept = await notice_store.get_notice_occurrence(locator.key, locator.occurrence)
        return kept if kept is not None else await notice_store.get_notice(locator.key)

    async def checked_notice(
        locator: _NoticeLocator, auth_context: AuthContext | None
    ) -> _CheckedNotice | None:
        """What the caller may see of an occurrence now; ``None`` as for an unknown item.

        A notice's state and text leave only through here, both from the one record that
        the access rule was asked about: a second read could find another role's text. The
        rule decides about an open notice alone, as in the list. A knowledge flag that no
        longer waits says what it said only to a caller who can read its entry now, and
        for anyone else a replaced one isn't there.
        """

        notice = await stored_notice(locator)
        state = _notice_state(notice, locator, cayu_app)
        if (
            state is None
            or notice is None
            or not await inbox_gate.permits(auth_context, inbox_gate.notice_scope(notice))
        ):
            return None
        past = None
        if state.item is None and notice.occurrence == locator.occurrence:
            if await may_read_flagged(notice, auth_context):
                past = _notice_item(notice, cayu_app).model_copy(update={"decisions": []})
            elif notice.replaced_at is not None:
                return None
        return _CheckedNotice(locator, notice, state, past)

    async def may_read_flagged(notice: Notice, auth_context: AuthContext | None) -> bool:
        """Whether the caller can read the entry that ``notice`` flags, if it flags one."""

        flag = knowledge_flag(notice)
        if flag is None or (
            not inbox_gate.applies(auth_context)
            and has_full_access(auth_context, control_plane_roles)
        ):
            return True
        if knowledge_review_workflow is None:
            return False
        load = inbox_gate.entry_loader(
            auth_context, knowledge_review_workflow(), control_plane_roles
        )
        try:
            return await load(flag.ref.entry_id, None) is not None
        except PermissionError:
            return False

    async def notice_item_state(
        checked: _CheckedNotice, auth_context: AuthContext | None
    ) -> InboxItemState:
        """An occurrence read on its own: with what it said, and the item before it."""

        locator, previous = checked.locator, None
        if locator.occurrence > 1:
            before = _NoticeLocator(locator.key, locator.occurrence - 1)
            earlier = await checked_notice(before, auth_context)
            if earlier is not None and earlier.notice.occurrence == before.occurrence:
                previous = earlier.state.id
        return checked.state.model_copy(update={"past_item": checked.past, "previous_id": previous})

    async def settle_notice_item(
        locator: _NoticeLocator,
        state: InboxItemState,
        body: InboxSettleRequest,
        auth_context: AuthContext | None,
    ) -> InboxSettleResponse:
        if body.decision not in INBOX_DECISIONS["notice"]:
            raise HTTPException(status_code=422, detail="A notice accepts acknowledge or answer.")
        if body.decision == "answer":
            return await answer_notice_item(locator, state, body, auth_context)
        if state.status == "settled" and state.settlement is not None:
            if state.settlement.decision == "acknowledge":
                return InboxSettleResponse(replayed=True, item=state)
            raise _state_conflict(state)
        if state.status != "pending":
            raise _state_conflict(state)
        try:
            acknowledged = await cayu_app.acknowledge_notice(
                locator.key,
                locator.occurrence,
                by=None if auth_context is None else auth_context.subject,
                reason=None if body.reason is None else cayu_app.redact_json(body.reason),
            )
        except NoticeConflict as exc:
            checked = await checked_notice(locator, auth_context)
            if checked is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND) from exc
            current = checked.state
            if current.settlement is not None and current.settlement.decision == "acknowledge":
                return InboxSettleResponse(replayed=True, item=current)
            if current.status == "pending":
                raise _conflict(
                    "not_settleable",
                    "This notice asks a question, which takes an answer, not an acknowledgement.",
                    current,
                ) from exc
            raise _state_conflict(current) from exc
        recorded = _notice_state(acknowledged, locator, cayu_app)
        assert recorded is not None
        return InboxSettleResponse(replayed=False, item=recorded)

    async def answer_notice_item(
        locator: _NoticeLocator,
        state: InboxItemState,
        body: InboxSettleRequest,
        auth_context: AuthContext | None,
    ) -> InboxSettleResponse:
        """Record an answer; the store decides whether this occurrence still takes one."""

        extra = (body.reason, body.task_worker_id, body.task_continuation, body.review_reference)
        if any(value is not None for value in extra):
            # Only a waiting session's question takes these: refused rather than dropped.
            raise HTTPException(status_code=422, detail="A notice takes only the answer itself.")
        assert body.answer is not None
        by = None if auth_context is None else auth_context.subject
        try:
            answered = await cayu_app.answer_notice(
                locator.key, locator.occurrence, body.answer, by=by
            )
        except NoticeConflict as exc:
            checked = await checked_notice(locator, auth_context)
            if checked is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND) from exc
            current = checked.state
            if current.status == "pending":
                detail = "This notice asks no question; it accepts acknowledge."
                raise HTTPException(status_code=422, detail=detail) from exc
            if current.status == "superseded":
                message = "The question was asked again as a new item; answer that one."
                raise _conflict("superseded", message, current) from exc
            ended = current.settlement
            first_answer = checked.notice.answer
            if first_answer is not None and first_answer.text == cayu_app.redact_json(body.answer):
                # Raised again since; what was recorded for this occurrence still stands. It
                # was redacted before it was stored.
                return InboxSettleResponse(replayed=True, item=current)
            expired = ended is not None and ended.decision == "expire"
            code = "expired" if expired else "already_settled"
            message = cayu_app.redact_json(str(exc))
            if ended is not None and ended.answer is not None:
                # Quoted as JSON, so what a person wrote stays on one line and apart from ours.
                recorded_text = json.dumps(ended.answer, ensure_ascii=False)
                message = f"{message.rstrip('.')}: {recorded_text}"
            raise _conflict(code, message, current) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # From the notice as recorded, so what the application does next doesn't hide it.
        recorded = _notice_state(answered, locator, cayu_app)
        assert recorded is not None
        # Read as open and yet somebody else's: theirs was recorded just before this one.
        first = answered.answer is not None and answered.answer.by != by
        return InboxSettleResponse(replayed=state.status == "settled" or first, item=recorded)

    async def tail_items(
        phase: _Phase,
        auth_context: AuthContext | None,
        limit: int,
        after: str | None,
        sealed: bool,
        filters: list[str | None],
        q: str | None,
        role: str | None,
    ) -> tuple[list[InboxItem], str | None]:
        """One page of the phases after the session items: notices, then knowledge."""

        if phase == "notices":
            return await notice_items(auth_context, limit, after, sealed, filters, q, role)
        return await knowledge_items(auth_context, limit, after, sealed, filters, q)

    # ── Routes ───────────────────────────────────────────────────────────────

    async def visible_item(
        item_id: str, auth_context: AuthContext | None
    ) -> tuple[
        InboxItemState,
        _SessionItem | tuple[KnowledgeReviewWorkflow, _KnowledgeLocator] | _CheckedNotice,
    ]:
        """Resolve an item the caller may see; anything else is 404, like an unknown id."""

        locator = _decode_item_id(item_id)
        if isinstance(locator, _SessionLocator):
            item = await resolve_session_item(locator)
            if item is not None and await inbox_gate.permits(
                auth_context,
                inbox_gate.item_scope(
                    item.session, item.kind, attention_id=item.reference.attention_id
                ),
            ):
                return await session_item_state(item), item
        elif isinstance(locator, _KnowledgeLocator) and knowledge_review_workflow is not None:
            workflow = knowledge_review_workflow()
            known = await knowledge_item_state(workflow, locator, auth_context)
            hidden_settled = False
            if (
                known is not None
                and known[0].status == "unavailable"
                and workflow.review_access_scope != workflow.access_scope
            ):
                # Revision `locator.revision + 1` is archived (dropped), while a newer
                # pending revision lets `locator.revision` stay readable in the access scope.
                reviewed = await knowledge_item_state(workflow, locator, auth_context, review=True)
                if reviewed is not None and reviewed[0].status == "settled":
                    known = reviewed
                    hidden_settled = True
            # A pending item was checked with the notes it shows, and isn't read again.
            if known is not None and (
                known[0].item is not None
                or await inbox_gate.permits_proposal(auth_context, workflow, known[1])
            ):
                state = (
                    redact_hidden_settlement(known[0], auth_context) if hidden_settled else known[0]
                )
                return state, (workflow, locator)
        elif isinstance(locator, _NoticeLocator) and notice_store is not None:
            checked = await checked_notice(locator, auth_context)
            if checked is not None:
                return checked.state, checked
        raise HTTPException(status_code=404, detail=_NOT_FOUND, headers=_NO_STORE)

    def choices_for(item: InboxItem, person: AuthContext | None) -> InboxItem:
        """Keep the call visible even when only a full-access reviewer can act."""
        if item.kind == "recovery" and not has_full_access(person, control_plane_roles):
            return item.model_copy(update={"decisions": []})
        return item

    def clean_role(role: str | None) -> str | None:
        """The role to list, as a notice may name it."""

        role = _clean_optional_query_value(role, "role")
        try:
            return None if role is None else notice_role(role)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc), headers=_NO_STORE) from exc

    async def inbox_page(
        auth_context: AuthContext | None,
        limit: int,
        cursor: str | None,
        session_id: str | None,
        agent_name: str | None,
        kind: InboxItemKind | None,
        q: str | None,
        review_purpose: str | None = None,
        role: str | None = None,
    ) -> InboxPage:
        public_session = _clean_optional_query_value(session_id, "session_id")
        agent_name = _clean_optional_query_value(agent_name, "agent_name")
        q = _clean_optional_query_value(q, "q")
        role = clean_role(role)
        # A cursor of a list without a role stays the one it was.
        filters = [public_session, agent_name, kind, q, *(() if role is None else (role,))]
        phase, after, sealed = (
            ("actions", None, False)
            if cursor is None
            else _decode_cursor(_unfilter_cursor(cursor, filters))
        )
        sessionless = public_session is None and agent_name is None
        knowledge = (
            knowledge_review_workflow is not None
            and kind in (None, "knowledge")
            and sessionless
            and role is None
        )
        notices = notice_store is not None and kind in (None, "notice") and sessionless
        # The phases after the session items, in the order the inbox lists them.
        tails: list[_Phase] = [
            tail for tail, listed in (("notices", notices), ("knowledge", knowledge)) if listed
        ]
        private_session = public_session
        if public_session is not None:
            try:
                private_session = await cayu_app._resolve_public_session_id(public_session)
            except ValueError:
                # Unknown public aliases must not reveal private session identity.
                return InboxPage(items=[], next_cursor=None, has_more=False)
        query = PendingActionQuery(
            session_id=private_session,
            agent_name=agent_name,
            kind=next(
                (pending for pending, listed in PENDING_KINDS.items() if listed == kind), None
            ),
            exclude_controller_forks=True,
            limit=limit,
        )
        issues: list[InboxIssue] = []
        if phase != "actions":
            if phase not in tails:
                return InboxPage(items=[], next_cursor=None, has_more=False)
            items, next_cursor = await tail_items(
                phase, auth_context, limit, after, sealed, filters, q, role
            )
            following = tails[tails.index(phase) + 1 :]
        else:
            if kind in {"knowledge", "notice"} or role is not None:
                # Only a notice names a role.
                items, next_cursor = [], None
            else:
                items, issues, next_cursor = await session_items(
                    auth_context,
                    after,
                    sealed,
                    limit,
                    query,
                    filters,
                    q,
                    review_context(auth_context, review_purpose),
                )
            following = tails
        for tail in following:
            if next_cursor is not None:
                break
            if items:
                next_cursor = _encode_cursor(tail, None)
                break
            items, next_cursor = await tail_items(
                tail, auth_context, limit, None, False, filters, q, role
            )
        return InboxPage(
            items=[choices_for(item, auth_context) for item in items],
            next_cursor=_filtered_cursor(next_cursor, filters),
            has_more=next_cursor is not None,
            issues=issues,
        )

    async def counts(
        auth_context: AuthContext | None,
        session_id: str | None = None,
        agent_name: str | None = None,
        q: str | None = None,
        role: str | None = None,
    ) -> InboxCounts:
        role = clean_role(role)
        session_id = _clean_optional_query_value(session_id, "session_id")
        agent_name = _clean_optional_query_value(agent_name, "agent_name")
        q = _clean_optional_query_value(q, "q")
        if inbox_gate.applies(auth_context):
            return InboxCounts.unavailable("access_limited")
        filtered = q is not None or role is not None
        stored = None if filtered else await stored_counts(session_id, agent_name)
        if stored is not None:
            return stored

        async def read_page(cursor: str | None) -> InboxPage:
            return await inbox_page(
                auth_context,
                _PENDING_SCAN_LIMIT,
                cursor,
                session_id,
                agent_name,
                None,
                q,
                role=role,
            )

        return await count_inbox(read_page)

    async def stored_counts(session_id: str | None, agent_name: str | None) -> InboxCounts | None:
        """Counts from stored pending-action flags and the pending-knowledge count.

        ``None`` when a store can't count natively; the caller then scans pages.
        """

        private_session = session_id
        if session_id is not None:
            try:
                private_session = await cayu_app._resolve_public_session_id(session_id)
            except ValueError:
                return InboxCounts(counts=dict(_ZERO_COUNTS), total_count=0, complete=True)
        try:
            pending = await session_store.count_pending_actions(
                PendingActionQuery(
                    session_id=private_session,
                    agent_name=agent_name,
                    exclude_controller_forks=True,
                )
            )
        except NotImplementedError:
            return None
        counts: dict[InboxItemKind, int] = dict(_ZERO_COUNTS)
        for pending_kind, listed in PENDING_KINDS.items():
            counts[listed] += pending.get(pending_kind, 0)
        if knowledge_review_workflow is not None and session_id is None and agent_name is None:
            listed_knowledge = await knowledge_review_workflow().list_pending(
                limit=1, max_bytes=_KNOWLEDGE_PAGE_MAX_BYTES
            )
            waiting = listed_knowledge.total_entries_known
            unlisted = await unlisted_merges(knowledge_review_workflow()) if waiting else 0
            if waiting is None or unlisted is None:
                return None
            counts["knowledge"] = max(0, waiting - unlisted)
        if notice_store is not None and session_id is None and agent_name is None:
            counts["notice"] = await notice_store.count_notices()
        return InboxCounts(counts=counts, total_count=sum(counts.values()), complete=True)

    async def item_state(item_id: str, auth_context: AuthContext | None) -> InboxItemState:
        state, source = await visible_item(item_id, auth_context)
        if state.item is not None:
            state = state.model_copy(update={"item": choices_for(state.item, auth_context)})
        if isinstance(source, _CheckedNotice):
            return await notice_item_state(source, auth_context)
        if (
            isinstance(source, _SessionItem)
            and source.kind in {"approval", "question"}
            and source.pending is not None
            and state.item is not None
        ):
            revalidate = getattr(cayu_app, "_revalidated_pending_calls", None)
            if revalidate is not None:
                expected_action_id = (
                    source.pending.approval_id
                    if source.kind == "approval"
                    else source.pending.input_id
                )
                revalidation = await revalidate(
                    source.session,
                    expected_kind=source.kind,
                    expected_action_id=expected_action_id,
                )
                if revalidation is not None:
                    state = state.model_copy(
                        update={"item": _with_revalidated_calls(state.item, revalidation, cayu_app)}
                    )
        if (
            isinstance(source, _SessionItem)
            and source.kind == "approval"
            and source.pending is not None
            and source.pending.approval_id is not None
        ):
            # Only here, one item at a time: the list never reads it.
            relied = await inbox_knowledge_reliance(
                cayu_app,
                source.session.id,
                source.pending.approval_id,
                person=auth_context,
                gate=inbox_gate,
                workflow=(
                    None if knowledge_review_workflow is None else knowledge_review_workflow()
                ),
                roles=control_plane_roles,
            )
            if relied is not None:
                state = state.model_copy(update={"knowledge_relied_on": relied})
        if (
            isinstance(source, _SessionItem)
            and source.kind == "recovery"
            and source.pending is not None
            and source.pending.round_id is not None
            and source.pending.tool_call_id is not None
            and state.item is not None
        ):
            # Only here, one item at a time: the list never reads the session's events.
            command_summary = await recovery_command_summary(source.pending)
            if command_summary is not None:
                state = state.model_copy(
                    update={
                        "item": state.item.model_copy(update={"command_summary": command_summary})
                    }
                )
        return state

    async def settle(
        item_id: str, body: InboxSettleRequest, auth_context: AuthContext | None
    ) -> InboxSettleResponse:
        try:
            state, source = await visible_item(item_id, auth_context)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            repeated = await repeated_hidden_drop(item_id, body, auth_context)
            if repeated is None:
                raise
            return repeated
        if isinstance(source, _SessionItem):
            answer = await settle_session_item(source, body, auth_context)
        elif isinstance(source, _CheckedNotice):
            answer = await settle_notice_item(source.locator, state, body, auth_context)
        else:
            workflow, locator = source
            if (
                state.status in {"settled", "unavailable"}
                and workflow.review_access_scope != workflow.access_scope
            ):
                repeated = await repeated_hidden_drop(item_id, body, auth_context)
                if repeated is not None:
                    return repeated
            answer = await settle_knowledge_item(workflow, locator, state, body, auth_context)
            cayu_app._knowledge_decided()
        if answer.item.status != "settled" or answer.item.settlement is None:
            # A settle answers success only with the item settled: one still pending
            # was not decided, so it is refused with its state rather than reported done.
            raise _conflict(
                "not_settleable",
                f"This {answer.item.kind} wasn't settled; it is {answer.item.status}.",
                answer.item,
            )
        return answer

    async def repeated_hidden_drop(
        item_id: str, body: InboxSettleRequest, auth_context: AuthContext | None
    ) -> InboxSettleResponse | None:
        """Answer a repeated Drop of a proposal the knowledge scope can no longer read, or
        a repeated Keep of a correction a knowledge check proposed, archived once applied.

        An agent's recall scope (active and pending entries) can't read a proposal once it
        is dropped, so the item isn't found. Read as a reviewer, the drop is replayed to
        anyone the inbox access rule lets see the proposal. Who dropped it and why go only
        to that person or a full-access caller. A kept correction is replayed alike to the
        one who kept it, if the rule still lets them see the entry it corrects; anyone
        else gets its settled state as a conflict, as for any keep. ``None`` when there's
        no such decision, so the route answers 404 as before.
        """

        locator = _decode_item_id(item_id)
        if not isinstance(locator, _KnowledgeLocator) or knowledge_review_workflow is None:
            return None
        workflow = knowledge_review_workflow()
        if workflow.review_access_scope == workflow.access_scope:
            return None
        known = await knowledge_item_state(workflow, locator, auth_context, review=True)
        if known is None:
            return None
        state, proposal = known
        if not await inbox_gate.permits_proposal(auth_context, workflow, proposal):
            return None
        settled = state.settlement
        if state.status != "settled" or settled is None:
            return None
        applied = settled.decision == "keep" and knowledge_correction_target(proposal) is not None
        if settled.decision != "drop" and not applied:
            return None
        if body.decision not in INBOX_DECISIONS["knowledge"]:
            raise HTTPException(
                status_code=422, detail="A knowledge proposal accepts keep or drop."
            )
        identity, annotations = _knowledge_reviewer_attribution(auth_context)
        mine = settled.decided_by == knowledge_decider(annotations, identity)
        shown = redact_hidden_settlement(state, auth_context)
        if applied:
            if body.decision != "keep" or not mine:
                raise _state_conflict(shown)
            await inbox_gate.require_corrected(auth_context, workflow, locator.entry_id)
            return InboxSettleResponse(replayed=True, item=shown)
        if body.decision != "drop" or (
            mine and settled.reason != cayu_app.redact_json(body.reason)
        ):
            raise _state_conflict(shown)
        return InboxSettleResponse(replayed=True, item=shown)

    asking = InboxAsk(
        cayu_app=cayu_app,
        session_store=session_store,
    )

    async def ask(
        item_id: str, question: str, auth_context: AuthContext | None
    ) -> InboxAskConversation:
        state, source = await visible_item(item_id, auth_context)
        if not isinstance(source, _SessionItem) or source.kind not in ("approval", "question"):
            raise _conflict("not_settleable", f"A {state.kind} has no agent to ask.", state)
        if state.item is None or source.pending is None:
            raise _state_conflict(state)
        return await asking.ask(
            source.session, state.item, source.reference.attention_id, auth_context, question
        )

    async def conversation(item_id: str, auth_context: AuthContext | None) -> InboxAskConversation:
        _state, source = await visible_item(item_id, auth_context)
        if not isinstance(source, _SessionItem):
            return InboxAskConversation(item_id=item_id)
        return await asking.conversation(
            source.session, item_id, source.reference.attention_id, auth_context
        )

    return InboxOperations(
        ask=ask,
        conversation=conversation,
        page=inbox_page,
        counts=counts,
        state=item_state,
        settle=settle,
        pending_item=pending_item,
    )


def register_inbox_routes(
    router: APIRouter,
    bounded_router: APIRouter,
    *,
    optional_auth_context: Depends,
    **options: Any,
) -> InboxOperations:
    """Register the inbox list, read and settle routes over ``inbox_operations(**options)``."""

    operations = inbox_operations(**options)
    inbox_auth_context = cast("AuthContext | None", optional_auth_context)

    @router.get(
        "/inbox",
        response_model=InboxPage,
        responses={
            409: {"model": ApiErrorResponse},
            413: {"model": ApiErrorResponse, "description": "Content Too Large"},
            422: {"model": ApiErrorResponse, "description": "Unprocessable Content"},
        },
        description=(
            "List what is waiting on a person: approvals, questions and recovery items "
            "from this agent's sessions, then the application's open notices and knowledge "
            "proposals on their own pages. A "
            "configured inbox access rule hides items the caller may not see and settle, "
            "here and on every other route that lists or settles them. Follow "
            "`next_cursor` until it is null. With `review_purpose`, each approval's `review` "
            "says in one line what it is about, as the caller's own human review for that "
            "purpose shows it. `role` lists only the notices raised for that role; it narrows "
            "what the caller may see and never widens it."
        ),
    )
    async def list_inbox(
        response: Response,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        cursor: Annotated[str | None, Query(min_length=1, max_length=8192)] = None,
        session_id: Annotated[str | None, Query(max_length=4096)] = None,
        agent_name: Annotated[str | None, Query(max_length=4096)] = None,
        kind: InboxItemKind | None = None,
        q: Annotated[str | None, Query(max_length=4096)] = None,
        review_purpose: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
        role: InboxRoleQuery = None,
        auth_context: AuthContext | None = inbox_auth_context,
    ) -> InboxPage:
        response.headers.update(_NO_STORE)
        return await operations.page(
            auth_context, limit, cursor, session_id, agent_name, kind, q, review_purpose, role
        )

    @router.get(
        "/inbox/counts",
        response_model=InboxCounts,
        responses={
            409: {"model": ApiErrorResponse},
            413: {"model": ApiErrorResponse, "description": "Content Too Large"},
        },
        description=(
            "Count every pending inbox kind independently of list page size. "
            "Limited callers receive unavailable counts, never hidden totals. Without `q`, "
            "counts come from the stores' stored pending-action flags and pending-knowledge "
            "count when they keep them; otherwise, and with `q` or `role`, this reads bounded source "
            "pages to exhaustion, and source issues yield unavailable counts. The response "
            "carries a weak ETag; send it back as If-None-Match to get 304 when nothing changed."
        ),
    )
    async def inbox_counts(
        response: Response,
        session_id: Annotated[str | None, Query(max_length=4096)] = None,
        agent_name: Annotated[str | None, Query(max_length=4096)] = None,
        q: Annotated[str | None, Query(max_length=4096)] = None,
        role: InboxRoleQuery = None,
        if_none_match: Annotated[str | None, Header(max_length=1024)] = None,
        auth_context: AuthContext | None = inbox_auth_context,
    ) -> Response | InboxCounts:
        response.headers.update(_NO_STORE)
        counts = await operations.counts(auth_context, session_id, agent_name, q, role)
        return conditional_counts(counts, response, if_none_match)

    @router.get(
        "/inbox/{item_id}",
        response_model=InboxItemState,
        responses={404: {"model": ApiErrorResponse}},
        description=(
            "Read one item's current state: the item while it is pending, and who "
            "settled it, how and when once it is settled, wherever that happened."
        ),
    )
    async def get_inbox_item(
        item_id: ItemIdPath,
        response: Response,
        auth_context: AuthContext | None = inbox_auth_context,
    ) -> InboxItemState:
        response.headers.update(_NO_STORE)
        return await operations.state(item_id, auth_context)

    @bounded_router.post(
        "/inbox/{item_id}/settle",
        response_model=InboxSettleResponse,
        responses={
            400: {"model": ApiErrorResponse},
            403: {"model": ApiErrorResponse},
            404: {"model": ApiErrorResponse},
            409: {"model": InboxConflictResponse},
        },
        description=(
            "Settle one item as the authenticated caller: approve (optionally with "
            "changed arguments) or deny an approval, answer a question, keep or drop a "
            "knowledge proposal, acknowledge a notice or answer the question it asks. Returns once the Runtime durably "
            "accepted the decision; the agent carries on in the background. Repeating the exact decision returns "
            "the recorded settlement with `replayed: true`. Any other settle of a settled, "
            "replaced or expired item gets 409 with the item's current state."
        ),
    )
    async def settle_inbox_item(
        item_id: ItemIdPath,
        body: InboxSettleRequest,
        response: Response,
        auth_context: AuthContext | None = inbox_auth_context,
    ) -> InboxSettleResponse:
        response.headers.update(_NO_STORE)
        return await operations.settle(item_id, body, auth_context)

    @router.get(
        "/inbox/{item_id}/ask",
        response_model=InboxAskConversation,
        responses={404: {"model": ApiErrorResponse}},
        description=(
            "Read what the caller asked the agent about this item, and its answers. It can "
            "still be read once the item is settled."
        ),
    )
    async def get_inbox_conversation(
        item_id: ItemIdPath,
        response: Response,
        auth_context: AuthContext | None = inbox_auth_context,
    ) -> InboxAskConversation:
        response.headers.update(_NO_STORE)
        return await operations.conversation(item_id, auth_context)

    @bounded_router.post(
        "/inbox/{item_id}/ask",
        response_model=InboxAskConversation,
        responses={
            404: {"model": ApiErrorResponse},
            409: {"model": ApiErrorResponse | InboxConflictResponse},
            422: {"model": ApiErrorResponse, "description": "The question is blank."},
        },
        description=(
            "Ask the agent about an approval or question it is waiting on. The question goes "
            "to a side conversation, a fork of the paused session without tools; the item "
            "stays as it is and can be decided at any point. Returns once the question was "
            "accepted, with `answering: true`: read the conversation for the answer. Refused "
            "with 409 once the item is settled, or while the last answer is on its way."
        ),
    )
    async def ask_about_inbox_item(
        item_id: ItemIdPath,
        body: InboxAskRequest,
        response: Response,
        auth_context: AuthContext | None = inbox_auth_context,
    ) -> InboxAskConversation:
        response.headers.update(_NO_STORE)
        return await operations.ask(item_id, body.question, auth_context)

    return operations
