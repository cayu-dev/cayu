"""The agent's inbox: what is waiting on a person, and how a person settles it.

Approvals, questions and recovery items are the agent's own pending actions;
knowledge proposals are its pending knowledge entries; notices are what the
application raised for a person to know about (``cayu.notices``), with no session
behind them. The inbox lists them as one kind of record, settles approvals,
questions and knowledge proposals through the Runtime's exact-action APIs,
dismisses a recovery item by abandoning its session, and records a person's
acknowledgement of a notice, so a decision made from Cayu Cloud, the agent's own
app or the Developer dashboard shows as settled in the other two. The person who
decides is always the verified caller.

``InboxAccess`` is the deployment's rule for who may see and settle an item. It
is one decision point: the server applies it on every route that lists or
settles an approval, question, recovery item or knowledge proposal, not only on
the inbox routes. Without one, every caller the server's authentication admits
may, as with the rest of the control plane.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cayu._command_summary import EffectClass
from cayu._validation import (
    canonical_bounded_durable_json_bytes,
    copy_durable_json_object,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.approvals.actors import ResolutionActorSource
from cayu.approvals.review import HumanReviewReference
from cayu.approvals.revisions import ApprovalRevision
from cayu.approvals.tools import copy_approved_tool_arguments
from cayu.deadlines import ExecutionDeadlineReport
from cayu.execution_profiles import (
    EXECUTION_PROFILE_ADOPTION_ID_MAX_CHARS,
    EXECUTION_PROFILE_ADOPTION_TEXT_MAX_CHARS,
)
from cayu.notices import NoticeField, NoticeSeverity
from cayu.server.auth import AuthContext

InboxItemKind = Literal["approval", "question", "recovery", "knowledge", "notice"]
InboxDecision = Literal[
    "approve", "deny", "answer", "recover", "dismiss", "keep", "drop", "acknowledge"
]
# ``resolve``: the application resolved a notice before anyone acknowledged it.
InboxSettledDecision = Literal[
    "approve",
    "deny",
    "expire",
    "answer",
    "recover",
    "dismiss",
    "keep",
    "drop",
    "acknowledge",
    "resolve",
]
InboxItemStatus = Literal["pending", "settled", "superseded", "unavailable"]
# ``profile_changed``: the application changed while the approval was pending and
# the decision did not adopt the current execution profile; settle it again with
# ``profile_adoption``. A question can't adopt a change: it answers
# ``not_settleable``, as does a session whose provider this server doesn't have.
# ``evidence_rejected`` and ``outcome_still_unknown``: a recovery's reconciler found
# the evidence doesn't match the call, or couldn't tell what happened; the item
# stays pending.
#: A ``digest`` of ``InboxKnowledgeReliance``, as an approval sends it back.
KNOWLEDGE_SEEN_PATTERN = "^[0-9a-f]{64}$"
KnowledgeSeen = Annotated[
    str | None,
    Field(
        pattern=KNOWLEDGE_SEEN_PATTERN,
        description=(
            "The digest of the knowledge_relied_on the approver was shown. The approval is "
            "refused (409) when the call no longer rests on that."
        ),
    ),
]
InboxConflictCode = Literal[
    "already_settled",
    "superseded",
    "expired",
    "unavailable",
    "not_settleable",
    "conflict",
    "profile_changed",
    "knowledge_changed",
    "evidence_rejected",
    "outcome_still_unknown",
]
InboxIssueCode = Literal[
    "source_too_large",
    "source_too_complex",
    "source_invalid",
    "knowledge_truncated",
    "inbox_truncated",
]

INBOX_REASON_MAX_CHARS = 4096
INBOX_ANSWER_MAX_CHARS = 16_384
#: The largest ``structured`` evidence a recovery takes, as canonical JSON.
INBOX_STRUCTURED_MAX_BYTES = 64 * 1024

#: The decisions each kind of item accepts. A recovery item is recovered with the
#: evidence its ``recovery`` names, when it lists ``recover``, or dismissed, which
#: abandons its session (``CayuApp.abandon_session``).
INBOX_DECISIONS: dict[str, tuple[InboxDecision, ...]] = {
    "approval": ("approve", "deny"),
    "question": ("answer",),
    "recovery": ("recover", "dismiss"),
    "knowledge": ("keep", "drop"),
    # A notice that asks a question takes ``answer`` alone, any other ``acknowledge`` alone.
    "notice": ("acknowledge", "answer"),
}
#: Decisions that settle an item without continuing a session.
_SESSIONLESS_DECISIONS = frozenset({"dismiss", "keep", "drop", "acknowledge"})
#: Decisions that need a ``reason``.
_REASONED_DECISIONS = frozenset({"dismiss", "recover"})
#: Result controls that keep a failure unsettled (``manual_recovery_settlement``),
#: so a recovered failure can't carry them.
_UNSETTLED_FAILURE_CONTROLS = ("outcome_unknown", "manual_reconciliation_required")


def inbox_decisions(
    kind: InboxItemKind, execution_deadline: ExecutionDeadlineReport | None
) -> list[InboxDecision]:
    """What an item of ``kind`` accepts now.

    An approval whose session's execution deadline passed for good can't continue,
    so it can only be denied: the denial ends the session without running anything.
    """

    if kind == "approval" and execution_deadline is not None and execution_deadline.passed():
        return ["deny"]
    return list(INBOX_DECISIONS[kind])


class _InboxModel(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class InboxKnowledgeEntry(_InboxModel):
    """The exact knowledge revision a knowledge proposal asks a person to keep or drop."""

    entry_id: str
    revision: int = Field(ge=1)
    kind: str


class InboxKnowledgeEarlierDrop(_InboxModel):
    """The reviewed drop of an entry that was proposed again since."""

    revision: int = Field(ge=1, description="The archived revision that records it.")
    decided_by: str | None = Field(
        default=None, description="Null where only that reviewer or a full-access caller may know."
    )
    decided_at: datetime
    reason: str | None = Field(
        default=None, description="The reviewer's reason, redacted; withheld as decided_by is."
    )


class MergedKnowledgeNote(_InboxModel):
    """One note that a merge would replace or cites, redacted for known secrets."""

    entry_id: str
    revision: int = Field(ge=1, description="The revision that was merged.")
    kept: Literal["archives", "leaves"] = Field(
        description="What keeping the merge does to the note: archives it, or leaves it as it is."
    )
    changed: bool = Field(
        description=(
            "Whether the note was changed or deleted after the merge was proposed, which then "
            "can't be kept."
        )
    )
    withheld: bool = Field(
        description=(
            "Whether the note is there but you may not read it as it is now, such as an "
            "archived one without full access. The merge can still be dropped."
        )
    )
    current_revision: int | None = Field(
        description="The revision shown here; null when the note is gone or withheld from you."
    )
    status: str | None = Field(description="That revision's status; null like current_revision.")
    kind: str | None
    title: str | None
    text: str | None = Field(
        description="That revision's whole text, untrusted; null like current_revision."
    )


class InboxKnowledgeProposal(InboxKnowledgeEntry):
    """A knowledge proposal's revision, the notes it merges, and who dropped the same entry
    before."""

    merges: list[MergedKnowledgeNote] | None = Field(
        default=None,
        description=(
            "The notes a proposed merge was made from. Present on a single-item read "
            "(GET /api/inbox/{item_id}); null in the list and for other proposals."
        ),
    )

    dropped_before: InboxKnowledgeEarlierDrop | None = Field(
        default=None,
        description=(
            "Set when a reviewer dropped this entry and it was proposed again. The item's "
            "detail starts with it too."
        ),
    )


class InboxNotice(_InboxModel):
    """The occurrence of an application notice an item names (``cayu.notices``)."""

    key: str
    occurrence: int = Field(ge=1)
    severity: NoticeSeverity
    role: str | None = Field(
        default=None,
        description="Who the application raised it for. An address: it hides the item from no one.",
    )
    agent: str | None = Field(default=None, description="The Agent it is about.")
    link: str | None = Field(
        default=None,
        description=(
            "The application's own page for it: an https address, or a path on the site the "
            "application serves. Show where it leads."
        ),
    )
    fields: list[NoticeField] = Field(
        default_factory=list, description="Its named values, in the application's order."
    )
    answer_by: datetime | None = Field(
        default=None, description="When the question it asks expires; null when it never does."
    )


class InboxTaintSource(_InboxModel):
    """A tool call whose result added taint labels the approved tool is protected from."""

    tool_name: str
    event_id: str | None = Field(
        default=None,
        description=(
            "The session event that recorded the call's result. Null for an earlier call "
            "in the same tool round, which has not run yet."
        ),
    )
    taint_labels: list[str] = Field(description="The matched labels this call added first.")


class InboxPlannedRun(_InboxModel):
    """A run an approved call will make in another place."""

    tool_name: str
    place: str
    needs_approval: bool = Field(
        description="Whether this run is one that needs a person; approving the call covers it."
    )
    reason: str | None = None


class InboxApprovalCall(_InboxModel):
    """One of the calls that approving, or answering a question, lets go on."""

    tool_name: str | None = Field(
        description="Null for a withheld call: its name may be one the model made up."
    )
    on_grant: Literal["eligible", "denied", "withheld", "refused", "unchecked"] = Field(
        description=(
            "What approving or answering does with it. eligible: it runs. denied: the policy refused it. "
            "withheld: nothing allows it, so it can't run. refused: the current profile would refuse "
            "this call if approved or answered; deny so the agent can ask again. unchecked: the "
            "session's execution profile changed and this call has not been checked yet (open the "
            "item to check it). Denying runs none of them."
        )
    )
    reason: str | None = Field(
        default=None, description="The policy's reason, public as the approval's own is."
    )
    planned_runs: list[InboxPlannedRun] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="The runs its tool will make in other places if it runs, as it planned them.",
    )


class InboxApproval(_InboxModel):
    """What kind of action an approval is for, and why it was asked.

    Every value is a name the application chose (a tool's declared effect, a
    policy kind, taint labels, tool names), never model or outside text, so it
    is shown without a human review policy.
    """

    tool_effect: Literal["none", "idempotent", "external"] = Field(
        description="The tool's declared effect (ToolEffect)."
    )
    policy: Literal["taint_aware", "approval_floor", "mandatory_control"] | None = Field(
        default=None,
        description=(
            "Which policy asked: taint_aware (TaintAwareToolPolicy matched "
            "matched_taint_labels), approval_floor (the tool's approval_reason) or "
            "mandatory_control; null for any other policy."
        ),
    )
    matched_taint_labels: list[str] = Field(
        default_factory=list,
        description="The taint labels that matched the tool's protection, when taint_aware asked.",
    )
    taint_sources: list[InboxTaintSource] = Field(
        default_factory=list,
        description=(
            "The earliest call that added each matched label. A label the run request or "
            "the session's metadata seeded has none."
        ),
    )
    calls: list[InboxApprovalCall] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Every call this decision settles, in the model's order, the one tool_name names "
            "included. Absent when they can't be read: say so, since approving may run others."
        ),
    )


class InboxRecovery(_InboxModel):
    """What recovering a recovery item takes.

    Every recovery takes a ``reason``. ``evidence``: ``lookup`` (send no evidence and
    Cayu asks the external system through the tool's reconciler, or send ``structured``
    naming the effect), ``structured`` (send ``structured`` naming the effect), or
    ``outcome`` (the call has no effect record: send ``outcome`` and ``message``, and
    optionally ``structured``, saying
    what happened). On the reconciler's paths the reconciler checks the evidence and
    the call's result is its own answer, not the person's text.
    """

    evidence: Literal["lookup", "structured", "outcome"]
    evidence_schema: dict[str, Any] | None = Field(
        default=None,
        description=(
            "The JSON Schema ``structured`` must match: the reconciler's result schema, "
            "naming the fields that point at the effect. Null for ``outcome``."
        ),
    )
    answer_required: bool = Field(
        default=False,
        description=(
            "The call was in a question's round whose answer isn't on record: send the "
            "question's ``answer`` too."
        ),
    )


class InboxItemReview(_InboxModel):
    """What the person's human review of an approval says it is about, in one line."""

    status: Literal["permitted", "redacted", "unavailable"]
    label: str | None = Field(
        default=None, description="What the line is, such as the argument it came from."
    )
    text: str | None = Field(
        default=None,
        description="The line the policy chose; null when it chose none or withholds the review.",
    )
    calls: int = Field(
        ge=0,
        description=(
            "How many calls approving covers. The line can be about one of several: the review "
            "names them all."
        ),
    )


class InboxCommandSummary(_InboxModel):
    """What a recovery item's call ran, recorded before each runner command started.

    No argument text: program names and one effect class from a fixed table in
    Cayu. A program the table doesn't list is named only when its round's secrets
    were all known up front; otherwise it is withheld.
    """

    programs: list[str] = Field(description="The programs the call ran, in order, at most eight.")
    effect_class: EffectClass = Field(
        description=(
            "push if any command publishes (git push, npm publish), else unknown if any "
            "program or command isn't in the table, else the widest of read_only, "
            "local_write and network."
        )
    )
    programs_withheld: bool = Field(
        description="Some program names are not shown: unlisted ones whose secrets weren't "
        "all known up front, or more than eight."
    )


class InboxItem(_InboxModel):
    """One thing waiting on a person.

    Text fields are untrusted, already redacted for known secrets, and must be
    rendered as escaped text. ``id`` names this exact pause or proposal
    revision: a new question or a revised proposal is a new item.
    """

    id: str
    kind: InboxItemKind
    attention_id: str | None = Field(
        default=None,
        description=(
            "Human-attention identity of an approval, question or recovery item, as "
            "pending-action reads, supervision events and the attention handoff name it."
        ),
    )
    session_id: str | None = None
    session_title: str | None = Field(
        default=None,
        description=(
            "The title of the session an approval, question or recovery item waits in, "
            "when it has one (its cayu:title metadata)."
        ),
    )
    agent_name: str | None = None
    created_at: datetime
    title: str
    detail: str | None = None
    tool_name: str | None = None
    arguments: None = Field(
        default=None, description="Proposed arguments remain quarantined before execution."
    )
    arguments_unavailable_reason: Literal["quarantined", "no_review_policy"] | None = Field(
        default=None,
        description=(
            "Why an approval or recovery item shows no arguments. no_review_policy: the "
            "agent configured no human review policy, so it shows no arguments for "
            "approvals; configure one such as ToolArgumentReview. quarantined: the "
            "inbox never lists them, and the agent's review policy decides what protected "
            "human review shows."
        ),
    )
    approval: InboxApproval | None = Field(
        default=None,
        description="An approval's tool effect and why it was asked; null for other kinds.",
    )
    review: InboxItemReview | None = Field(
        default=None,
        description=(
            "What the approval is about, from the caller's own human review. Only a list read "
            "with review_purpose has it, for a caller the review policy admits."
        ),
    )
    question: str | None = None
    options: list[str] = Field(default_factory=list)
    question_calls: list[InboxApprovalCall] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Every call of the step a waiting session's question is part of, in the model's "
            "order: answering lets the eligible ones run. The call that asks is one of them. "
            "Absent for other kinds, and when they can't be read: say so."
        ),
    )
    knowledge: InboxKnowledgeProposal | None = None
    notice: InboxNotice | None = None
    decisions: list[InboxDecision] = Field(
        description="What this item accepts; empty when it is settled elsewhere."
    )
    recovery: InboxRecovery | None = Field(
        default=None,
        description=(
            "What recovering this recovery item takes; null for other kinds and for a "
            "recovery item that can only be dismissed."
        ),
    )
    command_summary: InboxCommandSummary | None = Field(
        default=None,
        description=(
            "A recovery item's runner commands, without their arguments. Present on a "
            "single-item read (GET /api/inbox/{item_id}); null in the list, for other kinds "
            "and when the call recorded none."
        ),
    )
    execution_deadline: ExecutionDeadlineReport | None = Field(
        default=None,
        description=(
            "The paused session's execution deadline, for approvals and questions; null "
            "when it has none. Settling after it passes is refused unless waiting_counts "
            "is false."
        ),
    )


class InboxDecider(_InboxModel):
    """Who settled an item, as the Runtime recorded it."""

    subject: str
    tenant: str | None = None
    source: ResolutionActorSource | None = None


class InboxSettlementEvidence(_InboxModel):
    """The validated receipt a recovery settled on, as its session events record it."""

    receipt_id: str
    receipt_schema: str
    outcome: Literal["completed", "failed"]
    source: Literal["adapter", "reconciler", "operator"] = Field(
        description=(
            "Who vouched for the effect: the tool's reconciler looked it up, or a person "
            "attested to it (operator)."
        )
    )
    receipt_digest: str


class InboxSettlement(_InboxModel):
    """How an item was settled.

    ``decided_by`` is ``None`` when the Runtime has no record of the person: a
    knowledge proposal dropped or kept outside the inbox, or a request settled
    under open local access. ``evidence`` is set only on a recovery settled on a
    validated receipt, and ``answer`` only on a notice whose question was answered.
    """

    decision: InboxSettledDecision
    answer: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "The recorded answer to a notice's question: a person's text, to be shown as "
            "escaped text. Absent otherwise; a session keeps the answer to its own question."
        ),
    )
    reason: str | None = None
    decided_by: InboxDecider | None = None
    decided_at: datetime | None = None
    evidence: InboxSettlementEvidence | None = None


class InboxKnowledgeRevision(_InboxModel):
    """One kept-knowledge revision a waiting call rests on, and how it stands now."""

    entry_id: str
    revision: int = Field(ge=1)
    store_id: str | None = Field(
        default=None, description="The store it came from; null when its lookup named none."
    )
    shown_as: list[Literal["text", "preview", "listed"]]
    state: Literal["current", "replaced", "retired", "not_found", "store_unavailable"] = Field(
        description=(
            "current; replaced by a newer revision; retired (no longer active); not_found in "
            "its store under that store's scope here; store_unavailable: its store isn't "
            "here, or no store was named, so nothing about it could be read."
        )
    )
    current_revision: int | None = None
    flags: list[str] = Field(
        default_factory=list,
        description="Reason codes of the open flags on this revision, in its store or none.",
    )
    in_doubt: bool


class InboxKnowledgeReliance(_InboxModel):
    """What a waiting approval rests on: the record frozen when it started to wait, read
    against the knowledge as it stands now (``cayu.knowledge.reliance``)."""

    revisions: list[InboxKnowledgeRevision]
    in_doubt: bool = Field(
        description=(
            "A listed revision is flagged, replaced, retired, gone, or couldn't be read. "
            "It says nothing about what is withheld."
        )
    )
    complete: bool = Field(
        description=(
            "False when the list may be missing something, or a revision couldn't be read "
            "in full; incomplete_because says why. Show it as 'may be incomplete'."
        )
    )
    incomplete_because: list[str] = Field(default_factory=list)
    withheld: bool = Field(
        default=False,
        description=(
            "The call also rests on knowledge, or a listed revision has flags, that this "
            "caller may not see. The answer is then not complete and says nothing else "
            "about them."
        ),
    )
    digest: str = Field(
        description=(
            "Names all of the above. Send it as knowledge_seen when approving, and the "
            "approval is refused if this is no longer what the call rests on."
        )
    )


class InboxItemState(_InboxModel):
    """The current state of one item: the item while pending, its settlement after."""

    id: str
    kind: InboxItemKind
    status: InboxItemStatus
    session_id: str | None = None
    agent_name: str | None = None
    item: InboxItem | None = None
    settlement: InboxSettlement | None = None
    knowledge_relied_on: InboxKnowledgeReliance | None = Field(
        default=None,
        description=(
            "For a pending approval read on its own (never in the list): the kept knowledge "
            "the call rests on and how it stands now. Null for other items, and for a call "
            "whose environment has no knowledge store."
        ),
    )
    past_item: InboxItem | None = Field(
        default=None,
        description=(
            "For a notice read on its own that no longer waits: what it said and asked. It "
            "takes no decision. Null for other items, and when that wasn't kept."
        ),
    )
    previous_id: str | None = Field(
        default=None,
        description=(
            "For a notice read on its own: the item of the occurrence before it, when it was "
            "kept and the caller may see it."
        ),
    )

    @model_validator(mode="after")
    def validate_status_detail(self) -> InboxItemState:
        if (self.status == "pending") != (self.item is not None):
            raise ValueError("Only a pending inbox item carries the item.")
        if (self.status == "settled") != (self.settlement is not None):
            raise ValueError("Only a settled inbox item carries a settlement.")
        return self


class InboxIssue(_InboxModel):
    """Something the inbox could not list; review it in the Developer dashboard.

    A caller who sees the whole store gets the pending-action issues of sessions
    too large or invalid to list. A caller limited by tenant or access rule gets
    only ``inbox_truncated``, when other people's items fill its scan.
    """

    code: InboxIssueCode
    detail: str
    session_id: str | None = None
    agent_name: str | None = None


class InboxPage(_InboxModel):
    """One page of the inbox. Filtering can leave a page with fewer than ``limit`` items."""

    items: list[InboxItem]
    next_cursor: str | None
    has_more: bool
    issues: list[InboxIssue] = Field(default_factory=list)


class InboxCounts(_InboxModel):
    """Exact live-inbox totals, unavailable when access or source evidence is incomplete."""

    counts: dict[InboxItemKind, int] | None = None
    total_count: int | None = Field(default=None, ge=0)
    complete: bool = False
    unavailable_reason: Literal["access_limited", "source_incomplete"] | None = None

    @classmethod
    def unavailable(cls, reason: Literal["access_limited", "source_incomplete"]) -> InboxCounts:
        return cls(unavailable_reason=reason)


class InboxProfileAdoption(_InboxModel):
    """Settle an approval after the application's execution profile changed.

    A pending approval keeps the profile its run started with. After an upgrade
    that changed more than the Cayu version, the decision settles only when the
    application's ``ExecutionProfilePolicy`` adopts the current profile for this
    explicit request. The person settling is the requester. Without
    authentication, ``requested_by`` names them, and the request is otherwise
    recorded as ``unauthenticated-local-development``. Use a new
    ``idempotency_key`` for each adoption.
    """

    idempotency_key: str = Field(max_length=EXECUTION_PROFILE_ADOPTION_ID_MAX_CHARS)
    reason: str = Field(max_length=EXECUTION_PROFILE_ADOPTION_TEXT_MAX_CHARS)
    requested_by: str | None = Field(
        default=None, max_length=EXECUTION_PROFILE_ADOPTION_ID_MAX_CHARS
    )

    @field_validator("idempotency_key", "requested_by")
    @classmethod
    def validate_identity(cls, value: str | None, info) -> str | None:
        return None if value is None else require_durable_clean_nonblank(value, info.field_name)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return require_durable_nonblank(value, "reason")


class InboxSettleRequest(_InboxModel):
    """A person's decision on one inbox item.

    ``approve`` and ``deny`` settle an approval. Every decision accepts an optional
    durable ``reason``.
    ``approve`` can carry the changed ``arguments`` the tool runs with, or an
    ``approval_revision`` naming an edit the application stored itself.
    ``answer`` settles a question. ``recover`` settles a recovery item with the
    evidence its ``recovery`` names (``structured``, or ``outcome`` and ``message``)
    and a ``reason``, continuing its session; when its ``recovery.answer_required``
    it also takes the question's ``answer``. ``dismiss`` settles a recovery item by
    abandoning its session, or an approval or question whose session can't resume
    by closing that session, and requires a ``reason``. ``keep`` and ``drop``
    settle a knowledge proposal, and ``acknowledge`` a notice, or ``answer`` one that
    asks a question (with ``answer`` alone). An approval can
    carry ``profile_adoption`` to settle after an upgrade changed the
    application's execution profile.
    An approval can carry ``knowledge_seen``, the ``digest`` of the
    ``knowledge_relied_on`` its approver was shown, and is refused with
    ``knowledge_changed`` when the call no longer rests on that.
    ``review_reference`` is
    required when the application configures a human-review policy; read it from
    ``GET /api/sessions/{id}/human-review``.
    Task-linked approvals and questions require ordinary worker/handoff authority,
    or explicit ``task_continuation="claim"`` to acquire a new workerless handoff.
    Controlled claims never borrow an active worker's authority.
    """

    decision: InboxDecision
    reason: str | None = Field(default=None, max_length=INBOX_REASON_MAX_CHARS)
    arguments: dict[str, Any] | None = None
    approval_revision: ApprovalRevision | None = None
    answer: str | None = Field(default=None, max_length=INBOX_ANSWER_MAX_CHARS)
    structured: dict[str, Any] | None = None
    outcome: Literal["completed", "failed"] | None = None
    message: str | None = Field(default=None, max_length=INBOX_ANSWER_MAX_CHARS)
    review_reference: HumanReviewReference | None = None
    task_worker_id: str | None = None
    task_handoff_id: str | None = None
    task_continuation: Literal["claim"] | None = None
    profile_adoption: InboxProfileAdoption | None = None
    knowledge_seen: str | None = Field(default=None, pattern=KNOWLEDGE_SEEN_PATTERN)

    @field_validator("task_worker_id", "task_handoff_id")
    @classmethod
    def validate_task_authority(cls, value: str | None, info) -> str | None:
        return None if value is None else require_durable_clean_nonblank(value, info.field_name)

    @field_validator("reason", "answer", "message")
    @classmethod
    def validate_text(cls, value: str | None, info) -> str | None:
        return None if value is None else require_durable_nonblank(value, info.field_name)

    @field_validator("structured", mode="before")
    @classmethod
    def copy_structured(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if type(value) is not dict:
            raise ValueError("structured must be a JSON object.")
        canonical_bounded_durable_json_bytes(
            value,
            "structured",
            max_bytes=INBOX_STRUCTURED_MAX_BYTES,
            max_nodes=INBOX_STRUCTURED_MAX_BYTES // 8,
        )
        return copy_durable_json_object(value, "structured")

    @field_validator("arguments", mode="before")
    @classmethod
    def copy_arguments(cls, value: Any) -> dict[str, Any] | None:
        return copy_approved_tool_arguments(value)

    @model_validator(mode="after")
    def validate_decision_fields(self) -> InboxSettleRequest:
        if self.task_continuation is not None and (
            self.task_worker_id is not None
            or self.task_handoff_id is not None
            or self.decision in _SESSIONLESS_DECISIONS
        ):
            raise ValueError("Controlled continuation is only for decisions without worker IDs.")
        if self.task_handoff_id is not None and self.task_worker_id is None:
            raise ValueError("task_handoff_id requires task_worker_id.")
        if self.task_worker_id is not None and self.decision in _SESSIONLESS_DECISIONS:
            raise ValueError("Task continuation authority applies to approvals and questions.")
        if (self.arguments is not None or self.approval_revision is not None) and (
            self.decision != "approve"
        ):
            raise ValueError("arguments and approval_revision require decision=approve.")
        if self.profile_adoption is not None and self.decision not in {"approve", "deny"}:
            raise ValueError("profile_adoption applies to approvals.")
        if self.knowledge_seen is not None and self.decision != "approve":
            raise ValueError("knowledge_seen requires decision=approve.")
        if self.decision == "answer" and self.answer is None:
            raise ValueError("answer is required for decision=answer.")
        if self.answer is not None and self.decision not in {"answer", "recover"}:
            raise ValueError("answer applies to decision=answer and decision=recover.")
        if self.decision in _REASONED_DECISIONS and self.reason is None:
            raise ValueError(f"reason is required for decision={self.decision}.")
        if self.decision != "recover" and any(
            value is not None for value in (self.structured, self.outcome, self.message)
        ):
            raise ValueError("structured, outcome and message apply to decision=recover.")
        if (self.outcome is None) != (self.message is None):
            raise ValueError("outcome and message go together.")
        if (
            self.outcome == "failed"
            and self.structured is not None
            and any(
                self.structured.get(key, False) is not False for key in _UNSETTLED_FAILURE_CONTROLS
            )
        ):
            raise ValueError(
                "A recovered failure settles the call, so structured can't set "
                "outcome_unknown or manual_reconciliation_required."
            )
        if self.decision == "recover" and self.task_continuation is not None:
            raise ValueError("Controlled continuation applies to approvals and questions.")
        if self.review_reference is not None and self.decision in _SESSIONLESS_DECISIONS:
            raise ValueError("review_reference applies to approvals and questions.")
        if self.review_reference is not None and self.arguments is not None:
            # The review binds the proposal it showed; changed arguments would run
            # content the review never covered.
            raise ValueError("A human-reviewed approval cannot change the arguments.")
        return self


class InboxSettleResponse(_InboxModel):
    """The settled item. ``replayed`` is true when this exact decision was already recorded."""

    replayed: bool
    item: InboxItemState


class InboxAskRequest(_InboxModel):
    """A person's question about an approval or question an agent is waiting on."""

    question: str = Field(description="What to ask the agent.")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("`question` must not be blank.")
        return value


class InboxAskMessage(_InboxModel):
    """One message of the conversation; ``text`` is untrusted and redacted for known secrets."""

    sender: Literal["person", "agent"]
    text: str


class InboxAskConversation(_InboxModel):
    """What one person asked about an item, and what the agent answered.

    ``answering`` is true while an answer is on its way: read the conversation again for it.
    ``failed`` is true when the last question ended without one; asking again continues.
    ``session_id`` is the session that holds the conversation, ``None`` before the first
    question.
    """

    item_id: str
    session_id: str | None = None
    messages: list[InboxAskMessage] = Field(default_factory=list)
    answering: bool = False
    failed: bool = False


class InboxConflict(_InboxModel):
    """Why a settle was refused, with the item's current state when it is known."""

    code: InboxConflictCode
    message: str
    item: InboxItemState | None = None


class InboxConflictResponse(_InboxModel):
    """The 409 body of a refused settle."""

    detail: InboxConflict


class InboxItemScope(_InboxModel):
    """What an inbox access rule decides on: which item, from which agent and session.

    ``origin_tenant`` is the tenant the item's session was started under, when it
    recorded one, so a rule can keep each tenant to its own sessions. A
    knowledge proposal belongs to no session and carries ``knowledge`` instead, and
    a notice carries ``notice``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: InboxItemKind
    agent_name: str | None = None
    session_id: str | None = None
    attention_id: str | None = None
    origin_tenant: str | None = None
    knowledge: InboxKnowledgeEntry | None = None
    notice: InboxNotice | None = None


#: Decides whether an authenticated caller may see and settle one item. Return
#: ``True`` to allow; anything else hides the item from the caller on every route.
InboxAccess = Callable[[AuthContext, InboxItemScope], Awaitable[bool]]


def resource_access_rule(app: Any) -> InboxAccess:
    """The scoped inbox's rule as an ``InboxAccess``, for ``/api``.

    A caller may see and settle an approval or question when it may continue the
    item's session under ``app.resource_access_policy``, as
    ``(await app.access(subject)).inbox`` lists them; knowledge proposals, notices and
    recovery items are hidden from every caller it limits. Called as
    ``resource_access_rule(app)``, it is a ``[tool.cayu.serve] inbox_access``
    target: ``"cayu.server.inbox:resource_access_rule"``.
    """

    from cayu.server.scoped_inbox import resource_access_rule as build

    return build(app)


__all__ = [
    "INBOX_DECISIONS",
    "InboxAccess",
    "InboxAskConversation",
    "InboxAskMessage",
    "InboxAskRequest",
    "InboxConflict",
    "InboxConflictCode",
    "InboxConflictResponse",
    "InboxDecider",
    "InboxDecision",
    "InboxIssue",
    "InboxItem",
    "InboxItemKind",
    "InboxItemScope",
    "InboxItemState",
    "InboxKnowledgeEarlierDrop",
    "InboxKnowledgeEntry",
    "InboxKnowledgeProposal",
    "InboxNotice",
    "InboxPage",
    "InboxProfileAdoption",
    "InboxSettleRequest",
    "InboxSettleResponse",
    "InboxSettledDecision",
    "InboxSettlement",
    "InboxSettlementEvidence",
    "resource_access_rule",
]
