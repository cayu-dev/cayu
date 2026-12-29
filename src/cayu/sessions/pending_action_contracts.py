"""Bounded pending-action queries, discovery records and result limits."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    computed_field,
    field_validator,
    model_validator,
)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    copy_durable_json_object,
    json_utf8_size_within_limit,
)
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu._validation import require_durable_nonblank as require_nonblank
from cayu.approvals.tools import ApprovalContext, ToolApprovalDecision, ToolPolicyEvidence
from cayu.sessions import records as session_record_rules
from cayu.sessions.records import (
    EventRecord,
    PendingActionKind,
    PendingActionSession,
    SessionStatus,
)


class PendingActionIssueCode(StrEnum):
    """Why one pending-action candidate could not be projected safely."""

    SOURCE_TOO_LARGE = "source_too_large"
    SOURCE_TOO_COMPLEX = "source_too_complex"
    SOURCE_INVALID = "source_invalid"


DEFAULT_PENDING_ACTION_RESULT_MAX_BYTES = 2 * 1024 * 1024
MAX_PENDING_ACTION_RESULT_BYTES = 16 * 1024 * 1024
# What reading one session may take. Its checkpoint and events each hold a pending
# call's arguments, several copies in all, while the action read from them holds none.
# Stores keep no projection of an event larger than this.
MAX_PENDING_ACTION_SOURCE_BYTES = MAX_PENDING_ACTION_RESULT_BYTES
# A model/runtime should never produce hundreds of calls in one tool round. This
# cap is also a storage-safety boundary: SQL stores inspect the count before
# expanding checkpoint call identifiers into rows.
MAX_PENDING_ACTION_TOOL_CALLS = 256
# A normal call contributes one start and one terminal event. Keep enough room
# for repeated crashes and explicit reconciliation while bounding corrupted or
# adversarial evidence independently for every call in the pending round.
MAX_PENDING_ACTION_LEDGER_EVENTS_PER_CALL = 16


class PendingActionResultTooLarge(RuntimeError):
    """A pending-action page exceeded its caller-selected serialized byte ceiling."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        super().__init__(
            f"Pending-action response exceeds the {max_bytes}-byte result limit. "
            "Request a smaller page or inspect the session directly."
        )


class PendingActionPageBudget:
    """How much source data one page of a pending-action query reads.

    Sessions share ``max_result_bytes``. One whose source alone exceeds that is read
    as a page of its own, up to ``MAX_PENDING_ACTION_SOURCE_BYTES``, so that long
    arguments never hide what a session waits for.
    """

    def __init__(self, max_result_bytes: int) -> None:
        self._shared = max_result_bytes
        self.max_source_bytes = MAX_PENDING_ACTION_SOURCE_BYTES
        self._read = 0

    @property
    def spent(self) -> bool:
        """Whether the page holds one session that takes all of it."""
        return self._read > self._shared

    def fits(self, source_bytes: int, *, first: bool) -> bool:
        """Whether a session with at least this much source may be on the page.

        ``first``: nothing is on the page yet, not even an issue.
        """
        return first or self._read + source_bytes <= self._shared

    def admits(self, source_bytes: int, *, first: bool) -> bool:
        """Count one session's source, or say it waits for the next page."""
        if not self.fits(source_bytes, first=first):
            return False
        self._read += source_bytes
        return True


PENDING_ACTION_EVENT_TYPE_VALUES = frozenset(
    {
        "tool.call.approval_requested",
        "session.awaiting_user_input",
        "session.interrupted",
        "session.delegated_action.updated",
        "session.resumed",
        "session.completed",
        "session.failed",
        "tool.call.started",
        "tool.call.completed",
        "tool.call.failed",
        "tool.call.blocked",
        "tool.call.approval_denied",
    }
)


PENDING_ACTION_BARRIER_EVENT_TYPE_VALUES = frozenset(
    {"session.resumed", "session.completed", "session.failed"}
)


class PendingActionQuery(BaseModel):
    """Bounded query for durable control-plane actions blocking a session."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    session_id: str | None = None
    statuses: frozenset[SessionStatus] = frozenset(
        {
            SessionStatus.INTERRUPTED,
            SessionStatus.FAILED,
            SessionStatus.COMPLETED,
        }
    )
    kind: PendingActionKind | None = None
    agent_name: str | None = None
    environment_name: str | None = None
    # Leave out fork controllers' overlay forks: their gates wait for the
    # controller that owns the fork, never for a person (the inbox sets this).
    exclude_controller_forks: StrictBool = False
    q: str | None = None
    cursor: str | None = None
    limit: StrictInt = Field(default=50, ge=1, le=200)
    # Bounds the result, and the source data a page reads for several sessions
    # together (``PendingActionPageBudget``).
    max_result_bytes: StrictInt = Field(
        default=DEFAULT_PENDING_ACTION_RESULT_MAX_BYTES,
        ge=1024,
        le=MAX_PENDING_ACTION_RESULT_BYTES,
    )

    @field_validator("statuses", mode="before")
    @classmethod
    def validate_statuses(cls, value: object) -> frozenset[SessionStatus]:
        if not isinstance(value, (set, frozenset, list, tuple)):
            raise TypeError("statuses must be a collection of SessionStatus values.")
        statuses = frozenset(
            status if isinstance(status, SessionStatus) else SessionStatus(status)
            for status in value
        )
        if not statuses:
            raise ValueError("statuses must not be empty.")
        return statuses

    @field_validator(
        "session_id",
        "agent_name",
        "environment_name",
        "q",
        "cursor",
    )
    @classmethod
    def validate_optional_strings(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_clean_nonblank(value, info.field_name)


class DelegatedActionReference(BaseModel):
    """Bounded discovery of a child-owned action; not resolution authority."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    child_session_id: StrictStr
    action_kind: Literal["tool_approval", "user_input", "wake", "delegated_action"]
    action_id: StrictStr
    status: Literal["waiting_on_child_action"] = "waiting_on_child_action"

    @field_validator("child_session_id", "action_id")
    @classmethod
    def bounded_identity(cls, value: str, info) -> str:
        value = session_record_rules._require_bounded_session_id(value, info.field_name)
        if info.field_name == "action_id" and len(value.encode("utf-8")) > 256:
            raise ValueError("Delegated action identity exceeds its byte bound.")
        return value


def human_attention_id(
    *,
    session_id: str,
    session_instance_id: str,
    kind: PendingActionKind,
    discriminator: str,
    tool_call_id: str | None,
) -> str:
    """Stable human-attention identity of one exact pending action incarnation.

    Pending-action reads and supervision queries share this rule so a settled
    supervision event names the same attention request a notifier tracked.
    """
    identity = [
        session_id,
        session_instance_id,
        kind.value,
        discriminator,
        tool_call_id if kind is PendingActionKind.MANUAL_RECOVERY else None,
    ]
    return (
        "attention_"
        + hashlib.sha256(
            json.dumps(identity, ensure_ascii=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


_SOURCE_LINKAGE_FIELDS = ("approval_id", "input_id", "tool_round_id", "tool_call_id")


class _PendingActionSourceLinkage(BaseModel):
    """Private, read-local proof of one schema-owned event field."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    session_id: StrictStr
    session_instance_id: StrictStr
    sequence: StrictInt = Field(ge=1, le=MAX_DURABLE_JSON_INTEGER)
    value: StrictStr = Field(repr=False)

    @field_validator("session_id", "session_instance_id", "value")
    @classmethod
    def nonblank(cls, value: str, info) -> str:
        return require_nonblank(value, info.field_name)

    def matches(self, session: PendingActionSession, value: object) -> bool:
        """Recheck copied or mutated private references before public alias preparation."""
        return (
            type(self.sequence) is int
            and 1 <= self.sequence <= MAX_DURABLE_JSON_INTEGER
            and type(self.value) is str
            and type(value) is str
            and self.value == value
            and type(self.session_id) is str
            and self.session_id == session.id
            and type(self.session_instance_id) is str
            and self.session_instance_id == session.instance_id
        )


class PendingApprovalRun(BaseModel):
    """A run an approved call will make in another place (``Tool.planned_runs``)."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_name: str
    place: str
    needs_approval: bool
    reason: str | None = None


class PendingActionDecision(BaseModel):
    """A stored decision whose call hasn't run: its process was lost or is at work."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    decision: ToolApprovalDecision
    #: The subject of who decided; ``None`` when nobody was named.
    decided_by: str | None = None
    decided_at: datetime | None = None

    @field_validator("decided_at")
    @classmethod
    def validate_decided_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("decided_at must be timezone-aware.")
        return value.astimezone(UTC)


class PendingApprovalCall(BaseModel):
    """One of the calls a decision on an approval or a question settles, as people see it."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    tool_name: str | None
    on_grant: Literal["eligible", "denied", "withheld"]
    reason: str | None = None
    planned_runs: tuple[PendingApprovalRun, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )


class PendingActionRecord(BaseModel):
    """One current action derived from a session checkpoint and its source event."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    id: str
    kind: PendingActionKind
    session: PendingActionSession
    event: EventRecord
    title: str
    detail: str | None = None
    tool_name: str | None = None
    approval_id: str | None = None
    input_id: str | None = None
    round_id: str | None = None
    tool_call_id: str | None = None
    source_linkage: dict[str, _PendingActionSourceLinkage] = Field(
        default_factory=dict, exclude=True, repr=False
    )
    policy_evidence: ToolPolicyEvidence | None = None
    question: str | None = None
    options: list[str] = Field(default_factory=list)
    # None for a waiting tool call: ``CayuApp.inspect_human_review`` shows its arguments, as far
    # as the app's human review policy selects them.
    arguments: dict[str, Any] | None = None
    delegated_action: DelegatedActionReference | None = None
    # A WAKE action's sleeping call: ``wake_id`` names it for
    # ``session_wake_attempts`` and ``deliver_session_wake``, and ``wake_at`` is
    # when the session continues on its own. No person acts on it.
    wake_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    wake_at: datetime | None = Field(default=None, exclude_if=lambda value: value is None)
    # A tool approval's effect and why it was asked (``ApprovalContext``).
    approval_context: ApprovalContext | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # A tool approval that a person has decided already. Nobody is asked again: a process
    # finishes it, or ``CayuApp.finish_tool_approval`` says why it can't be finished.
    decision: PendingActionDecision | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    # Every call a decision on this approval settles; None when they can't be read. The
    # inbox shows them, so serialized reads stay as they are.
    approval_calls: tuple[PendingApprovalCall, ...] | None = Field(
        default=None, exclude=True, repr=False
    )
    # The same for a question: every call that goes on when it is answered.
    question_calls: tuple[PendingApprovalCall, ...] | None = Field(
        default=None, exclude=True, repr=False
    )

    @model_validator(mode="before")
    @classmethod
    def ignore_cached_attention_identity(cls, value: Any) -> Any:
        # A serialized read projection can be reconstructed normally. Recompute
        # this read-only field from canonical identities, never from a cached ID.
        if isinstance(value, dict) and "attention_id" in value:
            return {key: item for key, item in value.items() if key != "attention_id"}
        return value

    @computed_field
    @property
    def attention_id(self) -> str | None:
        """Stable notification identity; never execution or resolution authority.

        Delegated rows are navigation only. Query the child-owned action.
        Legacy/custom projections without an incarnation remain unavailable.
        """
        if self.session.instance_id is None or self.kind in {
            PendingActionKind.DELEGATED_ACTION,
            PendingActionKind.WAKE,
        }:
            return None
        if self.kind is PendingActionKind.USER_INPUT:
            discriminator = self.input_id
        elif self.kind is PendingActionKind.TOOL_APPROVAL:
            discriminator = self.approval_id
        else:
            discriminator = self.round_id or self.id
        if discriminator is None:
            return None
        return human_attention_id(
            session_id=self.session.id,
            session_instance_id=self.session.instance_id,
            kind=self.kind,
            discriminator=discriminator,
            tool_call_id=self.tool_call_id,
        )

    @model_validator(mode="after")
    def delegated_action_is_discovery_only(self) -> Self:
        if (self.kind is PendingActionKind.DELEGATED_ACTION) != (self.delegated_action is not None):
            raise ValueError("Delegated pending actions require exactly one child reference.")
        if self.delegated_action is not None and (
            self.approval_id is not None
            or self.input_id is not None
            or self.question is not None
            or self.arguments is not None
            or self.options
        ):
            raise ValueError("Delegated pending actions cannot duplicate child action content.")
        return self

    @field_validator("id", "title")
    @classmethod
    def validate_required_strings(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator(
        "detail",
        "tool_name",
        "approval_id",
        "input_id",
        "round_id",
        "tool_call_id",
        "question",
    )
    @classmethod
    def validate_optional_strings(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return require_nonblank(value, info.field_name)

    @field_validator("session")
    @classmethod
    def copy_session(cls, value: PendingActionSession) -> PendingActionSession:
        return value.model_copy(deep=True)

    @field_validator("event")
    @classmethod
    def copy_event_record(cls, value: EventRecord) -> EventRecord:
        return value.model_copy(deep=True)

    @field_validator("source_linkage", mode="before")
    @classmethod
    def copy_source_linkage(cls, value: Any) -> dict[str, _PendingActionSourceLinkage]:
        if value is None:
            return {}
        if type(value) is not dict:
            raise TypeError(
                "source_linkage must be a mapping of event fields to private source references."
            )
        if not set(value) <= set(_SOURCE_LINKAGE_FIELDS):
            raise ValueError("source_linkage contains an unsupported event field.")
        if any(type(reference) is not _PendingActionSourceLinkage for reference in value.values()):
            raise TypeError("source_linkage requires private source references.")
        copied: dict[str, _PendingActionSourceLinkage] = {}
        for field, reference in value.items():
            # A typed reference can still be altered by model_copy(update=...).
            # Validate scalar fields before copying any caller-owned object.
            if type(reference.sequence) is not int or any(
                type(item) is not str
                for item in (reference.session_id, reference.session_instance_id, reference.value)
            ):
                raise TypeError("source_linkage contains an invalid private source reference.")
            copied[field] = _PendingActionSourceLinkage(
                session_id=reference.session_id,
                session_instance_id=reference.session_instance_id,
                sequence=reference.sequence,
                value=reference.value,
            )
        return copied

    @field_validator("options", mode="before")
    @classmethod
    def copy_options(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if type(value) is not list:
            raise TypeError("options must be a list of strings.")
        return [require_nonblank(item, "options") for item in value]

    @field_validator("arguments", mode="before")
    @classmethod
    def copy_arguments(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        return copy_durable_json_object(value, "arguments")


class PendingActionIssue(BaseModel):
    """Bounded visibility for a candidate that could not be materialized."""

    model_config = ConfigDict(extra="forbid")

    code: PendingActionIssueCode
    session_id: str
    agent_name: str
    status: SessionStatus
    updated_at: datetime
    detail: str

    @field_validator("session_id", "agent_name", "detail")
    @classmethod
    def validate_required_strings(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("updated_at")
    @classmethod
    def normalize_updated_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("updated_at must be timezone-aware.")
        return value.astimezone(UTC)

    @classmethod
    def source_too_large(
        cls,
        session: PendingActionSession,
        *,
        max_bytes: int,
    ) -> PendingActionIssue:
        return cls(
            code=PendingActionIssueCode.SOURCE_TOO_LARGE,
            session_id=session.id,
            agent_name=session.agent_name,
            status=session.status,
            updated_at=session.updated_at,
            detail=(
                "Pending-action source data for this session exceeds the "
                f"{max_bytes}-byte inspection limit. Open the session directly "
                "to inspect or resolve it."
            ),
        )

    @classmethod
    def result_too_large(cls, action: PendingActionRecord, *, max_bytes: int) -> PendingActionIssue:
        return cls(
            code=PendingActionIssueCode.SOURCE_TOO_LARGE,
            session_id=action.session.id,
            agent_name=action.session.agent_name,
            status=action.session.status,
            updated_at=action.session.updated_at,
            detail=(
                "The pending action of this session exceeds the "
                f"{max_bytes}-byte result limit. Open the session directly "
                "to inspect or resolve it."
            ),
        )

    @classmethod
    def source_too_complex(
        cls,
        session: PendingActionSession,
        *,
        max_tool_calls: int,
    ) -> PendingActionIssue:
        return cls(
            code=PendingActionIssueCode.SOURCE_TOO_COMPLEX,
            session_id=session.id,
            agent_name=session.agent_name,
            status=session.status,
            updated_at=session.updated_at,
            detail=(
                "Pending tool-round state for this session exceeds the "
                f"{max_tool_calls}-call inspection limit. Open the session directly "
                "to inspect or resolve it."
            ),
        )

    @classmethod
    def ledger_too_complex(
        cls,
        session: PendingActionSession,
        *,
        max_events_per_call: int,
    ) -> PendingActionIssue:
        return cls(
            code=PendingActionIssueCode.SOURCE_TOO_COMPLEX,
            session_id=session.id,
            agent_name=session.agent_name,
            status=session.status,
            updated_at=session.updated_at,
            detail=(
                "Pending tool-round evidence for this session exceeds the "
                f"{max_events_per_call}-event per-call inspection limit. "
                "Open the session directly to inspect or resolve it."
            ),
        )

    @classmethod
    def source_invalid(cls, session: PendingActionSession) -> PendingActionIssue:
        return cls(
            code=PendingActionIssueCode.SOURCE_INVALID,
            session_id=session.id,
            agent_name=session.agent_name,
            status=session.status,
            updated_at=session.updated_at,
            detail=(
                "Pending-action state for this session is incomplete or inconsistent. "
                "Inspect the session directly before attempting to resume it."
            ),
        )


class PendingActionListResult(BaseModel):
    """One stable page of pending actions and its candidate continuation cursor."""

    model_config = ConfigDict(extra="forbid")

    actions: list[PendingActionRecord] = Field(default_factory=list)
    issues: list[PendingActionIssue] = Field(default_factory=list)
    next_cursor: str | None = None
    has_more: StrictBool = False
    total_count: StrictInt | None = Field(default=None, ge=0, le=MAX_DURABLE_JSON_INTEGER)
    inspected_candidate_count: StrictInt = Field(default=0, ge=0, le=MAX_DURABLE_JSON_INTEGER)


# ``attention_id`` is computed, so the size counter, which walks stored fields, misses it.
_ATTENTION_ID_JSON_BYTES = len(f',"attention_id":"attention_{hashlib.sha256().hexdigest()}"')


def _result_fits(result: PendingActionListResult, max_bytes: int) -> bool:
    remaining = max_bytes - _ATTENTION_ID_JSON_BYTES * len(result.actions)
    return remaining >= 0 and json_utf8_size_within_limit(result, remaining)


def enforce_pending_action_result_size(
    result: PendingActionListResult,
    *,
    max_bytes: int,
) -> PendingActionListResult:
    """Return ``result`` or fail before an oversized API body is serialized.

    A page that is one action too large to return names its session in an issue
    instead, so the sessions behind it stay reachable.
    """
    if _result_fits(result, max_bytes):
        return result
    if len(result.actions) == 1 and not result.issues:
        issue = PendingActionIssue.result_too_large(result.actions[0], max_bytes=max_bytes)
        result = result.model_copy(update={"actions": [], "issues": [issue]})
    if not _result_fits(result, max_bytes):
        raise PendingActionResultTooLarge(max_bytes)
    return result
