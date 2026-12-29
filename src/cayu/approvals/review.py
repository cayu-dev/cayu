"""Explicit disclosure to humans, separate from public execution projections.

Policies run inside the trusted application boundary. They must be deterministic,
side-effect free, and independently authorize the recipient's session/tenant scope.
Neither authentication nor a known-secret scan proves that private text is safe.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import html
import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cayu.vaults import SecretRedactor

if TYPE_CHECKING:
    from cayu.runtime.public_authority import PublicAuthorityAliasKeyring

_BINDING_KEY_CONTEXT = b"cayu:human-review-binding-key:v1\x00"
_REVIEW_KEY_CONTEXT = b"cayu:human-review-key:v1\x00"

#: The environment variable an app without an alias keyring takes its review key from:
#: the unpadded base64url encoding of at least 32 private random bytes.
HUMAN_REVIEW_KEY_ENV = "CAYU_HUMAN_REVIEW_KEY"
_REVIEW_KEY_MIN_BYTES = 32
_REVIEW_KEY_MAX_BYTES = 512
_REVIEW_KEY_PATTERN = re.compile(r"[A-Za-z0-9_-]+")

# Label and summary limits apply to the HTML-escaped display text. A list of many
# reviews carries one summary each, so a summary stays short; a field's text has no
# limit of its own.
_FIELD_LABEL_MAX_CHARS = 128
_SUMMARY_TEXT_MAX_CHARS = 4096
# A long field is read on its own, outside the view, up to this many UTF-8 bytes.
_LONG_FIELD_MAX_BYTES = 1024 * 1024
# The selected fields together, as UTF-8 JSON before escaping: what a person can read
# whole one value at a time, they can read in one view.
_FIELDS_MAX_BYTES = _LONG_FIELD_MAX_BYTES
_LONG_FIELD_KEY_PATTERN = r"^[A-Za-z0-9._:-]{1,64}$"


class _ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class HumanReviewContext(_ReviewModel):
    """Verified recipient supplied by trusted SDK code or server authentication."""

    recipient: str = Field(min_length=1, max_length=512)
    tenant: str | None = Field(default=None, min_length=1, max_length=512)
    purpose: str = Field(min_length=1, max_length=128)


class HumanReviewReference(_ReviewModel):
    """Opaque content binding; conveys no authority to execute or resolve."""

    context: HumanReviewContext
    policy_version: str = Field(min_length=1, max_length=128)
    content_tag: str = Field(pattern=r"^[0-9a-f]{64}$", repr=False)


class HumanReviewField(_ReviewModel):
    """Untrusted plain text selected by the application policy."""

    label: str = Field(min_length=1, max_length=_FIELD_LABEL_MAX_CHARS)
    text: str = Field(min_length=1, repr=False)


class HumanReviewLongField(_ReviewModel):
    """A selected value the view shows only in part; read it whole by its ``key``.

    The policy names it in ``HumanReviewDisclosure.long_fields`` and returns its
    complete text from ``HumanReviewPolicy.project_long_field``.
    """

    key: str = Field(pattern=_LONG_FIELD_KEY_PATTERN)
    label: str = Field(min_length=1, max_length=_FIELD_LABEL_MAX_CHARS)
    characters: int = Field(ge=0)


class HumanReviewDisclosure(_ReviewModel):
    status: Literal["permitted", "redacted", "unavailable"]
    fields: tuple[HumanReviewField, ...] = Field(default=(), max_length=32, repr=False)
    long_fields: tuple[HumanReviewLongField, ...] = Field(default=(), max_length=32, repr=False)
    summary: HumanReviewField | None = Field(
        default=None,
        repr=False,
        description=(
            "One line saying what the interaction is about, for a list of many. Select it as "
            "narrowly as the fields: a list shows it without the rest of the review."
        ),
    )
    sensitive_content: Literal["reject_unknown_scope", "application_attested"] = (
        "reject_unknown_scope"
    )

    @model_validator(mode="after")
    def bound_escaped_fields(self) -> HumanReviewDisclosure:
        # The view returns escaped text under the same bounds, so admit only labels and a
        # summary that still fit after escaping instead of failing the view later.
        summary = () if self.summary is None else (self.summary,)
        if any(
            len(html.escape(item.label)) > _FIELD_LABEL_MAX_CHARS
            for item in (*self.fields, *summary, *self.long_fields)
        ) or any(len(html.escape(item.text)) > _SUMMARY_TEXT_MAX_CHARS for item in summary):
            raise ValueError("Human-review field exceeds its size limit after HTML escaping.")
        if len({item.key for item in self.long_fields}) != len(self.long_fields):
            raise ValueError("Human-review long field keys must be unique.")
        if self.summary is not None and len(self.summary.text.splitlines()) != 1:
            raise ValueError("A human-review summary is one line.")
        return self


class HumanReviewPlannedRun(_ReviewModel):
    """A run the call's tool will make in another place if the call is approved."""

    tool_name: str = Field(max_length=512)
    place: str = Field(max_length=512)


class HumanReviewCall(_ReviewModel):
    tool_call_id: str = Field(max_length=512)
    tool_name: str = Field(max_length=512)
    on_grant: Literal["eligible", "denied", "withheld", "refused", "unchecked"]
    planned_runs: tuple[HumanReviewPlannedRun, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )


@dataclass(frozen=True)
class HumanReviewSource:
    """Private policy input. Never log, serialize, or expose this object to a client."""

    kind: Literal["user_input", "tool_approval"]
    interaction_id: str
    tool_round_id: str
    tool_call_id: str
    secret_resolution_scope: Literal["static", "dynamic", "unknown"]
    calls: tuple[HumanReviewCall, ...]
    arguments_by_call: Mapping[str, Mapping[str, Any]] = field(repr=False)
    #: The arguments of each call's ``planned_runs``, in their order. Empty when ``decided``:
    #: they are kept only while the approval waits.
    planned_arguments_by_call: Mapping[str, tuple[Mapping[str, Any], ...]] = field(
        default_factory=dict, repr=False
    )
    question: str | None = field(default=None, repr=False)
    options: tuple[str, ...] = field(default=(), repr=False)
    expires_at: datetime | None = None
    executable: bool = True
    # Read back after the decision (``CayuApp.inspect_decided_approval``).
    decided: bool = False


class HumanReviewView(_ReviewModel):
    """Protected response. All display fields are HTML-escaped untrusted text.

    This response has no generic event, trace, transcript or export contract.
    """

    status: Literal["permitted", "redacted", "unavailable"]
    guidance: Literal[
        "Review all calls before deciding.",
        "Review content is withheld; contact the application owner or deny the action.",
        "No current review is available; refresh pending interactions.",
        "This recovery gate cannot authorize execution; use explicit blocked recovery.",
    ]
    session_id: str
    interaction_id: str | None = None
    tool_round_id: str | None = None
    tool_call_id: str | None = None
    kind: Literal["user_input", "tool_approval"] | None = None
    calls: tuple[HumanReviewCall, ...] = ()
    fields: tuple[HumanReviewField, ...] = Field(default=(), repr=False)
    long_fields: tuple[HumanReviewLongField, ...] = Field(
        default=(),
        repr=False,
        description=(
            "Values the fields show only in part. Read one whole from "
            "POST /api/sessions/{session_id}/human-review/long-field with this view's "
            "reference and the field's key."
        ),
    )
    summary: HumanReviewField | None = Field(
        default=None,
        repr=False,
        description="The one line the policy chose to stand for this review in a list.",
    )
    reference: HumanReviewReference | None = Field(default=None, repr=False)
    display_format: Literal["html_escaped_text"] = "html_escaped_text"


DecidedApprovalUnavailable = Literal[
    "session_not_found",
    "approval_not_found",
    "still_open",
    "arguments_not_stored",
    "withheld_by_policy",
]


class DecidedApprovalView(_ReviewModel):
    """What a tool approval that is no longer open was about. Protected like ``HumanReviewView``.

    ``fields`` and ``summary`` show the arguments as they were **proposed**, not what ran:
    ``changed_by_approver`` says that a person approved the call with other arguments.
    A call's ``planned_runs`` have their tool and place, since a run's arguments are kept only
    while the approval waits. They are left out unless ``status`` is ``permitted``.
    Nothing can be decided from this view, so it has no reference.

    ``decision`` is what was decided, from the moment it is stored. It doesn't say what
    became of the call: an approved one may never have run, for example because the session
    was closed or stopped first. It is ``None`` when the session has no record of a
    decision, because it ended before there was one, or before a stored one was carried out.

    ``reason`` says why nothing is shown:

    - ``session_not_found``: the session was deleted, or never existed.
    - ``approval_not_found``: the session has no record of this approval, or no longer has it.
    - ``still_open``: use ``CayuApp.inspect_human_review``.
    - ``arguments_not_stored``: the approval is known, but its proposed arguments are gone.
    - ``withheld_by_policy``: today's policy doesn't show them, or can't for safety.
    """

    status: Literal["permitted", "redacted", "unavailable"]
    reason: DecidedApprovalUnavailable | None = None
    session_id: str
    approval_id: str
    decision: Literal["approved", "denied", "expired"] | None = None
    changed_by_approver: bool | None = None
    calls: tuple[HumanReviewCall, ...] = ()
    fields: tuple[HumanReviewField, ...] = Field(default=(), repr=False)
    summary: HumanReviewField | None = Field(default=None, repr=False)
    display_format: Literal["html_escaped_text"] = "html_escaped_text"


class HumanReviewLongFieldView(_ReviewModel):
    """Protected response: one long field's complete HTML-escaped text.

    Like ``HumanReviewView`` it has no event, trace, transcript or export contract.
    """

    status: Literal["permitted", "redacted", "unavailable"]
    session_id: str
    key: str
    label: str | None = None
    text: str | None = Field(default=None, repr=False)
    characters: int | None = None
    display_format: Literal["html_escaped_text"] = "html_escaped_text"


class HumanReviewPolicy(ABC):
    """Application-owned authorization and narrow display projection.

    ``version`` must change whenever authorization, projection or sensitivity rules
    change. ``binding_key`` must contain at least 32 private random bytes, be stable
    across workers/restarts, and never enter session storage. Losing it invalidates
    outstanding views; ``derive_human_review_binding_key`` derives one from the
    app's public authority alias keyring, and an app without one derives it from
    ``CAYU_HUMAN_REVIEW_KEY``. Projection must select only explicitly permitted fields.
    For dynamic/unknown secret scopes it must independently attest the selected
    output (e.g. validate against an application-owned vocabulary); redaction of
    currently known secrets is insufficient. Never attest arbitrary argument dumps.
    """

    @property
    @abstractmethod
    def version(self) -> str: ...

    @property
    @abstractmethod
    def binding_key(self) -> bytes: ...

    @abstractmethod
    def authorize(
        self,
        context: HumanReviewContext,
        *,
        session_id: str,
        session_metadata: Mapping[str, Any],
        action: Literal["inspect", "decide"],
    ) -> bool:
        """Deny by default; enforce session, tenant, recipient and purpose together."""
        ...

    @abstractmethod
    def project(
        self, context: HumanReviewContext, source: HumanReviewSource
    ) -> HumanReviewDisclosure: ...

    def _project_with_redactor(
        self, context: HumanReviewContext, source: HumanReviewSource, redactor: SecretRedactor
    ) -> HumanReviewDisclosure:
        """Projection boundary for policies that transform text before disclosure."""
        return self.project(context, source)

    def project_long_field(
        self, context: HumanReviewContext, source: HumanReviewSource, key: str
    ) -> str | None:
        """The complete text of a long field ``project`` listed, or None.

        Return only the value that field shows in part. Cayu reads it only for a
        current, permitted view that lists ``key``, under the same secret scope
        and sensitive-content rules, and checks it for known secrets whole.
        """
        return None

    def _bind_application_keyring(
        self,
        keyring: PublicAuthorityAliasKeyring | None,
        *,
        review_key: bytes | None = None,
    ) -> None:
        """``CayuApp`` calls this once with its alias keyring and the ``CAYU_HUMAN_REVIEW_KEY``
        it read, so a policy can derive its key (``_application_binding_key``)."""
        return None

    def audit(self, *, action: Literal["inspect", "decide"], status: str) -> None:
        """Optional bounded access audit. No model text, arguments or private identities."""
        return None

    @property
    def dashboard_purpose(self) -> str | None:
        """The purpose the dashboard requests reviews with, or None to leave it unset.

        When the dashboard's runtime config sets no ``humanReviewPurpose``, the
        server uses this one, so approvals and questions go through protected review.
        """
        return None


class HumanReviewDenied(PermissionError):
    def __init__(self) -> None:
        super().__init__("Human-review access is not authorized.")


class HumanReviewConflict(ValueError):
    def __init__(self) -> None:
        super().__init__("Human-review content is no longer current; inspect again.")


def require_review_authority(
    policy: HumanReviewPolicy | None,
    context: HumanReviewContext,
    *,
    session_id: str,
    session_metadata: Mapping[str, Any],
    action: Literal["inspect", "decide"],
) -> HumanReviewPolicy:
    try:
        if (
            policy is None
            or policy.authorize(
                context, session_id=session_id, session_metadata=session_metadata, action=action
            )
            is not True
        ):
            raise HumanReviewDenied()
        if type(policy.binding_key) is not bytes or len(policy.binding_key) < 32:
            raise HumanReviewDenied()
        if not 1 <= len(policy.version) <= 128:
            raise HumanReviewDenied()
    except Exception:
        raise HumanReviewDenied() from None
    return policy


def build_review(
    *,
    policy: HumanReviewPolicy,
    context: HumanReviewContext,
    source: HumanReviewSource,
    session_id: str,
    session_instance_id: str,
    authoritative_content: object,
    redactor: SecretRedactor,
    now: datetime,
) -> HumanReviewView:
    """Project a private detached snapshot; bind both display and execution content."""
    try:
        disclosure = policy._project_with_redactor(context, source, redactor)
        if type(disclosure) is not HumanReviewDisclosure:
            raise ValueError
        disclosure = HumanReviewDisclosure.model_validate(disclosure.model_dump())
        status = disclosure.status
        fields = disclosure.fields
        long_fields = disclosure.long_fields
        summary = disclosure.summary
        if (source.expires_at is not None and source.expires_at <= now) or not source.executable:
            status, fields = "unavailable", ()
        elif (
            source.secret_resolution_scope != "static"
            and disclosure.sensitive_content != "application_attested"
        ):
            status, fields = "redacted", ()
        if status != "permitted":
            fields = ()
        elif not fields:
            status = "unavailable"
        labels = [item.label for item in long_fields]
        shown = fields if summary is None else (*fields, summary)
        raw = json.dumps([[item.model_dump() for item in shown], labels], ensure_ascii=True)
        if redactor.redact_text(raw) != raw:
            status, fields = "redacted", ()
        # Check original scalars too: JSON escapes must not hide registered secrets.
        if any(
            redactor.redact_text(value) != value
            for value in [*labels, *(text for item in shown for text in (item.label, item.text))]
        ):
            status, fields = "redacted", ()
        size = json.dumps([item.model_dump() for item in fields], ensure_ascii=False)
        if len(size.encode("utf-8")) > _FIELDS_MAX_BYTES:
            status, fields = "unavailable", ()
        if status != "permitted":
            long_fields, summary = (), None
        escaped = tuple(
            HumanReviewField(label=html.escape(item.label), text=html.escape(item.text))
            for item in fields
        )
        escaped_long = tuple(
            item.model_copy(update={"label": html.escape(item.label)}) for item in long_fields
        )
        display: list[object] = [item.model_dump() for item in escaped]
        if escaped_long:
            # Bound only when present, so views without long fields keep their tags.
            display.append([item.model_dump() for item in escaped_long])
        if summary is not None:
            summary = HumanReviewField(
                label=html.escape(summary.label), text=html.escape(summary.text)
            )
            display.append({"summary": summary.model_dump()})
        material = json.dumps(
            [
                "cayu.human-review.v1",
                policy.version,
                context.model_dump(),
                session_id,
                session_instance_id,
                authoritative_content,
                status,
                display,
                [call.model_dump() for call in source.calls],
            ],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
        tag = hmac.new(policy.binding_key, material, hashlib.sha256).hexdigest()
        return HumanReviewView(
            status=status,
            guidance=(
                "This recovery gate cannot authorize execution; use explicit blocked recovery."
                if not source.executable
                else "Review all calls before deciding."
                if status == "permitted"
                else "Review content is withheld; contact the application owner or deny the action."
            ),
            session_id=session_id,
            interaction_id=source.interaction_id,
            tool_round_id=source.tool_round_id,
            tool_call_id=source.tool_call_id,
            kind=source.kind,
            calls=source.calls,
            fields=escaped,
            long_fields=escaped_long,
            summary=summary,
            reference=HumanReviewReference(
                context=context, policy_version=policy.version, content_tag=tag
            ),
        )
    except Exception:
        # A policy exception may itself contain private arguments. Never chain it.
        return HumanReviewView(
            status="unavailable",
            session_id=session_id,
            guidance="No current review is available; refresh pending interactions.",
        )


def require_current_review(
    reference: HumanReviewReference, current: HumanReviewView, *, denying: bool
) -> None:
    if (
        current.reference is None
        or reference.policy_version != current.reference.policy_version
        or reference.context != current.reference.context
        or not hmac.compare_digest(reference.content_tag, current.reference.content_tag)
        or (not denying and current.status != "permitted")
    ):
        raise HumanReviewConflict()


def build_long_field(
    *,
    policy: HumanReviewPolicy,
    context: HumanReviewContext,
    source: HumanReviewSource,
    view: HumanReviewView,
    key: str,
    redactor: SecretRedactor,
) -> HumanReviewLongFieldView:
    """Read one long field the current permitted ``view`` lists, scanned whole."""
    unavailable = HumanReviewLongFieldView(
        status="unavailable", session_id=view.session_id, key=key
    )
    listed = next((item for item in view.long_fields if item.key == key), None)
    if view.status != "permitted" or listed is None:
        return unavailable
    try:
        text = policy.project_long_field(context, source, key)
        if type(text) is not str or not text:
            return unavailable
        if len(text.encode("utf-8")) > _LONG_FIELD_MAX_BYTES:
            return unavailable
        # Check the complete value, and its JSON form, as build_review checks fields.
        encoded = json.dumps(text, ensure_ascii=True)
        if redactor.redact_text(text) != text or redactor.redact_text(encoded) != encoded:
            return HumanReviewLongFieldView(status="redacted", session_id=view.session_id, key=key)
        return HumanReviewLongFieldView(
            status="permitted",
            session_id=view.session_id,
            key=key,
            label=listed.label,
            text=html.escape(text),
            characters=len(text),
        )
    except Exception:
        # The policy's exception may itself contain private arguments.
        return unavailable


def derive_human_review_binding_key(keyring: PublicAuthorityAliasKeyring, *, purpose: str) -> bytes:
    """A review binding key derived from the app's public authority alias keyring.

    The key is HMAC-SHA256 of a fixed Cayu label and ``purpose`` under the
    keyring's active key: stable for every worker and restart that shares the
    keyring, distinct for each purpose, and never equal to an alias or another
    key Cayu derives from the keyring. Rotating the active key changes it, which
    invalidates outstanding views; inspect again after a rotation.
    """
    from cayu.runtime.public_authority import PublicAuthorityAliasKeyring

    if type(keyring) is not PublicAuthorityAliasKeyring:
        raise TypeError("keyring must be a PublicAuthorityAliasKeyring.")
    if type(purpose) is not str or not 1 <= len(purpose) <= 128:
        raise ValueError("purpose must be 1 to 128 characters.")
    key = keyring._key_bytes(keyring.active_key_id)
    if key is None:  # pragma: no cover - the keyring validates its active key
        raise ValueError("The active alias key is missing.")
    return hmac.digest(key, _BINDING_KEY_CONTEXT + purpose.encode("utf-8"), "sha256")


def _application_binding_key(
    keyring: PublicAuthorityAliasKeyring | None, review_key: bytes | None, *, purpose: str
) -> bytes | None:
    """The binding key an app gives a policy for ``purpose``, or None when it has neither key.

    The alias keyring wins, so an app that has one keeps the key it derived before
    ``CAYU_HUMAN_REVIEW_KEY`` existed; otherwise it is HMAC-SHA256 of a fixed Cayu label
    and ``purpose`` under the review key.
    """

    if type(purpose) is not str or not 1 <= len(purpose) <= 128:
        raise ValueError("purpose must be 1 to 128 characters.")
    if keyring is not None:
        return derive_human_review_binding_key(keyring, purpose=purpose)
    if review_key is None:
        return None
    return hmac.digest(review_key, _REVIEW_KEY_CONTEXT + purpose.encode("utf-8"), "sha256")


def _human_review_key_from_environment(environ: Mapping[str, str] | None = None) -> bytes | None:
    """``CAYU_HUMAN_REVIEW_KEY`` decoded, or None when it is unset.

    A value that isn't canonical unpadded base64url of 32 to 512 bytes is refused,
    never ignored. The error doesn't repeat the value.
    """

    if environ is None:
        environ = os.environ
    encoded = environ.get(HUMAN_REVIEW_KEY_ENV)
    if encoded is None:
        return None
    decoded: bytes | None = None
    if _REVIEW_KEY_PATTERN.fullmatch(encoded) is not None and len(encoded) <= -(
        -_REVIEW_KEY_MAX_BYTES * 4 // 3
    ):
        try:
            decoded = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        except (binascii.Error, ValueError):
            decoded = None
    from cayu.runtime.public_authority import _base64url_encode

    if (
        decoded is None
        or not _REVIEW_KEY_MIN_BYTES <= len(decoded) <= _REVIEW_KEY_MAX_BYTES
        or _base64url_encode(decoded) != encoded
    ):
        raise ValueError(
            f"{HUMAN_REVIEW_KEY_ENV} must be the unpadded base64url encoding of "
            f"{_REVIEW_KEY_MIN_BYTES} to {_REVIEW_KEY_MAX_BYTES} private random bytes, "
            "such as `cayu keys generate --review-key --keys-only` prints. Unset it to use "
            "no review key."
        )
    return decoded
