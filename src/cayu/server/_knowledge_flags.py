"""Knowledge flag routes: list, count and show flags, confirm an entry, and edit one.

A knowledge flag (``cayu.knowledge.flags``) is a notice on one exact revision. These routes
read flags beside the entries they name (``cayu.knowledge._flag_views``), so a flag on a
revision that was edited or archived reads as settled at once, and settle them:

- ``POST /knowledge/{entry_id}/confirm`` says the current revision is still correct: it
  records a confirmation in the caller's name and acknowledges the open flags on it;
- ``POST /knowledge/{entry_id}/revise`` publishes a new revision of a kept entry (its text,
  title, kind or metadata), fenced to the revision the caller saw, which leaves the flags
  on the old one settled;
- archiving is ``POST /knowledge/{entry_id}/retire``.

None of them resolves a flag's notice: whoever raised a flag resolves it, so each producer
keeps owning its reason codes. Every route reads through the knowledge review workflow's
scope and the inbox access rule, as the kept-knowledge routes do. Confirm and revise share
their rules with `cayu knowledge confirm|edit` on a local store
(``cayu.knowledge._flag_settlement``); a flag whose reason a registered check owns names it.

The one exception is the question a recheck that couldn't tell asked
(``recheck_cannot_tell``): an edit, a retirement or a kept correction resolves it on the
revision it leaves, through the app, so a session waiting on that question wakes at once.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Query
from pydantic import (
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

from cayu._validation import require_durable_clean_nonblank, require_durable_nonblank
from cayu.knowledge._cannot_tell_flags import cannot_tell_settlement
from cayu.knowledge._flag_settlement import (
    KnowledgeSettlementRefusal,
    KnowledgeSettlementRefused,
    confirm_knowledge_entry,
    revise_knowledge_entry,
)
from cayu.knowledge._flag_views import (
    MAX_LISTED_KNOWLEDGE_FLAGS,
    NO_KNOWLEDGE_FLAGS,
    knowledge_flag_detail,
    list_reviewed_knowledge_flags,
    summarize_knowledge_flags,
)
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.flags import knowledge_flag_reason
from cayu.knowledge.records import MAX_KNOWLEDGE_REVISION, KnowledgeEntry, KnowledgeStatus
from cayu.notices import NoticeStore
from cayu.server._inbox_access import InboxAccessGate
from cayu.server.auth import AuthContext
from cayu.server.contracts import (
    ADD_KNOWLEDGE_TEXT_MAX_BYTES,
    KNOWLEDGE_REVIEW_REASON_MAX_CHARS,
    ApiBaseModel,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ConfirmKnowledgeRequest(ApiBaseModel):
    """Confirm that an entry's current revision is still correct.

    ``reasons`` names the flags' reason codes to acknowledge (default: every flag on the
    current revision; an entry with none is confirmed all the same). ``expected_revision``
    fences the confirmation to the revision the caller read. ``reason`` is the person's
    note, recorded with each acknowledgement.
    """

    reasons: list[StrictStr] | None = Field(default=None, max_length=64)
    expected_revision: StrictInt | None = Field(default=None, ge=1, le=MAX_KNOWLEDGE_REVISION)
    reason: str | None = Field(default=None, max_length=KNOWLEDGE_REVIEW_REASON_MAX_CHARS)

    @field_validator("reasons")
    @classmethod
    def validate_reasons(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else [knowledge_flag_reason(item) for item in value]

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str | None) -> str | None:
        return None if value is None else require_durable_nonblank(value, "reason")


class ReviseKnowledgeRequest(ApiBaseModel):
    """A new revision of a kept entry: new text, title or kind, or metadata keys.

    ``expected_revision`` is the revision the caller read; the edit applies only while the
    entry is still at it. ``metadata`` sets the keys it names and clears those it gives
    ``null``; keys Cayu writes (``cayu:``, ``cayu_`` and who wrote the entry) are refused.
    What the request leaves out carries over, and it must name something to change.
    """

    text: StrictStr | None = Field(default=None, min_length=1)
    expected_revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)
    title: StrictStr | None = None
    kind: StrictStr | None = None
    metadata: dict[StrictStr, JsonValue] | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = require_durable_nonblank(value, "text")
        if len(value.encode("utf-8")) > ADD_KNOWLEDGE_TEXT_MAX_BYTES:
            raise ValueError(f"text must be at most {ADD_KNOWLEDGE_TEXT_MAX_BYTES} UTF-8 bytes.")
        return value

    @field_validator("title", "kind")
    @classmethod
    def validate_clean(cls, value: str | None, info: ValidationInfo) -> str | None:
        return (
            None if value is None else require_durable_clean_nonblank(value, str(info.field_name))
        )


def register_knowledge_flags(
    router: APIRouter,
    *,
    app: CayuApp,
    protected: list[Any],
    workflow: Callable[[], KnowledgeReviewWorkflow],
    gate: InboxAccessGate,
    optional_auth_context: Any,
    control_plane_roles: ControlPlaneRoles | None = None,
) -> None:
    auth_default = cast("AuthContext | None", optional_auth_context)

    def full_access(auth_context: AuthContext | None) -> bool:
        """Whether the caller has full access: no role policy limits it."""

        if auth_context is None or control_plane_roles is None:
            return True
        role = auth_context.claims.get(control_plane_roles.role_claim)
        return type(role) is str and role in control_plane_roles.full_access

    def notices() -> NoticeStore:
        store = app.notice_store
        if store is None:
            raise HTTPException(404, NO_KNOWLEDGE_FLAGS)
        return store

    def loader(owner: KnowledgeReviewWorkflow, auth_context: AuthContext | None):
        """Reads entries as a reviewer would, and hides what the caller may not read.

        An entry the store doesn't return is hidden too: a scoped store returns nothing
        for an entry outside its scope, so the server can't tell it from one that is gone,
        and a flag on it is neither listed nor counted. Archived entries are read with
        full access only, as the archived-knowledge routes are, so for anyone else the
        flags on them are hidden as well.
        """

        limited = gate.applies(auth_context)
        archived_visible = full_access(auth_context)

        async def load(entry_id: str, revision: int | None) -> KnowledgeEntry | None:
            entry = await owner.get_review_entry(entry_id, revision=revision)
            if entry is None:
                raise PermissionError("Knowledge entry not visible.")
            if entry.status is KnowledgeStatus.ARCHIVED and not archived_visible:
                raise PermissionError("Knowledge entry not visible.")
            if limited and not await gate.permits(auth_context, gate.knowledge_scope(entry)):
                raise PermissionError("Knowledge entry not visible.")
            return entry

        return load

    def scoped_namespace(owner: KnowledgeReviewWorkflow, namespace: str | None) -> str | None:
        if namespace is None or not namespace.strip():
            return None
        namespace = namespace.strip()
        if owner.namespace is not None and namespace != owner.namespace:
            raise HTTPException(
                422,
                f"Knowledge here is in namespace {owner.namespace!r}; "
                "the requested namespace is outside it.",
            )
        return namespace

    def reason_codes(values: list[str] | None) -> list[str] | None:
        if not values:
            return None
        try:
            return [knowledge_flag_reason(value) for value in values]
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get("/knowledge/flags", dependencies=protected)
    async def list_knowledge_flags_route(
        namespace: str | None = None,
        entry_id: Annotated[list[str] | None, Query()] = None,
        reason: Annotated[list[str] | None, Query()] = None,
        include_confirmed: bool = False,
        include_settled: bool = False,
        limit: int = Query(default=100, ge=1, le=MAX_LISTED_KNOWLEDGE_FLAGS),
        auth_context: AuthContext | None = auth_default,
    ):
        """Flags that still need a person, oldest first, each beside its entry's current
        revision; ``include_confirmed`` and ``include_settled`` add the answered ones."""

        store = notices()
        owner = workflow()
        try:
            return await list_reviewed_knowledge_flags(
                store,
                loader(owner, auth_context),
                entry_ids=[value.strip() for value in entry_id or () if value.strip()] or None,
                reasons=reason_codes(reason),
                namespace=scoped_namespace(owner, namespace),
                include_confirmed=include_confirmed,
                include_settled=include_settled,
                limit=limit,
                redact=app.redact_json,
                checks=app.knowledge_checks,
            )
        except NotImplementedError:
            raise HTTPException(501, "This store does not support knowledge reads.") from None

    @router.get("/knowledge/flags/summary", dependencies=protected)
    async def knowledge_flags_summary(
        namespace: str | None = None,
        auth_context: AuthContext | None = auth_default,
    ):
        """How many flags need a person, and when the oldest was raised, in one read."""

        store = notices()
        owner = workflow()
        try:
            return await summarize_knowledge_flags(
                store, loader(owner, auth_context), namespace=scoped_namespace(owner, namespace)
            )
        except NotImplementedError:
            raise HTTPException(501, "This store does not support knowledge reads.") from None

    @router.get("/knowledge/{entry_id}/flags", dependencies=protected)
    async def knowledge_entry_flags(
        entry_id: NonBlankString,
        revision: int | None = Query(default=None, ge=1, le=MAX_KNOWLEDGE_REVISION),
        reason: Annotated[list[str] | None, Query()] = None,
        auth_context: AuthContext | None = auth_default,
    ):
        """Every flag on one entry with the flagged revisions' text beside the current one."""

        store = notices()
        owner = workflow()
        try:
            detail = await knowledge_flag_detail(
                store,
                loader(owner, auth_context),
                entry_id,
                revision=revision,
                reasons=reason_codes(reason),
                redact=app.redact_json,
                # Replaced revisions are read with full access only, as archived ones are.
                past_text=full_access(auth_context),
                checks=app.knowledge_checks,
            )
        except PermissionError:
            raise HTTPException(404, "Knowledge entry not found.") from None
        except NotImplementedError:
            raise HTTPException(501, "This store does not support knowledge reads.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if detail is None:
            raise HTTPException(404, "Knowledge entry not found.")
        return detail

    async def current_entry(
        owner: KnowledgeReviewWorkflow, entry_id: str, auth_context: AuthContext | None
    ) -> KnowledgeEntry:
        try:
            entry = await owner.get_review_entry(entry_id)
        except PermissionError:
            raise HTTPException(404, "Knowledge entry not found.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        if entry is None:
            raise HTTPException(404, "Knowledge entry not found.")
        await gate.require_knowledge(auth_context, entry)
        return entry

    @router.post("/knowledge/{entry_id}/confirm", dependencies=protected)
    async def confirm_knowledge(
        entry_id: NonBlankString,
        body: ConfirmKnowledgeRequest,
        auth_context: AuthContext | None = auth_default,
    ):
        """Confirm the entry's current revision is still correct: record a confirmation in
        the caller's name at the server's time, and acknowledge the revision's open flags.

        Confirming flags that are already confirmed replays. Raising a confirmed flag again
        keeps it confirmed, so the revision isn't flagged again for the same reason.
        """

        from cayu.server.routes import _knowledge_reviewer_attribution

        store = notices()
        owner = workflow()
        entry = await current_entry(owner, entry_id, auth_context)
        identity, _ = _knowledge_reviewer_attribution(auth_context)
        try:
            return await confirm_knowledge_entry(
                cast("KnowledgeStore", owner.store),
                store,
                app,
                entry,
                by=identity,
                expected_revision=body.expected_revision,
                reasons=body.reasons,
                reason=body.reason,
                access_scope=owner.access_scope,
                checks=app.knowledge_checks,
                redact=app.redact_json,
            )
        except KnowledgeSettlementRefused as exc:
            raise HTTPException(_REFUSAL_STATUS[exc.kind], str(exc)) from None

    @router.post("/knowledge/{entry_id}/revise", dependencies=protected)
    async def revise_knowledge(
        entry_id: NonBlankString,
        body: ReviseKnowledgeRequest,
        auth_context: AuthContext | None = auth_default,
    ):
        """Publish a new revision of a kept entry with new text, title, kind or metadata,
        fenced to ``expected_revision``. Sending the same edit again after it applied
        replays it."""

        # An edit the current revision already has writes nothing and answers `changed` false.
        from cayu.server.routes import _knowledge_reviewer_attribution

        owner = workflow()
        entry = await current_entry(owner, entry_id, auth_context)
        if (
            body.kind is not None
            and gate.applies(auth_context)
            and not await gate.permits(
                auth_context, gate.knowledge_scope(entry.model_copy(update={"kind": body.kind}))
            )
        ):
            # The inbox access rule reads the kind, so the caller must reach the new one too.
            raise HTTPException(403, "Knowledge access denied for this kind.")
        identity, _ = _knowledge_reviewer_attribution(auth_context)
        try:
            return await revise_knowledge_entry(
                cast("KnowledgeStore", owner.store),
                entry,
                text=body.text,
                title=body.title,
                kind=body.kind,
                metadata=body.metadata,
                expected_revision=body.expected_revision,
                by=identity,
                access_scope=owner.access_scope,
                redact=app.redact_json,
                notices=app.notice_store,
                settle=cannot_tell_settlement(app.notice_store, app, app.knowledge_checks),
            )
        except KnowledgeSettlementRefused as exc:
            raise HTTPException(_REFUSAL_STATUS[exc.kind], str(exc)) from None


_REFUSAL_STATUS: dict[KnowledgeSettlementRefusal, int] = {
    "not_found": 404,
    "conflict": 409,
    "invalid": 422,
    "too_large": 413,
    "forbidden": 403,
    "unsupported": 501,
}
