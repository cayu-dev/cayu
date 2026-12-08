"""Knowledge flag routes: list, count and show flags, confirm an entry, and edit one.

A knowledge flag (``cayu.knowledge.flags``) is a notice on one exact revision. These routes
read flags beside the entries they name (``cayu.knowledge._flag_views``), so a flag on a
revision that was edited or archived reads as settled at once, and settle them:

- ``POST /knowledge/{entry_id}/confirm`` says the current revision is still correct: it
  acknowledges the open flags on it, recording who;
- ``POST /knowledge/{entry_id}/revise`` publishes a new revision of a kept entry, fenced to
  the revision the caller saw, which leaves the flags on the old one settled;
- archiving is ``POST /knowledge/{entry_id}/retire``.

None of them resolves a flag's notice: whoever raised a flag resolves it, so each producer
keeps owning its reason codes. Every route reads through the knowledge review workflow's
scope and the inbox access rule, as the kept-knowledge routes do.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Query
from pydantic import Field, StrictInt, StrictStr, StringConstraints, field_validator

from cayu._validation import require_durable_clean_nonblank, require_durable_nonblank
from cayu.knowledge._flag_views import (
    MAX_LISTED_KNOWLEDGE_FLAGS,
    NO_KNOWLEDGE_FLAGS,
    knowledge_flag_detail,
    knowledge_flag_row,
    list_reviewed_knowledge_flags,
    summarize_knowledge_flags,
)
from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
from cayu.knowledge.base import KnowledgeStore
from cayu.knowledge.flags import current_knowledge_flags, knowledge_flag_reason
from cayu.knowledge.publication_contracts import KnowledgePublicationConflict
from cayu.knowledge.records import (
    MAX_KNOWLEDGE_REVISION,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    validity_for_new_text,
)
from cayu.notices import NoticeConflict, NoticeStore
from cayu.server._inbox_access import InboxAccessGate
from cayu.server._knowledge_preview import knowledge_preview
from cayu.server.auth import AuthContext
from cayu.server.contracts import (
    ADD_KNOWLEDGE_TEXT_MAX_BYTES,
    KNOWLEDGE_REVIEW_REASON_MAX_CHARS,
    ApiBaseModel,
)
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
#: Where a revision published by ``revise`` records who edited it.
KNOWLEDGE_EDIT_METADATA_KEY = "cayu:revision_edit"


class ConfirmKnowledgeRequest(ApiBaseModel):
    """Confirm that an entry's current revision is still correct.

    ``reasons`` names the flags' reason codes to confirm (default: every open flag on the
    current revision). ``expected_revision`` fences the confirmation to the revision the
    caller read. ``reason`` is the person's note, recorded with each acknowledgement.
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
    """A new revision of a kept entry: its text, and optionally a new title.

    ``expected_revision`` is the revision the caller read; the edit applies only while the
    entry is still at it. Every other field of the entry carries over.
    """

    text: StrictStr = Field(min_length=1)
    expected_revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)
    title: StrictStr | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = require_durable_nonblank(value, "text")
        if len(value.encode("utf-8")) > ADD_KNOWLEDGE_TEXT_MAX_BYTES:
            raise ValueError(f"text must be at most {ADD_KNOWLEDGE_TEXT_MAX_BYTES} UTF-8 bytes.")
        return value

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        return None if value is None else require_durable_clean_nonblank(value, "title")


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
        """Confirm the entry's current revision is still correct: acknowledge its open flags.

        Confirming flags that are already confirmed replays. Raising a confirmed flag again
        keeps it confirmed, so the revision isn't flagged again for the same reason.
        """

        from cayu.server.routes import _knowledge_reviewer_attribution

        store = notices()
        owner = workflow()
        entry = await current_entry(owner, entry_id, auth_context)
        if body.expected_revision is not None and body.expected_revision != entry.revision:
            raise HTTPException(
                409,
                f"Knowledge entry {entry_id!r} is at revision {entry.revision}, not "
                f"{body.expected_revision}; read its flags again.",
            )
        if entry.status is not KnowledgeStatus.ACTIVE:
            raise HTTPException(
                409,
                f"Knowledge entry {entry_id!r} is {entry.status.value}; only a kept entry is "
                "confirmed.",
            )
        ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
        found = (
            await current_knowledge_flags(store, [ref], statuses=("open", "acknowledged"))
        ).get(ref, [])
        wanted = None if body.reasons is None else set(body.reasons)
        chosen = [flag for flag in found if wanted is None or flag.reason in wanted]
        missing = sorted((wanted or set()) - {flag.reason for flag in chosen})
        if missing or not chosen:
            raise HTTPException(
                404,
                (
                    f"Revision {entry.revision} of {entry_id!r} has no flag for "
                    + ", ".join(missing)
                    + "."
                )
                if missing
                else f"Revision {entry.revision} of {entry_id!r} has no open flag.",
            )
        identity, _ = _knowledge_reviewer_attribution(auth_context)
        confirmed = []
        replayed = True
        for flag in chosen:
            notice = flag.notice
            if notice.status == "open":
                try:
                    notice = await app.acknowledge_notice(
                        notice.key, notice.occurrence, by=identity, reason=body.reason
                    )
                    replayed = False
                except NoticeConflict as exc:
                    # Confirmed meanwhile, or resolved by whoever raised it.
                    if exc.notice is None:
                        raise HTTPException(404, "Knowledge flag not found.") from None
                    notice = exc.notice
            confirmed.append(
                knowledge_flag_row(
                    flag.model_copy(update={"notice": notice}), entry, redact=app.redact_json
                )
            )
        return {
            "entry_id": entry.id,
            "revision": entry.revision,
            "status": "confirmed",
            "replayed": replayed,
            "flags": confirmed,
        }

    @router.post("/knowledge/{entry_id}/revise", dependencies=protected)
    async def revise_knowledge(
        entry_id: NonBlankString,
        body: ReviseKnowledgeRequest,
        auth_context: AuthContext | None = auth_default,
    ):
        """Publish a new revision of a kept entry with new text, fenced to
        ``expected_revision``. Sending the same edit again after it applied replays it."""

        from cayu.server.routes import _knowledge_reviewer_attribution

        owner = workflow()
        store = cast("KnowledgeStore", owner.store)
        entry = await current_entry(owner, entry_id, auth_context)
        identity, _ = _knowledge_reviewer_attribution(auth_context)
        built = _build_revision(entry, body)
        if _is_replay(entry, built, body, identity):
            return _revision_response(app, entry, previous=body.expected_revision, replayed=True)
        if entry.revision != body.expected_revision:
            raise HTTPException(
                409,
                f"Knowledge entry {entry_id!r} is at revision {entry.revision}, not "
                f"{body.expected_revision}; read it again and edit that revision.",
            )
        if entry.status is not KnowledgeStatus.ACTIVE:
            raise HTTPException(
                409,
                f"Knowledge entry {entry_id!r} is {entry.status.value}; only a kept entry is edited.",
            )
        successor, chunks = _successor(entry, built, identity)
        try:
            saved = await store.append_entry_revision(
                successor,
                chunks,
                expected_revision=entry.revision,
                access_scope=owner.access_scope,
            )
        except NotImplementedError:
            raise HTTPException(501, "This store does not support editing knowledge.") from None
        except PermissionError as exc:
            raise HTTPException(
                403, str(exc).splitlines()[0] or "Knowledge access denied."
            ) from None
        except (
            KnowledgeRevisionConflict,
            KnowledgeActivationConflict,
            KnowledgePublicationConflict,
        ):
            raise HTTPException(
                409, "The edit conflicts with the entry's current revision; read it again."
            ) from None
        except ValueError as exc:
            raise HTTPException(422, str(exc).splitlines()[0]) from None
        return _revision_response(app, saved, previous=entry.revision, replayed=False)


def _build_revision(entry: KnowledgeEntry, body: ReviseKnowledgeRequest):
    try:
        built = KnowledgeIndexer().build(
            KnowledgeIndexRequest(
                text=body.text,
                entry_id=entry.id,
                namespace=entry.namespace,
                labels=dict(entry.labels),
                kind=entry.kind,
                visibility=entry.visibility,
                status=KnowledgeStatus.ACTIVE,
                source_uri=entry.source_uri,
                title=entry.title if body.title is None else body.title,
            )
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc).splitlines()[0]) from None
    if built.truncated or built.entry_text_truncated:
        raise HTTPException(413, "The text is too long for one knowledge entry.")
    return built


def _is_replay(entry: KnowledgeEntry, built: Any, body: ReviseKnowledgeRequest, identity: str):
    """Whether the entry's current revision is this very edit, applied before."""

    edit = entry.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
    return (
        entry.revision == body.expected_revision + 1
        and entry.source_hash == built.source_hash
        and entry.title == built.entry.title
        and isinstance(edit, dict)
        and edit.get("edited_by") == identity
        and edit.get("previous_revision") == body.expected_revision
    )


def _successor(entry: KnowledgeEntry, built: Any, identity: str):
    """The next revision of ``entry`` with the edit's text and title; every other field,
    labels and metadata included, carries over. When the text changes, the revision keeps
    the sources it rests on and `valid_until`, without fingerprints or a confirmation."""

    revision = entry.revision + 1
    now = max(datetime.now(UTC), entry.updated_at)
    metadata = {
        **entry.metadata,
        KNOWLEDGE_EDIT_METADATA_KEY: {
            "edited_by": identity,
            "edited_at": now.isoformat(),
            "previous_revision": entry.revision,
        },
    }
    successor = KnowledgeEntry.model_validate(
        {
            **entry.model_dump(),
            "revision": revision,
            "text": built.entry.text,
            "title": built.entry.title,
            "source_hash": built.source_hash,
            "status": KnowledgeStatus.ACTIVE,
            "updated_at": now,
            "metadata": metadata,
            **({} if built.source_hash == entry.source_hash else validity_for_new_text(entry)),
        }
    )
    chunks = [
        chunk.model_copy(
            update={"id": f"{entry.id}:r{revision}:{chunk.chunk_index}", "entry_revision": revision}
        )
        for chunk in built.chunks
    ]
    return successor, chunks


def _revision_response(
    app: CayuApp, entry: KnowledgeEntry, *, previous: int, replayed: bool
) -> dict[str, Any]:
    return {
        "entry_id": entry.id,
        "revision": entry.revision,
        "previous_revision": previous,
        "status": entry.status.value,
        "title": None if entry.title is None else app.redact_json(entry.title),
        "text_preview": knowledge_preview(entry.text, app.redact_json),
        "replayed": replayed,
    }
