"""Erasing a knowledge entry for good: what it would do, and doing it.

``GET /knowledge/erasure?entry_id=`` says what would go and what stays;
``POST /knowledge/erase`` erases the entry at the revision the caller saw, with
the flags about it and the recall staged with it (``cayu.knowledge.erasure``). They reach every
entry in the knowledge review workflow's namespace, labels and access scope,
whatever its status, since an archived or dropped entry keeps its text too. Both need full access.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Query
from pydantic import Field, StrictInt, StringConstraints

from cayu._validation import MAX_SESSION_ID_BYTES
from cayu.knowledge._erasure_view import knowledge_erasure_view
from cayu.knowledge.activation_contracts import KnowledgeActivationConflict
from cayu.knowledge.erasure import erase_knowledge_entry
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceConflict
from cayu.knowledge.records import MAX_KNOWLEDGE_REVISION, KnowledgeRevisionConflict
from cayu.server._inbox_access import InboxAccessGate, has_full_access
from cayu.server.auth import AuthContext
from cayu.server.contracts import _KnowledgeReviewReason

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.knowledge.base import KnowledgeStore
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class EraseKnowledgeRequest(_KnowledgeReviewReason):
    """Which revision of which entry to erase, both as the preview named them (``revision``
    and ``sha256``), and optionally why.

    The reason is kept with the record of the erasure, so it must not repeat what is erased.
    """

    # Not in the path, which can't carry every id: one may hold a slash.
    entry_id: _NonBlank
    expected_revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)
    expected_sha256: str = Field(pattern=r"^([0-9a-f]{64}|gone-[1-9][0-9]*)$")


def register_knowledge_erasure(
    router: APIRouter,
    *,
    app: CayuApp,
    protected: list[Any],
    workflow: Callable[[], KnowledgeReviewWorkflow],
    gate: InboxAccessGate,
    optional_auth_context: Any,
    control_plane_roles: ControlPlaneRoles | None,
) -> None:
    auth_default = cast("AuthContext | None", optional_auth_context)

    async def view(
        owner: KnowledgeReviewWorkflow,
        entry_id: str,
        auth_context: AuthContext | None,
        sessions_after: str | None,
    ) -> dict[str, Any]:
        if gate.applies(auth_context) or not has_full_access(auth_context, control_plane_roles):
            raise HTTPException(403, "Knowledge access denied.")

        try:
            return await knowledge_erasure_view(
                cast("KnowledgeStore", owner.store),
                entry_id,
                notices=app.notice_store,
                sessions=app.session_store,
                work_contexts=app.work_context_store,
                access_scope=owner.access_scope,
                redact=app.redact_json,
                sessions_after=sessions_after,
                namespace=owner.namespace,
                labels=owner.labels,
            )
        except NotImplementedError:
            raise HTTPException(501, "This store does not support erasing knowledge.") from None
        except (KeyError, PermissionError):
            # The same answer for an entry that isn't there and one this server can't show.
            raise HTTPException(404, "Knowledge entry not found.") from None

    @router.get("/knowledge/erasure", dependencies=protected)
    async def preview_erasure(
        entry_id: Annotated[_NonBlank, Query()],
        sessions_after: Annotated[str | None, Query(max_length=MAX_SESSION_ID_BYTES)] = None,
        auth_context: AuthContext | None = auth_default,
    ) -> dict[str, Any]:
        """What erasing the entry for good would remove and what it would leave. Changes
        nothing. ``sessions_after`` pages through the sessions that were shown it
        (``next_reader_session``)."""

        return await view(workflow(), entry_id, auth_context, sessions_after)

    @router.post("/knowledge/erase", dependencies=protected)
    async def erase(
        body: EraseKnowledgeRequest,
        auth_context: AuthContext | None = auth_default,
    ) -> dict[str, Any]:
        """Erase the entry, every revision of it and every flag about it, for good. Repeating
        it finishes one that was cut short, and otherwise changes nothing."""

        from cayu.server.routes import _knowledge_reviewer_attribution

        owner = workflow()
        await view(owner, body.entry_id, auth_context, None)
        identity, _ = _knowledge_reviewer_attribution(auth_context)
        try:
            result = await erase_knowledge_entry(
                cast("KnowledgeStore", owner.store),
                body.entry_id,
                expected_revision=body.expected_revision,
                expected_sha256=body.expected_sha256,
                notices=app.notice_store,
                work_contexts=app.work_context_store,
                erased_by=identity,
                reason=app.redact_json(body.reason),
                access_scope=owner.access_scope,
                every_status=True,
                namespace=owner.namespace,
                labels=owner.labels,
            )
        except (KeyError, PermissionError):
            raise HTTPException(404, "Knowledge entry not found.") from None
        except KnowledgeRevisionConflict:
            raise HTTPException(
                409, "The entry changed since it was shown; nothing was erased."
            ) from None
        except (KnowledgeActivationConflict, KnowledgeMaintenanceConflict):
            raise HTTPException(
                409, "The entry's own records don't allow erasing it; nothing was erased."
            ) from None
        if result.flags_erased:
            app._notices_changed()
        return result.model_dump(mode="json")
