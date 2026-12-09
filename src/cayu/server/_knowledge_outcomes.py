"""Knowledge outcome routes: report that work was rejected, and read an entry's outcomes.

``POST /knowledge/outcomes`` records an outcome (``cayu.knowledge.outcomes``) on the session
that did the work. It raises no flag itself: the number of outcomes that flags a revision
is the application's, held by its ``RejectedWorkFlags``, which the flag maintenance pass
runs. ``GET /knowledge/{entry_id}/outcomes`` lists the retained outcomes on an entry. Both
need full access, since an outcome names a session and what it was shown.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Query
from pydantic import Field, StrictInt, StrictStr, StringConstraints

from cayu.knowledge.outcomes import (
    KnowledgeOutcome,
    knowledge_outcomes,
    report_knowledge_outcome,
)
from cayu.knowledge.records import MAX_KNOWLEDGE_REVISION, KnowledgeRevisionRef
from cayu.knowledge.usage import KnowledgeShownAs
from cayu.server._inbox_access import InboxAccessGate
from cayu.server.auth import AuthContext
from cayu.server.contracts import ApiBaseModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from cayu.applications import CayuApp
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class OutcomeRevision(ApiBaseModel):
    entry_id: StrictStr
    revision: StrictInt = Field(ge=1, le=MAX_KNOWLEDGE_REVISION)


class ReportKnowledgeOutcomeRequest(ApiBaseModel):
    """Work done in ``session_id`` was rejected or corrected.

    ``refs`` names the revisions it relied on (default: every revision the session was
    shown); ``key`` is what makes it one separate outcome; ``kind`` is the application's
    code for it.
    ``shown`` says which ways of showing count when ``refs`` is left out (default: text
    and preview; ``listed`` adds revisions only listed).
    """

    session_id: StrictStr
    key: StrictStr
    kind: StrictStr = "rejected"
    refs: list[OutcomeRevision] | None = None
    evidence: StrictStr | None = None
    shown: list[KnowledgeShownAs] | None = None


def register_knowledge_outcomes(
    router: APIRouter,
    *,
    app: CayuApp,
    protected: list[Any],
    workflow: Callable[[], KnowledgeReviewWorkflow],
    gate: InboxAccessGate,
    optional_auth_context: Any,
) -> None:
    # Both routes are full access only: they stay off the read-and-decide allowlist, which
    # the server's role policy enforces for every route.
    auth_default = cast("AuthContext | None", optional_auth_context)

    def row(outcome: KnowledgeOutcome) -> dict[str, Any]:
        return cast("dict[str, Any]", app.redact_json(outcome.model_dump(mode="json")))

    @router.post("/knowledge/outcomes", dependencies=protected)
    async def report_knowledge_outcome_route(body: ReportKnowledgeOutcomeRequest):
        """Record the outcome on its session; the flag maintenance pass counts it."""

        try:
            refs = None
            if body.refs is not None:
                refs = [
                    KnowledgeRevisionRef(entry_id=ref.entry_id, revision=ref.revision)
                    for ref in body.refs
                ]
            outcome = await report_knowledge_outcome(
                app,
                session_id=body.session_id,
                key=body.key,
                kind=body.kind,
                refs=refs,
                evidence=body.evidence,
                shown=body.shown,
            )
        except KeyError:
            raise HTTPException(404, "Session not found.") from None
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc).splitlines()[0]) from None
        return {"outcome": row(outcome)}

    @router.get("/knowledge/{entry_id}/outcomes", dependencies=protected)
    async def knowledge_entry_outcomes(
        entry_id: NonBlankString,
        revision: int | None = Query(default=None, ge=1, le=MAX_KNOWLEDGE_REVISION),
        auth_context: AuthContext | None = auth_default,
    ):
        """The retained outcomes on one entry (or one revision of it), oldest first."""

        try:
            entry = await workflow().get_review_entry(entry_id)
        except PermissionError:
            entry = None
        if entry is None:
            raise HTTPException(404, "Knowledge entry not found.")
        await gate.require_knowledge(auth_context, entry)
        found = [
            outcome
            for outcome in await knowledge_outcomes(app.session_store, entry_id=entry_id)
            if revision is None
            or KnowledgeRevisionRef(entry_id=entry_id, revision=revision) in outcome.refs
        ]
        return {
            "entry_id": entry_id,
            "current_revision": entry.revision,
            "outcomes": [row(outcome) for outcome in found],
        }
