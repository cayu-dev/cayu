"""``POST /knowledge/changed``: the application says a source changed; recheck what rests on it.

The route runs ``cayu.knowledge.on_change.recheck_knowledge_on_change`` with the
application's registered checks, through the knowledge review workflow's store, access
scope, namespace and labels, and raises flags through the app, so the human-attention
handoff hears of them. It is not a read or a decision, so it needs full access.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import Field, StrictFloat, StrictInt, StrictStr

from cayu.knowledge._flag_views import NO_KNOWLEDGE_FLAGS
from cayu.knowledge.on_change import (
    MAX_KNOWLEDGE_CHANGE_DEADLINE_SECONDS,
    KnowledgeChangeRecheck,
    recheck_knowledge_on_change,
)
from cayu.server.contracts import ApiBaseModel

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow


class KnowledgeChangeRequest(ApiBaseModel):
    """A source that changed, named as a basis item names it, and how long to work on it.

    ``fingerprint`` is the source's new fingerprint, when it has one. ``after`` is a
    ``resume_after`` from an earlier answer, to go on where it stopped.
    """

    kind: StrictStr
    reference: StrictStr
    fingerprint: StrictStr | None = None
    namespace: StrictStr | None = None
    deadline_seconds: StrictFloat | StrictInt = Field(
        gt=0, le=MAX_KNOWLEDGE_CHANGE_DEADLINE_SECONDS
    )
    after: StrictStr | None = None


def register_knowledge_changes(
    router: APIRouter,
    *,
    app: CayuApp,
    protected: list[Any],
    workflow: Callable[[], KnowledgeReviewWorkflow],
) -> None:
    @router.post("/knowledge/changed", dependencies=protected)
    async def knowledge_source_changed(body: KnowledgeChangeRequest) -> dict[str, Any]:
        """Recheck the current entries that rest on ``kind``/``reference`` now, and say what
        became of them. With no check registered it reads nothing and says so."""

        checks = app.knowledge_checks
        if not checks.checks:
            return KnowledgeChangeRecheck(
                kind=body.kind,
                reference=body.reference,
                fingerprint=body.fingerprint,
                checks_registered=False,
            ).as_dict()
        if app.notice_store is None:
            raise HTTPException(404, NO_KNOWLEDGE_FLAGS)
        owner = workflow()
        namespace = body.namespace.strip() if body.namespace else None
        if owner.namespace is not None:
            if namespace is not None and namespace != owner.namespace:
                raise HTTPException(
                    422,
                    f"Knowledge here is in namespace {owner.namespace!r}; "
                    "the requested namespace is outside it.",
                )
            namespace = owner.namespace
        try:
            report = await recheck_knowledge_on_change(
                checks,
                owner.store,
                app,
                kind=body.kind,
                reference=body.reference,
                fingerprint=body.fingerprint,
                access_scope=owner.access_scope,
                namespace=namespace,
                labels=owner.labels,
                deadline_seconds=float(body.deadline_seconds),
                after=body.after,
            )
        except NotImplementedError:
            raise HTTPException(501, "This store does not support knowledge reads.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc).splitlines()[0]) from None
        return report.as_dict()
