"""Register the kept-knowledge routes that live outside ``routes.py``: flags, outcomes,
changes and erasures."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from cayu.server._knowledge_changes import register_knowledge_changes
from cayu.server._knowledge_erasure import register_knowledge_erasure
from cayu.server._knowledge_flags import register_knowledge_flags
from cayu.server._knowledge_outcomes import register_knowledge_outcomes
from cayu.server._notice_erasure import register_notice_erasure

if TYPE_CHECKING:
    from fastapi import APIRouter

    from cayu.applications import CayuApp
    from cayu.server._inbox_access import InboxAccessGate
    from cayu.server.proxy_identity import ControlPlaneRoles
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow


def register_knowledge_routes(
    router: APIRouter,
    *,
    app: CayuApp,
    protected: list[Any],
    workflow: Callable[[], KnowledgeReviewWorkflow],
    gate: InboxAccessGate,
    optional_auth_context: Any,
    control_plane_roles: ControlPlaneRoles | None = None,
) -> None:
    register_knowledge_flags(
        router,
        app=app,
        protected=protected,
        workflow=workflow,
        gate=gate,
        optional_auth_context=optional_auth_context,
        control_plane_roles=control_plane_roles,
    )
    register_knowledge_outcomes(
        router,
        app=app,
        protected=protected,
        workflow=workflow,
        gate=gate,
        optional_auth_context=optional_auth_context,
    )
    register_knowledge_changes(router, app=app, protected=protected, workflow=workflow)
    register_knowledge_erasure(
        router,
        app=app,
        protected=protected,
        workflow=workflow,
        gate=gate,
        optional_auth_context=optional_auth_context,
        control_plane_roles=control_plane_roles,
    )
    # Flags about knowledge are notices, erased by key like any other.
    register_notice_erasure(
        router,
        app=app,
        protected=protected,
        gate=gate,
        optional_auth_context=optional_auth_context,
        control_plane_roles=control_plane_roles,
    )
