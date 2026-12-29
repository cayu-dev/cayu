"""Erasing the notices under a key prefix for good: what it would do, and doing it.

``GET /notices/erasure?prefix=`` names the notices that would go, a page at a time;
``POST /notices/erase`` erases them (``NoticeStore.delete_notices_with_prefix``), settled or
open. Both need full access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Query
from pydantic import Field

from cayu._notice_erasure_view import erase_notices_with_prefix, notice_erasure_view
from cayu.notices import NOTICE_KEY_MAX_BYTES, NoticeStore, notice_key
from cayu.server._inbox_access import InboxAccessGate, has_full_access
from cayu.server.auth import AuthContext
from cayu.server.contracts import ApiBaseModel

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.server.proxy_identity import ControlPlaneRoles

# A longer prefix starts no key.
_Prefix = Annotated[str, Field(min_length=1, max_length=NOTICE_KEY_MAX_BYTES)]


class EraseNoticesRequest(ApiBaseModel):
    """What the keys of the notices to erase start with."""

    prefix: _Prefix


def register_notice_erasure(
    router: APIRouter,
    *,
    app: CayuApp,
    protected: list[Any],
    gate: InboxAccessGate,
    optional_auth_context: Any,
    control_plane_roles: ControlPlaneRoles | None,
) -> None:
    auth_default = cast("AuthContext | None", optional_auth_context)

    def store_for(
        auth_context: AuthContext | None, prefix: str, after: str | None = None
    ) -> NoticeStore:
        if gate.applies(auth_context) or not has_full_access(auth_context, control_plane_roles):
            raise HTTPException(403, "Notice access denied.")
        if app.notice_store is None:
            raise HTTPException(404, "This application has no notices.")
        if not prefix.strip():
            raise HTTPException(422, "The prefix must not be empty: it would erase every notice.")
        for value in (prefix.strip(), after):
            try:
                if value is not None:
                    notice_key(value)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
        return app.notice_store

    @router.get("/notices/erasure", dependencies=protected)
    async def preview_notice_erasure(
        prefix: Annotated[str, Query(min_length=1, max_length=NOTICE_KEY_MAX_BYTES)],
        after: Annotated[str | None, Query(min_length=1, max_length=NOTICE_KEY_MAX_BYTES)] = None,
        auth_context: AuthContext | None = auth_default,
    ) -> dict[str, Any]:
        """The notices whose key starts with ``prefix``, settled or open, without their text.
        Changes nothing. Pass ``next_notice`` as ``after`` until it is null."""

        return await notice_erasure_view(
            store_for(auth_context, prefix, after), prefix, after=after
        )

    @router.post("/notices/erase", dependencies=protected)
    async def erase_notices(
        body: EraseNoticesRequest,
        auth_context: AuthContext | None = auth_default,
    ) -> dict[str, Any]:
        """Erase every notice whose key starts with ``prefix`` for good, open questions and
        earlier occurrences included. Repeating it finishes one that was cut short."""

        store = store_for(auth_context, body.prefix)
        try:
            return await erase_notices_with_prefix(store, body.prefix)
        finally:
            # Also after a run that was cut short: what it erased is gone.
            app._notices_changed()


__all__ = ["EraseNoticesRequest", "register_notice_erasure"]
