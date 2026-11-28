"""Routes that inspect, publish and discard an isolated fork's workspace branch.

``GET /api/fork-workspaces``, ``GET /api/sessions/{session_id}/fork-workspace`` and
``POST /api/sessions/{session_id}/fork-workspace/publish|discard`` wrap the
``CayuApp`` fork-workspace entrances. A branch is held by the process that made
the fork, so they answer only for this server's forks. None of them is in the
read-and-decide role list, so under ``ControlPlaneRoles`` they need full access
(developer or admin), like shared-allocation release. `cayu session workspace`
calls them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any

from fastapi import HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from cayu.runtime.public_authority import PublicSessionAliasNotFound
from cayu.sessions.fork_workspaces import (
    ForkWorkspaceBranchView,
    ForkWorkspaceChanges,
    ForkWorkspacePublication,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fastapi import APIRouter

    from cayu.applications import CayuApp

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"description": "This server holds no workspace branch for that fork."},
    409: {"description": "The fork is running or its branch has ended."},
}
# Typed values and digests; every other string is redacted like other session fields.
_UNREDACTED = frozenset(
    {
        "status",
        "lifecycle_status",
        "operation",
        "branch_id",
        "baseline_revision",
        "change_set_digest",
        "before_sha256",
        "after_sha256",
    }
)


class ForkWorkspaceBranches(BaseModel):
    model_config = ConfigDict(extra="forbid")

    branches: list[ForkWorkspaceBranchView]


class PublishForkWorkspaceBody(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    change_set_digest: str = Field(
        min_length=1,
        max_length=128,
        description="The digest `GET .../fork-workspace` returned for the changes to publish.",
    )


def register_fork_workspace_routes(
    router: APIRouter, *, mutation_router: APIRouter, cayu_app: CayuApp, protected: list[Any]
) -> None:
    redact = cayu_app.redact_json

    async def answer(call: Callable[[], Awaitable[BaseModel]], response: Response) -> Any:
        response.headers["Cache-Control"] = "private, no-store"
        try:
            result = await call()
        except (KeyError, PublicSessionAliasNotFound):
            raise HTTPException(status_code=404, detail="Fork workspace not found") from None
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=redact(str(exc))) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=redact(str(exc))) from None
        payload = _redacted(result.model_dump(mode="json"), redact)
        return type(result).model_validate(payload)

    @router.get(
        "/fork-workspaces",
        response_model=ForkWorkspaceBranches,
        dependencies=protected,
        summary="List the isolated fork workspace branches this server holds",
    )
    async def list_fork_workspaces(response: Response):
        async def call() -> ForkWorkspaceBranches:
            branches = await cayu_app.list_fork_workspace_branches()
            return ForkWorkspaceBranches(branches=list(branches))

        return await answer(call, response)

    @router.get(
        "/sessions/{session_id}/fork-workspace",
        response_model=ForkWorkspaceChanges,
        dependencies=protected,
        responses=_RESPONSES,
        summary="Read the paths an isolated fork changed and the digest naming them",
    )
    async def read_fork_workspace(session_id: NonBlankString, response: Response):
        return await answer(lambda: cayu_app.read_fork_workspace_changes(session_id), response)

    @mutation_router.post(
        "/sessions/{session_id}/fork-workspace/publish",
        response_model=ForkWorkspacePublication,
        dependencies=protected,
        responses=_RESPONSES,
        summary="Publish exactly the named change set of a fork to its source workspace",
    )
    async def publish_fork_workspace(
        session_id: NonBlankString, body: PublishForkWorkspaceBody, response: Response
    ):
        """Only a `committed` status changed the source; any other left it unchanged."""

        return await answer(
            lambda: cayu_app.publish_fork_workspace(
                session_id, change_set_digest=body.change_set_digest
            ),
            response,
        )

    @mutation_router.post(
        "/sessions/{session_id}/fork-workspace/discard",
        response_model=ForkWorkspaceBranchView,
        dependencies=protected,
        responses=_RESPONSES,
        summary="Roll back a fork's workspace branch without changing its source",
    )
    async def discard_fork_workspace(session_id: NonBlankString, response: Response):
        return await answer(lambda: cayu_app.discard_fork_workspace(session_id), response)


def _redacted(value: Any, redact: Callable[[Any], Any], key: str | None = None) -> Any:
    if type(value) is str:
        return value if key in _UNREDACTED else redact(value)
    if type(value) is list:
        return [_redacted(item, redact, key) for item in value]
    if type(value) is dict:
        return {name: _redacted(item, redact, name) for name, item in value.items()}
    return value
