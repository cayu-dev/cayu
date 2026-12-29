"""A description of the routes a server serves besides Cayu's own.

An application's own routes (a generated web app's ``/app`` routes, a router named in
``[tool.cayu.serve].routers``, or the host application's routes around ``mount_cayu``) are
described as an OpenAPI document at ``GET {api}/project-routes``, so a person or a tool with
the API can find a route before calling it. Cayu's own routes are described by the server's
contract and are left out.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

from cayu.server._extra import reraise_missing_server_extra

try:
    from fastapi import (
        Request,  # noqa: TC002 - FastAPI resolves endpoint annotations at runtime
        Response,  # noqa: TC002 - FastAPI resolves endpoint annotations at runtime
    )
    from fastapi.openapi.utils import get_openapi
    from fastapi.routing import APIRoute
except ModuleNotFoundError as exc:
    reraise_missing_server_extra(exc)

from cayu.server.auth import AuthContext

if TYPE_CHECKING:
    from fastapi import APIRouter
    from fastapi.params import Depends

_OWN_ROUTES_STATE = "cayu_own_routes"


def claim_cayu_routes(server: Any, *, before: Iterable[Any] = ()) -> None:
    """Record the routes added to ``server`` since ``before`` was read as Cayu's own.

    Whatever isn't claimed is the project's. ``before`` is ``server.routes`` as it was
    when Cayu started adding routes; a server Cayu created has none of its own before.
    """

    earlier = {id(route) for route in before}
    claimed = tuple(getattr(server.state, _OWN_ROUTES_STATE, ()))
    earlier.update(id(route) for route in claimed)
    setattr(
        server.state,
        _OWN_ROUTES_STATE,
        (*claimed, *(route for route in server.routes if id(route) not in earlier)),
    )


def project_routes_openapi(server: Any) -> dict[str, Any]:
    """The OpenAPI document of ``server``'s routes that Cayu didn't add.

    Routes are read when asked for, so one added after Cayu was mounted is included.
    A route its application left out of its schema (``include_in_schema=False``) stays out.
    """

    own = {id(route) for route in getattr(server.state, _OWN_ROUTES_STATE, ())}
    return get_openapi(
        title=server.title,
        version=server.version,
        routes=[
            route
            for route in server.routes
            if isinstance(route, APIRoute) and route.include_in_schema and id(route) not in own
        ],
    )


def register_project_routes(router: APIRouter, *, optional_auth_context: Depends) -> None:
    """Serve the description to every caller the control plane's reads accept."""

    route_auth_context = cast("AuthContext | None", optional_auth_context)

    @router.get(
        "/project-routes",
        description=(
            "Return an OpenAPI document of the routes this server serves besides Cayu's "
            "own: the application's routes, with each one's method, path, summary, "
            "parameters and answer as the application declared them. It describes the "
            "routes; each route still decides who may call it."
        ),
    )
    async def get_project_routes(
        request: Request,
        response: Response,
        auth_context: AuthContext | None = route_auth_context,
    ) -> dict[str, Any]:
        del auth_context
        response.headers["Cache-Control"] = "private, no-store"
        return project_routes_openapi(request.app)
