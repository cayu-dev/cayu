"""`cayu cloud agent routes`: the routes an Agent serves of its own, before calling one.

The Agent's Cayu describes its application's routes as an OpenAPI document
(``GET {api}/project-routes``). This command reads it as the person signed in to Cayu Cloud,
through the same short Agent sign-in as ``cayu cloud agent call``, or with the Agent's operator
login when Cloud opens no person's sign-in on it (an API key, an Agent on its own sign-in). It
prints one line per route: its method and path, whether it reads or writes, and its summary.
The JSON envelope (``--json``) carries the whole document, for a tool that builds calls from it.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from cayu.cli._cloud_agent_api import CayuApiError, cloud_agent_api, cloud_agent_person_api
from cayu.cli._cloud_agent_call import METHODS, AgentSignIn, sign_in_not_offered
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_settings import _cell, _table

if TYPE_CHECKING:
    from cayu.cli._cloud_api import CloudApiClient

#: HTTP's safe methods (RFC 9110, section 9.2.1), which don't ask the Agent to change anything.
_READS = frozenset({"GET", "HEAD"})
#: `CayuApi`'s categories for a route no path under the Agent's address answers.
_ROUTE_MISSING = frozenset({"unsupported", "not_served"})
_NOT_DESCRIBED = (
    "The Agent doesn't describe its routes: its Cayu is older than this CLI, or its web "
    "process doesn't serve Cayu's API. Deploy it on a Cayu that serves GET /api/project-routes."
)


def add_routes_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    routes = actions.add_parser(
        "routes",
        help="List the routes an Agent serves of its own.",
        description=(
            "List the Agent's own routes, such as its web app's /app routes, as its "
            "application declares them: method, path, whether the route reads or writes, "
            "and its summary. Call one with `cayu cloud agent call`. Reads as you when "
            "Cayu Cloud signs you in to the Agent, and with the Agent's operator login "
            "otherwise. --json prints the Agent's whole OpenAPI document, with each "
            "route's parameters and answer."
        ),
    )
    routes.add_argument("--application", required=True, help=APPLICATION_HELP)
    routes.add_argument(
        "--json",
        action="store_true",
        help="Print the JSON envelope, with the Agent's OpenAPI document.",
    )
    routes.set_defaults(_cloud_render=render_routes)


def routes_command(*, client: CloudApiClient, application_id: str) -> dict[str, Any]:
    """Run ``cayu cloud agent routes`` on the Agent ``application_id``."""

    sign_in: AgentSignIn | None
    try:
        sign_in = AgentSignIn(client, application_id)
    except CloudApiError as exc:
        if sign_in_not_offered(exc) is None:
            raise
        # No person's sign-in on this Agent (an API key, or an Agent on its own sign-in):
        # read as its operator, as the session commands do.
        sign_in = None
    role = None if sign_in is None else sign_in.role
    try:
        api = (
            cloud_agent_api(client, application_id)
            if sign_in is None
            else cloud_agent_person_api(client, application_id, sign_in)
        )
        try:
            document = api.get("/project-routes", resource="the Agent's routes")
        finally:
            api.close()
    except CayuApiError as exc:
        message = _NOT_DESCRIBED if exc.category in _ROUTE_MISSING else str(exc)
        raise CloudApiError(exc.category, message, status_code=exc.status_code) from None
    finally:
        if sign_in is not None:
            sign_in.close()
    if not isinstance(document, Mapping) or not isinstance(document.get("paths"), Mapping):
        raise CloudApiError(
            "api_response_invalid", "The Agent's description of its routes isn't usable."
        )
    return {
        "operation": "agent.routes",
        "application_id": application_id,
        "role": role,
        "result": {"routes": _routes(document["paths"]), "openapi": dict(document)},
    }


def _routes(paths: Mapping[str, Any]) -> list[dict[str, Any]]:
    routes = []
    for path, operations in paths.items():
        if not isinstance(operations, Mapping):
            continue
        for method in METHODS:
            operation = operations.get(method.lower())
            if isinstance(operation, Mapping):
                routes.append(
                    {
                        "method": method,
                        "path": path,
                        "access": "read" if method in _READS else "write",
                        "summary": operation.get("summary"),
                    }
                )
    return routes


def render_routes(outcome: dict[str, Any]) -> str | None:
    routes = outcome["result"]["routes"]
    if not routes:
        return f"{outcome['application_id']} serves no routes of its own."
    return "\n".join(
        _table(
            ("METHOD", "PATH", "ACCESS", "SUMMARY"),
            [
                (route["method"], _cell(route["path"]), route["access"], _cell(route["summary"]))
                for route in routes
            ],
        )
    )
