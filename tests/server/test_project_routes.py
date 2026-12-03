"""`GET {api}/project-routes`: an OpenAPI description of the routes that aren't Cayu's."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from cayu import CayuApp
from cayu.server import OpenAccess, ServerConfig, create_server, mount_cayu

_LOOPBACK: dict[str, Any] = {"base_url": "http://127.0.0.1", "client": ("127.0.0.1", 50000)}


class Run(BaseModel):
    id: int
    state: str


def _project_router() -> APIRouter:
    router = APIRouter(prefix="/app")

    @router.get("/runs/{run_id}", summary="Read a run")
    async def read_run(run_id: int) -> Run:
        """The run and the state it is in."""

        return Run(id=run_id, state="queued")

    @router.post("/runs/{run_id}/retry")
    async def retry_run(run_id: int) -> Run:
        return Run(id=run_id, state="queued")

    @router.get("/internal", include_in_schema=False)
    async def internal() -> dict[str, str]:
        return {}

    return router


def test_a_created_server_describes_the_projects_routes_and_none_of_cayus() -> None:
    server = create_server(CayuApp(enable_logging=False), config=ServerConfig.local_development())
    server.include_router(_project_router())

    answer = TestClient(server, **_LOOPBACK).get("/api/project-routes")

    assert answer.status_code == 200
    assert answer.headers["cache-control"] == "private, no-store"
    document = answer.json()
    assert document["info"]["title"] == server.title
    assert {path: sorted(operations) for path, operations in document["paths"].items()} == {
        "/app/runs/{run_id}": ["get"],
        "/app/runs/{run_id}/retry": ["post"],
    }
    read = document["paths"]["/app/runs/{run_id}"]["get"]
    assert read["summary"] == "Read a run"
    assert read["description"] == "The run and the state it is in."
    assert read["parameters"][0]["name"] == "run_id"
    assert read["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/Run"
    }
    assert document["components"]["schemas"]["Run"]["required"] == ["id", "state"]


def test_a_server_with_no_routes_of_its_own_describes_none() -> None:
    server = create_server(CayuApp(enable_logging=False), config=ServerConfig.local_development())

    assert TestClient(server, **_LOOPBACK).get("/api/project-routes").json()["paths"] == {}


def test_a_host_application_is_described_whenever_its_routes_were_added() -> None:
    host = FastAPI(title="Orders")

    @host.get("/orders")
    async def orders() -> list[int]:
        return []

    mount_cayu(
        host,
        CayuApp(enable_logging=False),
        access=OpenAccess(trusted_local_development=True),
        dashboard=False,
    )
    host.include_router(_project_router())

    document = TestClient(host, **_LOOPBACK).get("/cayu/api/project-routes").json()

    assert document["info"]["title"] == "Orders"
    assert sorted(document["paths"]) == [
        "/app/runs/{run_id}",
        "/app/runs/{run_id}/retry",
        "/orders",
    ]
