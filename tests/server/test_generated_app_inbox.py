"""The generated `/app/overview` and `/app/inbox` over Cayu's real inbox routes.

They cover the whole application, and show a person only what Cayu's inbox access rule
lets that person see.
"""

from __future__ import annotations

import importlib
import sys

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI, Request  # noqa: TC002 - FastAPI reads the annotations
from fastapi.testclient import TestClient
from tests.server.test_server_inbox import _app, _as, _authenticate, _pause, _portal

from cayu.cli.scaffold_app_routes import app_route_files
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore
from cayu.server import ServerConfig, create_server
from cayu.storage import InMemoryKnowledgeStore


@pytest.fixture
def generated(tmp_path, monkeypatch):
    """The generated route package, importable as the project imports it."""

    for relative, content in app_route_files().items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    for package in ("integrations", "integrations/http"):
        (tmp_path / package / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    yield importlib.import_module("integrations.http.generated")
    for name in [name for name in sys.modules if name.split(".")[0] == "integrations"]:
        del sys.modules[name]


async def _no_bystanders(person, item) -> bool:
    return person.subject != "bystander"


def _server(generated, *, inbox_access=None) -> tuple[FastAPI, object]:
    scope = KnowledgeAccessScope.privileged()
    proposal = KnowledgeEntry(
        id="proposal", title="Ship on Fridays", text="No.", status=KnowledgeStatus.PENDING
    )
    app = _app(
        notice_store=InMemoryNoticeStore(),
        knowledge_store=InMemoryKnowledgeStore([proposal], access_scope=scope),
        knowledge_access_scope=scope,
    )
    options = {} if inbox_access is None else {"inbox_access": inbox_access}
    server = create_server(app, config=ServerConfig.protected(_authenticate), **options)

    async def person(request: Request):
        subject = _authenticate(request).subject
        return generated.Person(subject=subject, role="member", may_decide=True, may_change=False)

    async def metrics(_context):
        return []

    server.include_router(
        generated.build_generated_router(
            app, person=person, application="example", overview_metrics=metrics
        ),
        prefix="/app",
    )
    return server, app


def _fill(client, app) -> None:
    _pause(client, app, "primary-session", "asker")
    _pause(client, app, "specialist-session", "approver")

    async def raise_notice() -> None:
        await app.raise_notice(
            "nightly-scan", title="The nightly scan failed", text="Disk full.", role="analyst"
        )

    _portal(client).call(raise_notice)


def test_every_agents_items_proposals_and_notices_are_listed_and_counted(generated) -> None:
    server, app = _server(generated)
    with TestClient(server) as client:
        _fill(client, app)
        inbox = client.get("/app/overview", headers=_as("signer")).json()["inbox"]
        assert inbox["total"] == 4 and inbox["unavailable"] is None
        assert {row["label"]: row["count"] for row in inbox["by_kind"]} == {
            "Approvals": 1,
            "Questions": 1,
            "Knowledge proposals": 1,
            "Notices": 1,
        }

        for role, found in (("analyst", 1), ("trader", 0)):
            of_role = client.get(f"/app/inbox?role={role}", headers=_as("signer")).json()["items"]
            counted = client.get(f"/app/inbox/counts?role={role}", headers=_as("signer")).json()
            assert len(of_role) == counted["total_count"] == found

        listed = client.get("/app/inbox?kind=notice", headers=_as("signer")).json()["items"]
        assert [item["kind"] for item in listed] == ["notice"]
        settled = client.post(
            f"/app/inbox/{listed[0]['id']}/settle",
            json={"decision": "acknowledge"},
            headers=_as("signer"),
        )
        assert settled.status_code == 200, settled.text

        # One agent's items, on request.
        only = client.get("/app/inbox?agent_name=approver", headers=_as("signer")).json()["items"]
        assert [item["kind"] for item in only] == ["approval"]


def test_the_access_rule_hides_the_same_items_as_on_cayus_own_inbox(generated) -> None:
    server, app = _server(generated, inbox_access=_no_bystanders)
    with TestClient(server) as client:
        _fill(client, app)
        seen, cursor = [], None
        while True:
            query = {} if cursor is None else {"cursor": cursor}
            page = client.get("/app/inbox", params=query, headers=_as("signer")).json()
            seen += page["items"]
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert {item["kind"] for item in seen} == {"approval", "question", "knowledge", "notice"}

        hidden = client.get("/app/inbox", headers=_as("bystander")).json()
        assert hidden["items"] == []
        inbox = client.get("/app/overview", headers=_as("bystander")).json()["inbox"]
        assert inbox["by_kind"] == [] and "only part" in inbox["unavailable"]
        for item in seen:
            refused = client.post(
                f"/app/inbox/{item['id']}/settle",
                json={"decision": "approve"},
                headers=_as("bystander"),
            )
            assert refused.status_code == 404, refused.text
