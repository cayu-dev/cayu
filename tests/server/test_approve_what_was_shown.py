"""An approval that names the knowledge its approver was shown approves only that."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from tests.core.test_knowledge_approved_call_check import _refunds
from tests.core.test_knowledge_reliance import SCOPE
from tests.server.test_inbox_knowledge_relied_on import _flag, _headers, _only, _Roles, _shared
from tests.server.test_scoped_inbox import People
from tests.server.test_server_inbox import _portal

from cayu import EventType, Message, RunRequest
from cayu.knowledge.records import KnowledgeEntry
from cayu.resource_access import ResourceAccessGrant
from cayu.server import ServerConfig, create_server
from cayu.server._inbox_reliance import _shown
from cayu.sessions import PendingActionQuery
from cayu.vaults.redaction import SecretRedactor

ROUTES = ("inbox", "resolve")
DOCS = Path(__file__).parents[2] / "docs" / "inbox.md"


class Waiting:
    """A waiting refund that rests on ``guidance``, and one person's requests about it."""

    def __init__(self, client, work, role: str, begin=None) -> None:
        self.client, self.work, self.headers = client, work, _headers(role)
        self.portal = _portal(client)
        self.portal.call(work.start if begin is None else begin)
        listed = client.get("/api/inbox", params={"kind": "approval"}, headers=self.headers)
        [self.item] = listed.json()["items"]

    def state(self) -> dict:
        answer = self.client.get(f"/api/inbox/{self.item['id']}", headers=self.headers)
        assert answer.status_code == 200, answer.text
        return answer.json()

    def digest(self) -> str:
        return self.state()["knowledge_relied_on"]["digest"]

    def approve(self, route: str, seen: str | None, decision: str = "approve"):
        body: dict = {"decision": decision}
        if seen is not None:
            body["knowledge_seen"] = seen
        path = f"/api/inbox/{self.item['id']}/settle"
        if route == "resolve":
            action = self.portal.call(self.work.waiting)
            path = "/api/tool-approvals/resolve"
            body |= {
                "session_id": self.item["session_id"],
                "approval_id": action.approval_id,
                "tool_round_id": action.round_id,
                "tool_call_id": action.tool_call_id,
            }
        return self.client.post(path, json=body, headers=self.headers)

    def refund(self):
        for _ in range(200):
            refunds = self.portal.call(_refunds, self.work)
            if refunds:
                [refund] = refunds
                return refund
            self.portal.call(asyncio.sleep, 0.05)
        raise AssertionError("The approved call never ended.")


@pytest.fixture
def waiting():
    clients = []

    def start(role: str = "admin", rule=None, work=None, begin=None) -> Waiting:
        work = work or _shared()
        config = ServerConfig.protected(_Roles())
        client = TestClient(create_server(work.app, config=config, inbox_access=rule))
        clients.append(client)
        client.__enter__()
        return Waiting(client, work, role, begin)

    yield start
    for client in clients:
        client.__exit__(None, None, None)


@pytest.mark.parametrize("role", ["admin", "member"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_doubt_raised_since_the_card_was_read_refuses_the_approval(waiting, route, role) -> None:
    call = waiting(role)
    seen = call.digest()
    call.portal.call(_flag, call.work)

    refused = call.approve(route, seen)
    assert refused.status_code == 409, refused.text
    detail = refused.json()["detail"]
    assert detail["code"] == "knowledge_changed"
    assert "Nothing was approved" in detail["message"]
    if route == "inbox":
        assert detail["item"]["status"] == "pending"
    # Nothing was approved: the call still waits, and nothing ran.
    assert call.state()["status"] == "pending"
    assert call.portal.call(_refunds, call.work) == []

    now = call.digest()
    assert now != seen
    assert call.approve(route, now).status_code == 200
    assert call.refund().type is EventType.TOOL_CALL_COMPLETED


@pytest.mark.parametrize("route", ROUTES)
def test_the_same_knowledge_is_approved_and_naming_none_compares_nothing(waiting, route) -> None:
    unchanged = waiting()
    seen = unchanged.digest()
    assert unchanged.digest() == seen
    assert unchanged.approve(route, seen).status_code == 200
    assert unchanged.refund().type is EventType.TOOL_CALL_COMPLETED

    unnamed = waiting()
    unnamed.portal.call(_flag, unnamed.work)
    assert unnamed.approve(route, None).status_code == 200
    assert unnamed.refund().type is EventType.TOOL_CALL_COMPLETED


@pytest.mark.parametrize("route", ROUTES)
def test_a_session_known_by_its_public_name_is_compared_as_any_other(
    waiting, route, monkeypatch
) -> None:
    # A generated id that holds a secret leaves the application only under a public name.
    monkeypatch.setattr("cayu.applications.uuid4", lambda: UUID("feedface" + uuid4().hex[8:]))
    work = _shared(secret_redactor=SecretRedactor("feedface"))
    own: list[str] = []

    async def begin() -> None:
        entry = KnowledgeEntry(id="guidance", text="Give 10%.")
        await work.knowledge.create_entry(entry, access_scope=SCOPE)
        request = RunRequest(agent_name="pricing", messages=[Message.text("user", "Refund it")])
        async for _event in work.app.run(request):
            pass
        own.append((await pending()).session.id)

    async def pending():
        [action] = (await work.sessions.query_pending_actions(PendingActionQuery())).actions
        return action

    work.waiting = pending
    call = waiting(work=work, begin=begin)
    assert call.item["session_id"] != own[0]
    seen = call.digest()
    call.portal.call(_flag, work)
    assert call.approve(route, seen).status_code == 409
    approved = call.approve(route, call.digest())
    assert approved.status_code == 200, approved.text


def test_a_change_the_approver_cant_see_doesnt_refuse_or_tell_them(waiting) -> None:
    call = waiting(rule=_only("approval"))
    seen = call.digest()
    call.portal.call(_flag, call.work)
    assert call.digest() == seen
    assert call.approve("inbox", seen).status_code == 200
    assert call.refund().type is EventType.TOOL_CALL_COMPLETED


@pytest.mark.parametrize("route", ROUTES)
def test_the_card_is_read_again_with_the_approvers_access_not_the_sessions(waiting, route) -> None:
    people = People()
    work = _shared(resource_access_policy=people)

    async def run_as_alice() -> None:
        await work.knowledge.create_entry(
            KnowledgeEntry(id="guidance", text="Give 10%.", labels={"org": "acme"})
        )
        request = RunRequest(
            agent_name="pricing",
            session_id="work",
            messages=[Message.text("user", "Refund it")],
            labels={"org": "acme"},
        )
        async for _event in (await work.app.access("alice")).run(request):
            pass

    call = waiting(work=work, begin=run_as_alice)
    seen = call.digest()
    # Whoever the session runs for loses the note, and still runs.
    member = people.scopes["alice"]
    people.scopes["alice"] = ResourceAccessGrant(sessions=member, tasks=member, artifacts=member)
    assert call.digest() == seen
    approved = call.approve(route, seen)
    assert approved.status_code == 200, approved.text

    changed = waiting()
    seen = changed.digest()
    changed.portal.call(_flag, changed.work)
    assert changed.approve(route, seen).status_code == 409


@pytest.mark.parametrize("route", ROUTES)
def test_when_the_knowledge_cant_be_read_the_approval_is_refused(
    waiting, route, monkeypatch
) -> None:
    from cayu.server import _inbox_reliance

    call = waiting()
    seen = call.digest()

    async def down(*args, **kwargs):
        raise ConnectionError("down")

    with monkeypatch.context() as patch:
        patch.setattr(_inbox_reliance, "knowledge_relied_on", down)
        assert call.approve(route, seen).status_code == 409
    assert call.state()["status"] == "pending"
    assert call.approve(route, seen).status_code == 200


@pytest.mark.parametrize("route", ROUTES)
def test_only_an_approval_carries_it_and_only_a_digest_is_taken(waiting, route) -> None:
    call = waiting()
    assert call.approve(route, call.digest(), decision="deny").status_code == 422
    assert call.approve(route, "what I saw").status_code == 422
    assert call.state()["status"] == "pending"


@pytest.mark.parametrize("route", ROUTES)
def test_a_digest_of_a_call_without_a_record_approves_nothing(waiting, route, monkeypatch) -> None:
    from cayu.knowledge import _approved_call_check
    from cayu.server import _inbox_reliance

    call = waiting()
    seen = call.digest()

    async def no_record(*args, **kwargs):
        return None

    with monkeypatch.context() as patch:
        patch.setattr(_approved_call_check, "knowledge_relied_on", no_record)
        patch.setattr(_inbox_reliance, "knowledge_relied_on", no_record)
        assert call.approve(route, seen).status_code == 409
    assert call.state()["status"] == "pending"


def test_the_order_stores_answered_in_isnt_a_change() -> None:
    def shown(*revisions, because):
        return _shown(
            revisions=list(revisions), in_doubt=True, complete=False, incomplete_because=because
        ).digest

    def revision(entry_id, flags):
        return {
            "entry_id": entry_id,
            "revision": 1,
            "store_id": "s",
            "shown_as": ["text"],
            "state": "current",
            "current_revision": 1,
            "flags": flags,
            "in_doubt": True,
        }

    first = shown(revision("a", ["x", "y"]), revision("b", []), because=["p", "q"])
    assert first == shown(revision("b", []), revision("a", ["y", "x"]), because=["q", "p"])
    assert first != shown(revision("a", ["x"]), revision("b", []), because=["p", "q"])


def test_the_documented_search_finds_the_waiting_call_that_rests_on_a_revision(waiting) -> None:
    [code] = re.findall(
        r"```python\n(from cayu\.knowledge\.reliance.*?)```", DOCS.read_text(), re.S
    )
    names: dict = {}
    exec(code, names)
    call = waiting()

    store_id = call.portal.call(call.work.knowledge.read_store_identity)

    def found(entry_id: str, revision: int, store_id: str = store_id):
        rests, may_rest = call.portal.call(
            names["waiting_on"], call.work.app, store_id, entry_id, revision
        )
        return [action.session.id for action in rests], len(may_rest)

    assert found("guidance", 1) == (["work"], 0)
    assert found("guidance", 2) == ([], 0)
    assert found("another", 1) == ([], 0)
    # The same id and revision in another store is another note.
    assert found("guidance", 1, "f" * 32) == ([], 0)
