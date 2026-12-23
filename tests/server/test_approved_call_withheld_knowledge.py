"""Approving a call that rests on knowledge the approver may not see."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from tests.core.test_knowledge_approved_call_check import _after_the_approval_read, _refunds
from tests.server.test_inbox_knowledge_relied_on import (
    ALL_WITHHELD,
    _flag,
    _headers,
    _only,
    _Roles,
    _shared,
    _start_flagged,
)
from tests.server.test_server_inbox import _portal

from cayu.events import EventType
from cayu.knowledge._approved_call_check import (
    KNOWLEDGE_CHANGED_ERROR,
    KNOWLEDGE_CHECK_INCOMPLETE_FIELD,
    KNOWLEDGE_COVERAGE_CHECKPOINT_KEY,
)
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.server import ServerConfig, create_server

ROUTES = ("inbox", "resolve")
SEES_ALL_KINDS = _only("approval", "knowledge", "notice")


async def _flag_since(work) -> None:
    """A doubt nobody was shown when the call was approved."""

    await raise_knowledge_flag(
        work.app.notice_store,
        KnowledgeRevisionRef(entry_id="guidance", revision=1),
        "since-approved",
        "Raised after the approval",
        store_id=await work.knowledge.read_store_identity(),
    )


class Approved:
    """One approval over HTTP, and what the approver can read of the session after it."""

    def __init__(self, work, *, route, role="admin", rule=None, prepare=_start_flagged):
        config = ServerConfig.protected(_Roles())
        headers = _headers(role)
        with TestClient(create_server(work.app, config=config, inbox_access=rule)) as client:
            portal = _portal(client)
            portal.call(prepare, work)
            [item] = client.get("/api/inbox", params={"kind": "approval"}, headers=headers).json()[
                "items"
            ]
            self.card = client.get(f"/api/inbox/{item['id']}", headers=headers).json()[
                "knowledge_relied_on"
            ]
            self.card.pop("digest")
            if route == "inbox":
                answer = client.post(
                    f"/api/inbox/{item['id']}/settle",
                    json={"decision": "approve"},
                    headers=headers,
                )
            else:
                action = portal.call(work.waiting)
                answer = client.post(
                    "/api/tool-approvals/resolve",
                    json={
                        "session_id": item["session_id"],
                        "approval_id": action.approval_id,
                        "tool_round_id": action.round_id,
                        "tool_call_id": action.tool_call_id,
                        "decision": "approve",
                    },
                    headers=headers,
                )
            assert answer.status_code == 200, answer.text
            for _ in range(200):
                refunds = portal.call(_refunds, work)
                if refunds:
                    break
                portal.call(asyncio.sleep, 0.05)
            [self.terminal] = refunds
            session = f"/api/sessions/{item['session_id']}"
            reads = [
                client.get(f"{session}/{part}", headers=headers)
                for part in ("events", "transcript", "tool-calls", "state")
            ]
            reads.append(client.get(f"/api/inbox/{item['id']}", headers=headers))
            assert {
                str(read.url): read.status_code for read in reads if read.status_code != 200
            } == {}
            self.readable = answer.text + "".join(read.text for read in reads)
            checkpoint = portal.call(work.sessions.load_checkpoint, "work")
            self.coverage = checkpoint[KNOWLEDGE_COVERAGE_CHECKPOINT_KEY]

    @property
    def incomplete(self):
        return self.terminal.payload.get(KNOWLEDGE_CHECK_INCOMPLETE_FIELD)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("named", [True, False])
def test_a_doubt_the_approver_cant_see_is_covered_and_the_call_is_marked(route, named) -> None:
    async def prepare(work):
        await work.start()
        await _flag(work, named=named)

    approved = Approved(_shared(), route=route, rule=_only("approval"), prepare=prepare)
    assert approved.card == ALL_WITHHELD
    assert approved.terminal.type is EventType.TOOL_CALL_COMPLETED
    # Nothing but that: a flag without a store would otherwise tell of itself.
    assert approved.incomplete == ["withheld_from_approver"]
    assert [doubt["doubt"] for doubt in approved.coverage["covered"]] == ["flag:wrong"]
    assert (approved.coverage["approver_limited"], approved.coverage["withheld"]) == (True, True)
    assert "flag:wrong" not in approved.readable
    assert "flag_store_unnamed" not in approved.readable


@pytest.mark.parametrize("route", ROUTES)
def test_a_hidden_doubt_raised_after_the_approval_stops_the_call_unnamed(route) -> None:
    work = _shared()
    _after_the_approval_read(work, _flag_since)
    approved = Approved(work, route=route, role="member", rule=_only("approval"))
    result = approved.terminal.payload["result"]
    assert approved.terminal.type is EventType.TOOL_CALL_FAILED
    assert result["structured"] == {"error": KNOWLEDGE_CHANGED_ERROR, "executed": False}
    assert approved.incomplete == ["withheld_from_approver"]
    # They may read the session: neither the doubt nor what it is about is in it.
    assert KNOWLEDGE_CHANGED_ERROR in approved.readable
    assert "since-approved" not in approved.readable
    assert "guidance@1" not in json.dumps(result)


def test_a_limited_approver_who_saw_it_all_isnt_told_of_a_later_doubt() -> None:
    """Whether they may see a notice raised since isn't known when the call runs."""

    async def unnamed_flag(work):
        await _flag(work, named=False)
        await _flag_since(work)

    async def prepare(work):
        await work.start()

    work = _shared()
    _after_the_approval_read(work, unnamed_flag)
    approved = Approved(work, route="inbox", rule=SEES_ALL_KINDS, prepare=prepare)
    assert approved.card["withheld"] is False
    assert approved.terminal.payload["result"]["structured"]["error"] == KNOWLEDGE_CHANGED_ERROR
    assert (approved.coverage["approver_limited"], approved.coverage["withheld"]) == (True, False)
    assert approved.incomplete is None
    assert "since-approved" not in approved.readable


def test_a_limited_approver_who_saw_it_all_leaves_no_mark() -> None:
    approved = Approved(_shared(), route="inbox", role="member")
    assert approved.card["withheld"] is False
    assert approved.terminal.type is EventType.TOOL_CALL_COMPLETED
    assert approved.incomplete is None


@pytest.mark.parametrize("route", ROUTES)
def test_an_approver_with_full_access_leaves_no_mark_and_is_told_the_doubt(route) -> None:
    approved = Approved(_shared(), route=route)
    assert approved.terminal.type is EventType.TOOL_CALL_COMPLETED
    assert approved.incomplete is None
    assert (approved.coverage["approver_limited"], approved.coverage["withheld"]) == (False, False)

    work = _shared()
    _after_the_approval_read(work, _flag_since)
    stopped = Approved(work, route=route)
    [doubt] = stopped.terminal.payload["result"]["structured"]["knowledge_in_doubt"]
    assert doubt["doubt"] == "flag:since-approved"


def test_when_the_approvers_access_cant_be_read_the_call_is_marked(monkeypatch) -> None:
    from cayu.server import _inbox_reliance

    work = _shared()
    view = _inbox_reliance._limited_view
    approving = False

    async def down(*args):
        if approving:
            raise ConnectionError("down")
        return await view(*args)

    async def approve_now(work):
        await _start_flagged(work)
        read = work.app._recovery_coordinator.approval_knowledge

        async def reading(*approval):
            nonlocal approving
            approving = True
            try:
                return await read(*approval)
            finally:
                approving = False

        work.app._recovery_coordinator.approval_knowledge = reading

    monkeypatch.setattr(_inbox_reliance, "_limited_view", down)
    approved = Approved(work, route="inbox", role="member", prepare=approve_now)
    assert approved.terminal.type is EventType.TOOL_CALL_COMPLETED
    assert approved.incomplete == ["withheld_from_approver"]
