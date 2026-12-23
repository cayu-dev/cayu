"""A waiting approval's own inbox read says what kept knowledge it rests on."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import aclosing

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from tests.core.test_knowledge_reliance import READ, REFUND, SCOPE, Work, _scripted
from tests.server.test_server_inbox import _as, _authenticate, _portal

from cayu import Message, RunRequest
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
from cayu.messages import MessageRole
from cayu.notices import InMemoryNoticeStore
from cayu.server import ServerConfig, create_server
from cayu.server.auth import AuthContext
from cayu.server.inbox import KNOWLEDGE_SEEN_PATTERN
from cayu.server.proxy_identity import ControlPlaneRoles
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore


def test_the_item_read_on_its_own_shows_the_knowledge_and_the_list_never_does() -> None:
    work = Work(InMemorySessionStore(), [READ, REFUND], notices=InMemoryNoticeStore())
    config = ServerConfig.protected(_authenticate)
    with TestClient(create_server(work.app, config=config)) as client:
        portal = _portal(client)
        portal.call(work.start)
        store_id = portal.call(work.knowledge.read_store_identity)
        portal.call(
            raise_knowledge_flag,
            work.app.notice_store,
            KnowledgeRevisionRef(entry_id="guidance", revision=1),
            "wrong",
            "The discount ended",
        )
        listed = client.get("/api/inbox", params={"kind": "approval"}, headers=_as("signer"))
        assert listed.status_code == 200, listed.text
        [item] = listed.json()["items"]
        assert "knowledge_relied_on" not in item
        state = client.get(f"/api/inbox/{item['id']}", headers=_as("signer"))
        assert state.status_code == 200, state.text
        relied = state.json()["knowledge_relied_on"]
    assert relied["in_doubt"] is True
    # The flag names no store, so the answer may be incomplete, and says so.
    assert (relied["complete"], relied["incomplete_because"]) == (False, ["flag_store_unnamed"])
    [revision] = relied["revisions"]
    assert revision == {
        "entry_id": "guidance",
        "revision": 1,
        "store_id": store_id,
        "shown_as": ["text"],
        "state": "current",
        "current_revision": 1,
        "flags": ["wrong"],
        "in_doubt": True,
    }
    assert relied["withheld"] is False


READ_LEGAL = ("read_knowledge", {"entry_id": "legal-hold"})
#: What a caller gets who may see none of it: nothing about what is held back.
ALL_WITHHELD = {
    "revisions": [],
    "in_doubt": False,
    "complete": False,
    "incomplete_because": ["withheld"],
    "withheld": True,
}


class _Roles:
    """The person and role each request names, under a role policy."""

    control_plane_roles = ControlPlaneRoles()

    def __call__(self, request: Request) -> AuthContext:
        return AuthContext(
            subject=request.headers["x-person"], claims={"role": request.headers["x-role"]}
        )


def _headers(role: str) -> dict[str, str]:
    return {"x-person": "pat", "x-role": role}


def _shared(calls=(READ, REFUND), *, respond=None, **options) -> Work:
    """An app whose own store, which its knowledge routes read, is its environment's."""

    knowledge = InMemoryKnowledgeStore(access_scope=SCOPE)
    return Work(
        InMemorySessionStore(),
        list(calls),
        knowledge=knowledge,
        respond=respond,
        notices=InMemoryNoticeStore(),
        knowledge_store=knowledge,
        knowledge_access_scope=SCOPE,
        **options,
    )


async def _flag(work: Work, entry_id: str = "guidance", *, named: bool = True) -> None:
    await raise_knowledge_flag(
        work.app.notice_store,
        KnowledgeRevisionRef(entry_id=entry_id, revision=1),
        "wrong",
        "The discount ended",
        store_id=await work.knowledge.read_store_identity() if named else None,
    )


async def _retire(work: Work) -> None:
    await work.knowledge.transition_entry_status(
        "guidance",
        expected_revision=1,
        from_status=KnowledgeStatus.ACTIVE,
        to_status=KnowledgeStatus.ARCHIVED,
        access_scope=SCOPE,
    )


def _relied(work: Work, prepare, *, role: str = "admin", rule=None) -> dict:
    """What the waiting call's own inbox read answers this caller."""

    config = ServerConfig.protected(_Roles())
    with TestClient(create_server(work.app, config=config, inbox_access=rule)) as client:
        _portal(client).call(prepare, work)
        listed = client.get("/api/inbox", params={"kind": "approval"}, headers=_headers(role))
        [item] = listed.json()["items"]
        state = client.get(f"/api/inbox/{item['id']}", headers=_headers(role))
        assert state.status_code == 200, state.text
        relied = state.json()["knowledge_relied_on"]
        assert re.fullmatch(KNOWLEDGE_SEEN_PATTERN, relied.pop("digest"))
        return relied


def _only(*kinds: str, entries: tuple[str, ...] | None = None):
    async def rule(person: AuthContext, scope) -> bool:
        return scope.kind in kinds and (
            entries is None or scope.knowledge is None or scope.knowledge.entry_id in entries
        )

    return rule


async def _start_flagged(work: Work) -> None:
    await work.start()
    await _flag(work)


def test_a_caller_with_full_access_sees_all_of_it() -> None:
    relied = _relied(_shared(), _start_flagged)
    assert (relied["withheld"], relied["complete"], relied["in_doubt"]) == (False, True, True)
    assert [(r["entry_id"], r["flags"]) for r in relied["revisions"]] == [("guidance", ["wrong"])]


@pytest.mark.parametrize("named", [True, False])
def test_a_caller_who_sees_only_the_approval_learns_only_that_some_is_withheld(named) -> None:
    async def prepare(work):
        await work.start()
        await _flag(work, named=named)

    assert _relied(_shared(), prepare, rule=_only("approval")) == ALL_WITHHELD


def test_a_caller_who_may_not_see_notices_gets_the_entry_without_its_flags() -> None:
    async def prepare(work):
        await work.start()
        # One that names no store would add a reason of its own, which would tell.
        await _flag(work, named=False)

    relied = _relied(_shared(), prepare, rule=_only("approval", "knowledge"))
    [revision] = relied["revisions"]
    assert (revision["entry_id"], revision["flags"], revision["in_doubt"]) == (
        "guidance",
        [],
        False,
    )
    assert (relied["withheld"], relied["complete"], relied["incomplete_because"]) == (
        True,
        False,
        ["withheld"],
    )
    both = _relied(_shared(), _start_flagged, rule=_only("approval", "knowledge", "notice"))
    assert (both["withheld"], both["revisions"][0]["flags"]) == (False, ["wrong"])


async def _start_with_legal(work: Work) -> None:
    await work.knowledge.create_entry(
        KnowledgeEntry(id="legal-hold", namespace="legal", text="Refunds are on hold.")
    )
    await work.start()
    await _flag(work, "legal-hold")


@pytest.mark.parametrize("limited_by", ["rule", "namespace"])
def test_a_caller_of_one_namespace_sees_only_its_revisions(limited_by) -> None:
    calls = (READ, READ_LEGAL, REFUND)
    if limited_by == "rule":
        rule = _only("approval", "knowledge", "notice", entries=("guidance",))
        relied = _relied(_shared(calls), _start_with_legal, rule=rule)
    else:
        # The knowledge routes serve one namespace, and the role lacks full access.
        work = _shared(calls, knowledge_review_namespace="default")
        relied = _relied(work, _start_with_legal, role="member")
    assert [r["entry_id"] for r in relied["revisions"]] == ["guidance"]
    assert (relied["withheld"], relied["in_doubt"], relied["incomplete_because"]) == (
        True,
        False,
        ["withheld"],
    )
    assert "legal-hold" not in json.dumps(relied)


def test_an_archived_entry_takes_full_access() -> None:
    async def prepare(work):
        await work.start()
        await _retire(work)

    assert _relied(_shared(), prepare, role="member") == ALL_WITHHELD
    [revision] = _relied(_shared(), prepare)["revisions"]
    assert revision["state"] == "retired"
    # While it is active, the same role reads it, as the knowledge routes let it.
    relied = _relied(_shared(), _start_flagged, role="member")
    assert (relied["withheld"], relied["revisions"][0]["flags"]) == (False, ["wrong"])


def test_an_entry_of_a_store_the_knowledge_routes_dont_read_is_withheld() -> None:
    # The app's own store holds an entry of the same id, which the caller may read; the
    # call rests on the environment's.
    own = InMemoryKnowledgeStore(access_scope=SCOPE)
    asyncio.run(own.create_entry(KnowledgeEntry(id="guidance", text="Another note.")))
    work = Work(
        InMemorySessionStore(),
        [READ, REFUND],
        notices=InMemoryNoticeStore(),
        knowledge_store=own,
        knowledge_access_scope=SCOPE,
    )
    assert _relied(work, _start_flagged, role="member") == ALL_WITHHELD


def _child_only_asks(request):
    child = any(
        "child" in (getattr(part, "text", None) or "")
        for message in request.messages
        if message.role == MessageRole.USER
        for part in message.content
    )
    return _scripted([REFUND] if child else [READ, REFUND])(request)


async def _run_child(work: Work) -> None:
    await work.knowledge.create_entry(KnowledgeEntry(id="guidance", text="Give 10%."))
    for session_id, parent in (("parent", None), ("work", "parent")):
        request = RunRequest(
            agent_name="pricing",
            session_id=session_id,
            parent_session_id=parent,
            messages=[Message.text("user", "Refund it, child" if parent else "Refund it")],
        )
        async with aclosing(work.app.run(request)) as stream:
            _ = [event async for event in stream]
    await _flag(work)


def test_what_a_parent_was_shown_is_withheld_from_a_caller_of_the_child() -> None:
    async def child_only(person: AuthContext, scope) -> bool:
        return scope.kind == "approval" and scope.session_id == "work"

    work = _shared(respond=_child_only_asks)
    assert _relied(work, _run_child, rule=child_only) == ALL_WITHHELD


def test_a_member_of_the_scoped_inbox_is_shown_no_knowledge() -> None:
    from tests.server.test_scoped_inbox import PREFIX, People, _authenticate, _subject
    from tests.server.test_scoped_inbox import _as as _member

    from cayu.server.resource_access import create_resource_router

    work = _shared(resource_access_policy=People())

    async def start():
        await work.knowledge.create_entry(
            KnowledgeEntry(id="guidance", text="Give 10%.", labels={"org": "acme"})
        )
        access = await work.app.access("alice")
        request = RunRequest(
            agent_name="pricing",
            session_id="work",
            messages=[Message.text("user", "Refund it")],
            labels={"org": "acme"},
        )
        async for _event in access.run(request):
            pass
        await _flag(work)

    async def from_python(item_id):
        return await (await work.app.access("alice")).inbox.get(item_id)

    server = FastAPI()
    server.include_router(
        create_resource_router(
            work.app,
            authenticate=_authenticate,
            principal_subject=_subject,
            prefix=PREFIX,
            inbox=True,
        )
    )
    with TestClient(server) as client:
        portal = _portal(client)
        portal.call(start)
        [item] = client.get(f"{PREFIX}/inbox", headers=_member("alice")).json()["items"]
        state = client.get(f"{PREFIX}/inbox/{item['id']}", headers=_member("alice"))
        assert state.status_code == 200, state.text
        relied = state.json()["knowledge_relied_on"]
        assert relied.pop("digest")
        assert relied == ALL_WITHHELD
        inbox = portal.call(from_python, item["id"])
        assert inbox.knowledge_relied_on.model_dump(exclude={"digest"}) == ALL_WITHHELD


def test_when_the_callers_access_cant_be_read_everything_is_withheld(monkeypatch) -> None:
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

    work = _shared()

    async def prepare(work):
        await _start_flagged(work)
        read = KnowledgeReviewWorkflow.get_review_entry

        async def down(self, entry_id, **options):
            if self.default_limit == 50:  # The knowledge routes' own workflow.
                raise ConnectionError("down")
            return await read(self, entry_id, **options)

        monkeypatch.setattr(KnowledgeReviewWorkflow, "get_review_entry", down)

    assert _relied(work, prepare, role="member") == ALL_WITHHELD
