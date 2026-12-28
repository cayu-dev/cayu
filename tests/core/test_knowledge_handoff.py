"""Pending knowledge and notices handed to an attention receiver that takes them."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from tests.core.test_knowledge_maintenance_persistence import (
    _decision,
    rejections_leave_the_replacement_pending,
)
from tests.core.test_knowledge_merge_review import _merge

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.evals import ScriptedModelProvider
from cayu.human_attention_handoff import (
    MAX_OBSERVATIONS,
    HumanAttentionHandoff,
    HumanAttentionHandoffError,
    HumanAttentionReceiver,
)
from cayu.knowledge.maintenance_contracts import KnowledgeMaintenanceDecisionKind
from cayu.knowledge.records import KnowledgeActorType, KnowledgeEntry, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelStreamEvent
from cayu.server import DashboardConfig, ServerConfig, create_server
from cayu.sessions._inbox_item_ids import inbox_knowledge_item_id
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.tasks import TaskCreate, complete_managed_task, run_task_worker_until_idle
from cayu.tasks.memory import InMemoryTaskStore

pytestmark = pytest.mark.anyio

SCOPE = KnowledgeAccessScope.privileged()


class Receiver:
    """What docs/runtime-contracts.md asks of a receiver that takes knowledge."""

    def __init__(self, **takes: bool) -> None:
        self.takes = takes or {"knowledge": True}
        self.newest: int | None = None
        self.complete: int | None = None
        self.version: str | None = None
        self.held: dict[str, int] = {}
        self.calls: list[str] = []
        self.knowledge: list[dict[str, Any]] = []
        self.notices: list[dict[str, Any]] = []
        self.issues: list[list[str]] = []
        self.down = False

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.rsplit("/", 1)[-1]
        self.calls.append(path)
        if self.down:
            raise httpx.ConnectError("receiver down", request=request)
        if path == "state":
            return httpx.Response(
                200,
                json={
                    "scan_cursor": None,
                    "knowledge_sequence": self.complete,
                    "knowledge_version": self.version,
                    "knowledge_newest": self.newest,
                    **self.takes,
                },
            )
        if path == "references":
            return httpx.Response(200, json={"items": [], "next_after": None})
        body = json.loads(request.content)
        if path == "notices":
            self.notices.append(body)
        elif path == "reconciliations":
            self.issues.append(body["issues"])
        elif path == "knowledge":
            self.knowledge.append(body)
            self.take(body)
        return httpx.Response(200, json={"verify": []})

    def take(self, body: dict[str, Any]) -> None:
        sequence = body["sequence"]
        if body["replaces"] is not None and body["replaces"] == self.newest:
            self.held = dict.fromkeys(self.held, -1)
            self.complete = self.version = None
        elif self.newest is not None and sequence < self.newest:
            return
        self.newest = sequence
        self.held |= {item["item_id"]: sequence for item in body["proposals"]}
        if body["complete"]:
            self.held = {key: at for key, at in self.held.items() if at >= sequence}
            self.complete, self.version = sequence, body["version"]


def handoff_to(receiver: Receiver) -> HumanAttentionHandoff:
    return HumanAttentionHandoff(
        HumanAttentionReceiver(
            url="http://receiver.test/attention",
            token="receiver-token",
            transport=httpx.MockTransport(receiver.handle),
        )
    )


def proposal(name: str, **fields: Any) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=name,
        title=f"Title of {name}",
        text=f"Private text of {name}.",
        status=KnowledgeStatus.PENDING,
        created_by_type=KnowledgeActorType.MODEL,
        created_by="assistant",
        **fields,
    )


def knowledge(*names: str) -> InMemoryKnowledgeStore:
    return InMemoryKnowledgeStore([proposal(name) for name in names], access_scope=SCOPE)


def app_with(receiver: Receiver, store: InMemoryKnowledgeStore, **options: Any) -> CayuApp:
    return CayuApp(
        enable_logging=False,
        knowledge_store=store,
        knowledge_access_scope=SCOPE,
        human_attention_handoff=handoff_to(receiver),
        **options,
    )


def handoff_of(app: CayuApp) -> HumanAttentionHandoff:
    assert app.human_attention_handoff is not None
    return app.human_attention_handoff


async def test_pending_proposals_are_handed_over_without_their_content() -> None:
    receiver = Receiver()
    expires = datetime.now(UTC) + timedelta(days=2)
    store = InMemoryKnowledgeStore(
        [proposal("lesson", expires_at=expires), proposal("kept")], access_scope=SCOPE
    )
    await KnowledgeReviewWorkflow(store).reject(
        "kept",
        expected_revision=1,
        operation_id="drop",
        reviewer_identity="person-two",
        reviewer_version="1",
    )
    app = app_with(receiver, store)
    try:
        await handoff_of(app).reconcile_once()
        [body] = receiver.knowledge
        assert (body["complete"], body["replaces"]) == (True, None)
        assert body["sequence"] == await store.newest_change_sequence()
        [item] = body["proposals"]
        entry = await store.get_entry("lesson")
        assert item == {
            "entry_id": "lesson",
            "expires_at": expires.isoformat(),
            "item_id": inbox_knowledge_item_id("lesson", 1),
            "proposed_at": entry.updated_at.isoformat(),
            "revision": 1,
        }
        assert receiver.issues == [[]]
    finally:
        await app.aclose()


async def test_a_merge_rejected_before_is_not_handed_over() -> None:
    receiver, store = Receiver(), InMemoryKnowledgeStore()
    waiting, rejected = await _merge(store, "waiting"), await _merge(store, "rejected")
    with rejections_leave_the_replacement_pending(store):
        await KnowledgeReviewWorkflow(store, access_scope=SCOPE).decide_maintenance(
            rejected.proposal,
            _decision(
                rejected.proposal, kind=KnowledgeMaintenanceDecisionKind.REJECT, suffix="old"
            ),
        )
    app = app_with(receiver, store)
    await handoff_of(app).reconcile_once()
    [sent] = receiver.knowledge
    assert sent["complete"] is True
    assert [item["entry_id"] for item in sent["proposals"]] == [waiting.replacement.id]


async def test_a_list_from_before_merges_were_left_out_is_handed_over_once_more() -> None:
    """The knowledge hasn't changed since, only which of it waits for review."""

    receiver, store = Receiver(), knowledge("one")
    app = app_with(receiver, store)
    await handoff_of(app).reconcile_once()
    sequence = await store.newest_change_sequence()
    [change] = (await store.read_changes(after_sequence=sequence - 1, limit=1)).changes
    before = [
        [change.id, change.committed_at.isoformat()],
        SCOPE.model_dump(mode="json"),
        app.knowledge_review_namespace,
        app.knowledge_review_labels,
    ]
    receiver.version = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    for _ in range(2):
        await handoff_of(app_with(receiver, store)).reconcile_once()
    assert len(receiver.knowledge) == 2 and receiver.complete == sequence


async def test_nothing_is_sent_until_knowledge_changes() -> None:
    receiver = Receiver()
    store = knowledge("one", "two")
    app = app_with(receiver, store)
    try:
        await handoff_of(app).reconcile_once()
        await handoff_of(app).reconcile_once()
        assert len(receiver.knowledge) == 1
        receiver.calls.clear()
        await handoff_of(app).hand_off_changes()
        # Not even its state is read.
        assert receiver.calls == []
        # Another process starts from the receiver's list, not from nothing.
        other = app_with(receiver, store)
        await handoff_of(other).reconcile_once()
        assert len(receiver.knowledge) == 1
        await KnowledgeReviewWorkflow(store).reject(
            "one",
            expected_revision=1,
            operation_id="drop",
            reviewer_identity="person-two",
            reviewer_version="1",
        )
        await handoff_of(app).hand_off_changes()
        assert set(receiver.held) == {inbox_knowledge_item_id("two", 1)}
        await other.aclose()
    finally:
        await app.aclose()


@pytest.mark.parametrize("count", [2 * MAX_OBSERVATIONS, 2 * MAX_OBSERVATIONS + 1])
async def test_every_proposal_is_handed_over_in_pages(count: int) -> None:
    receiver = Receiver()
    app = app_with(receiver, knowledge(*(f"lesson-{n:04d}" for n in range(count))))
    try:
        await handoff_of(app).reconcile_once()
        assert len(receiver.held) == count
        assert [body["complete"] for body in receiver.knowledge] == [False] * (
            len(receiver.knowledge) - 1
        ) + [True]
        assert len({body["sequence"] for body in receiver.knowledge}) == 1
    finally:
        await app.aclose()


async def test_a_store_that_was_replaced_starts_the_list_over() -> None:
    receiver = Receiver()
    before = app_with(receiver, knowledge("one", "two", "three"))
    await handoff_of(before).reconcile_once()
    await before.aclose()
    after = app_with(receiver, knowledge("new"))
    try:
        await handoff_of(after).reconcile_once()
        assert receiver.knowledge[-1]["replaces"] == receiver.knowledge[0]["sequence"]
        assert set(receiver.held) == {inbox_knowledge_item_id("new", 1)}
    finally:
        await after.aclose()


async def test_another_list_of_the_same_change_starts_over() -> None:
    receiver = Receiver()
    held = []
    both = InMemoryKnowledgeStore(
        [proposal(name, namespace=name) for name in ("left", "right")], access_scope=SCOPE
    )
    many = 2 * MAX_OBSERVATIONS + 1
    for store, options in (
        # Replaced by one that is also at its first change.
        (knowledge("old"), {}),
        (knowledge("new"), {}),
        # Reviewed in another namespace since, with nothing written.
        (both, {"knowledge_review_namespace": "left"}),
        (both, {"knowledge_review_namespace": "right"}),
        # Only the first call of a list starts over.
        (knowledge(*(f"a-{n:04d}" for n in range(many))), {}),
        (knowledge(*(f"b-{n:04d}" for n in range(many))), {}),
    ):
        app = app_with(receiver, store, **options)
        await handoff_of(app).reconcile_once()
        await handoff_of(app).reconcile_once()
        await app.aclose()
        held.append(set(receiver.held))
    assert held[:4] == [
        {inbox_knowledge_item_id(name, 1)} for name in ("old", "new", "left", "right")
    ]
    assert [len(items) for items in held[4:]] == [many, many]
    assert held[4].isdisjoint(held[5])


@pytest.mark.parametrize("repairs", [True, False])
async def test_an_app_without_knowledge_says_so_once(repairs: bool) -> None:
    receiver = Receiver()
    app = CayuApp(enable_logging=False, human_attention_handoff=handoff_to(receiver))
    handoff = handoff_of(app)
    try:
        for _ in range(2):
            # A worker that never repairs says it too.
            await (handoff.reconcile_once() if repairs else handoff.hand_off_changes())
        [body] = receiver.knowledge
        assert (body["proposals"], body["sequence"], body["complete"]) == ([], 0, True)
        if not repairs:
            assert receiver.calls == ["state", "knowledge"]
    finally:
        await app.aclose()


async def test_an_app_that_dropped_its_knowledge_clears_the_list_from_its_repair_pass() -> None:
    receiver = Receiver()
    before = app_with(receiver, knowledge("one", "two"))
    await handoff_of(before).reconcile_once()
    await before.aclose()
    app = CayuApp(enable_logging=False, human_attention_handoff=handoff_to(receiver))
    try:
        # Another process may have been built without the store the app's inbox lists.
        await handoff_of(app).hand_off_changes()
        assert len(receiver.held) == 2
        await handoff_of(app).reconcile_once()
        await handoff_of(app).reconcile_once()
        assert receiver.held == {}
        assert [body["replaces"] for body in receiver.knowledge] == [
            None,
            receiver.knowledge[0]["sequence"],
        ]
    finally:
        await app.aclose()


@pytest.mark.parametrize("keeps_knowledge", [True, False])
async def test_a_first_list_that_stopped_halfway_is_started_over(keeps_knowledge: bool) -> None:
    receiver = Receiver()
    # A page of a later change than this app's store has: it was replaced, or dropped, since.
    receiver.take(
        {
            "sequence": 201,
            "version": "v",
            "replaces": None,
            "complete": False,
            "proposals": [{"item_id": "old"}],
        }
    )
    app = (
        app_with(receiver, knowledge("one"))
        if keeps_knowledge
        else CayuApp(enable_logging=False, human_attention_handoff=handoff_to(receiver))
    )
    try:
        await handoff_of(app).reconcile_once()
        expected = {inbox_knowledge_item_id("one", 1)} if keeps_knowledge else set()
        assert set(receiver.held) == expected
        await handoff_of(app).reconcile_once()
        assert len(receiver.knowledge) == 1
    finally:
        await app.aclose()


@pytest.mark.parametrize("before", [None, 201])
async def test_an_older_list_that_arrives_late_erases_nothing(before: int | None) -> None:
    receiver = Receiver()
    if before is not None:
        page = {"version": "v", "replaces": None, "complete": False, "proposals": []}
        receiver.take({"sequence": before, **page})
    store = knowledge()
    slow, fast = app_with(receiver, store), app_with(receiver, store)
    late: list[dict[str, Any]] = []
    take = receiver.take
    receiver.take = late.append  # type: ignore[method-assign]
    try:
        # Both processes list before either call arrives, and the older list comes last.
        await handoff_of(slow).reconcile_once()
        receiver.take = take  # type: ignore[method-assign]
        await store.create_entry(proposal("one"))
        await handoff_of(fast).reconcile_once()
        assert len(late) == 1 and late[0]["proposals"] == []
        receiver.take(late[0])
        assert set(receiver.held) == {inbox_knowledge_item_id("one", 1)}
        assert receiver.complete == receiver.newest == receiver.knowledge[-1]["sequence"]
    finally:
        await slow.aclose()
        await fast.aclose()


async def test_a_store_scoped_only_by_the_app_is_handed_over() -> None:
    receiver = Receiver()
    app = app_with(receiver, InMemoryKnowledgeStore([proposal("one")]))
    try:
        await handoff_of(app).reconcile_once()
        assert receiver.issues == [[]]
        assert set(receiver.held) == {inbox_knowledge_item_id("one", 1)}
    finally:
        await app.aclose()


async def test_a_sessions_knowledge_access_does_not_narrow_the_list() -> None:
    receiver = Receiver()
    store = knowledge("one", "two")
    app = app_with(receiver, store)
    seen: list[bool] = []
    marker: ContextVar[bool] = ContextVar("session_context", default=False)
    list_entries = store.list_entries

    async def spied(*args: Any, **options: Any) -> Any:
        seen.append(marker.get())
        return await list_entries(*args, **options)

    store.list_entries = spied  # type: ignore[method-assign]
    marker.set(True)
    try:
        await handoff_of(app).hand_off_changes()
        await store.create_entry(proposal("three"))
        await handoff_of(app).reconcile_once()
        assert seen and not any(seen)
        assert len(receiver.held) == 3
    finally:
        await app.aclose()


async def test_an_older_list_of_notices_never_arrives_last() -> None:
    receiver = Receiver(notices=True, notice_pages=True)
    first_sent, let_go = asyncio.Event(), asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("notices") and not first_sent.is_set():
            first_sent.set()
            await let_go.wait()
        return receiver.handle(request)

    handoff = HumanAttentionHandoff(
        HumanAttentionReceiver(
            url="http://receiver.test/attention",
            token="receiver-token",
            transport=httpx.MockTransport(handle),
        )
    )
    app = CayuApp(
        enable_logging=False,
        notice_store=InMemoryNoticeStore(),
        human_attention_handoff=handoff,
    )
    try:
        await app.raise_notice("a", "First")
        older = asyncio.create_task(handoff.hand_off_changes())
        await first_sent.wait()
        await app.raise_notice("b", "Second")
        newer = asyncio.create_task(handoff.hand_off_changes())
        await asyncio.sleep(0)
        let_go.set()
        await asyncio.gather(older, newer)
        listed = [[notice["key"] for notice in body["notices"]] for body in receiver.notices]
        assert listed == [["a"], ["a", "b"]]
    finally:
        await app.aclose()


async def test_a_handoff_composed_by_its_sink_hears_of_notices() -> None:
    receiver = Receiver(notices=True, notice_pages=True)
    handoff = handoff_to(receiver)
    app = CayuApp(
        enable_logging=False,
        notice_store=InMemoryNoticeStore(),
        event_sinks=handoff.event_sinks(),
    )
    handoff.bind(app)
    try:
        await app.raise_notice("scan", "Scans are failing")
        await handoff.hand_off_changes()
        assert len(receiver.notices) == 1
        await handoff.hand_off_changes()
        assert len(receiver.notices) == 1
    finally:
        await app.aclose()


async def test_a_change_during_a_pass_is_handed_over_by_another() -> None:
    receiver = Receiver()
    app = app_with(receiver, knowledge("one"))
    handoff = handoff_of(app)
    passes = asyncio.Event()

    def handle(request: httpx.Request) -> httpx.Response:
        answer = receiver.handle(request)
        if request.url.path.endswith("reconciliations"):
            if len(receiver.issues) == 1:
                handoff.knowledge_decided()
            else:
                passes.set()
        return answer

    assert handoff._receiver is not None
    handoff._receiver._transport = httpx.MockTransport(handle)
    loop = asyncio.create_task(handoff.run())
    try:
        # Far sooner than the interval.
        await asyncio.wait_for(passes.wait(), timeout=5)
    finally:
        loop.cancel()
        await app.aclose()


async def test_a_receiver_that_does_not_take_knowledge_is_sent_none() -> None:
    receiver = Receiver(notices=True)
    app = app_with(receiver, knowledge("one"))
    try:
        await handoff_of(app).reconcile_once()
        assert receiver.knowledge == []
        receiver.calls.clear()
        # Nor asked again after every run.
        await handoff_of(app).hand_off_changes()
        assert receiver.calls == []
        receiver.takes["knowledge"] = True
        await handoff_of(app).reconcile_once()
        assert len(receiver.knowledge) == 1
    finally:
        await app.aclose()


async def test_a_knowledge_store_that_fails_holds_nothing_else_back(monkeypatch) -> None:
    receiver = Receiver()
    store = knowledge("one")
    app = app_with(receiver, store)

    async def fails() -> int:
        raise ConnectionError("the knowledge database is away")

    try:
        monkeypatch.setattr(store, "newest_change_sequence", fails)
        await handoff_of(app).reconcile_once()
        assert receiver.issues == [["knowledge_unavailable"]]
        await handoff_of(app).hand_off_changes()
    finally:
        await app.aclose()


async def test_a_run_that_ends_hands_over_what_it_left() -> None:
    receiver = Receiver(knowledge=True, notices=True, notice_pages=True)
    store = knowledge()
    app = app_with(receiver, store, notice_store=InMemoryNoticeStore())
    app.register_provider(
        ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("Done."),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="writer", model="fixture"))
    try:
        await store.create_entry(proposal("lesson"))
        await app.raise_notice("scan", "Scans are failing")
        # No repair loop runs in this process.
        async for _ in app.run(
            RunRequest(agent_name="writer", messages=[Message.text("user", "go")])
        ):
            pass
        assert set(receiver.held) == {inbox_knowledge_item_id("lesson", 1)}
        [body] = receiver.notices
        assert [notice["key"] for notice in body["notices"]] == ["scan"]
    finally:
        await app.aclose()


@pytest.mark.parametrize("down", [False, True])
async def test_an_until_idle_worker_hands_over_what_its_tasks_left(down: bool) -> None:
    receiver = Receiver(knowledge=True, notices=True, notice_pages=True)
    tasks = InMemoryTaskStore()
    app = app_with(receiver, knowledge(), notice_store=InMemoryNoticeStore(), task_store=tasks)

    async def handler(_app: CayuApp, task: Any, worker_id: str) -> None:
        await app.raise_notice("quota", "Quota nearly used")
        await complete_managed_task(tasks, task, worker_id, {"ok": True})

    try:
        await app.create_task(TaskCreate(task_id="check", type="check"))
        receiver.down = down
        result = await run_task_worker_until_idle(app, tasks, handler, worker_id="checker")
        # A receiver that is down never fails the worker's run.
        assert result.handled == 1
        assert bool(receiver.notices) is not down
        if down:
            receiver.down = False
            handoff_of(app)._failed_until = 0
            await handoff_of(app).reconcile_once()
            assert len(receiver.notices) == 1
    finally:
        await app.aclose()


async def test_a_receiver_that_fails_is_handed_the_same_changes_again() -> None:
    receiver = Receiver(knowledge=True, notices=True, notice_pages=True)
    app = app_with(receiver, knowledge("one"), notice_store=InMemoryNoticeStore())
    handoff = handoff_of(app)
    handoff._failure_backoff = 0
    try:
        await app.raise_notice("scan", "Scans are failing")
        receiver.down = True
        with pytest.raises(HumanAttentionHandoffError):
            await handoff.hand_off_changes()
        receiver.down = False
        await handoff.hand_off_changes()
        assert len(receiver.notices) == len(receiver.knowledge) == 1
    finally:
        await app.aclose()


@pytest.mark.parametrize("route", ["inbox", "knowledge"])
async def test_a_decision_wakes_the_repair_loop(route: str) -> None:
    app = app_with(Receiver(), knowledge("one"))
    handoff = handoff_of(app)
    server = create_server(
        app, config=ServerConfig.local_development(dashboard=DashboardConfig(enabled=False))
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server), base_url="http://127.0.0.1"
    ) as client:
        assert not handoff._wake.is_set()
        if route == "inbox":
            item = inbox_knowledge_item_id("one", 1)
            answer = await client.post(f"/api/inbox/{item}/settle", json={"decision": "drop"})
        else:
            answer = await client.post("/api/knowledge/one/reject")
        assert answer.status_code == 200, answer.text
        assert handoff._wake.is_set()
    await app.aclose()
