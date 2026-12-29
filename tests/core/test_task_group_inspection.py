"""Store parity and inspection classification for task groups across all stores."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import uuid4

import pytest

from cayu import CayuApp
from cayu._resource_access_binding import ResourceExecutionBinding
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.resource_access import (
    ResourceAccessGrant,
    ResourceAccessPolicy,
    encode_grant,
    execution_access,
    model_data_access,
)
from cayu.sessions._access_rules import (
    LabelSelectorOperator,
    SessionAccessRule,
    SessionAccessScope,
    SessionAccessSelector,
)
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.storage.tasks_postgres import PostgresTaskStore
from cayu.tasks import (
    TaskCreate,
    TaskGraphCreate,
    TaskGraphNode,
    TaskGroupCreate,
    TaskGroupPolicy,
    TaskGroupQuiescencePolicy,
    TaskGroupQuiescenceStatus,
    TaskRetryPolicy,
)
from cayu.tasks._cancellation import _task_cancellation_terminalization_request
from cayu.tasks._group_inspection import inspect_task_group, load_group_inspection_tasks
from cayu.tasks.access import ScopedTaskAccess
from cayu.tasks.groups import (
    TaskGroupExecutionObligation,
    TaskGroupInvocationObligation,
    TaskGroupResultResolutionObligation,
)
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskStatus
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetrySettlementRequest

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryTaskStore()
        return
    value = (
        SQLiteTaskStore(tmp_path / "group-inspection.sqlite", schema_mode=SchemaMode.CREATE)
        if request.param == "sqlite"
        else PostgresTaskStore(
            request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
        )
    )
    try:
        yield value
    finally:
        await value.close()


def _make_group(
    group_id: str,
    *,
    policy: Literal["all", "first_success", "quorum"] = "first_success",
    timeout_seconds: int | None = 60,
    with_setup: bool = False,
    with_finalizer: bool = False,
    retry_b: bool = False,
) -> TaskGroupCreate:
    prefix = f"{group_id}-{uuid4().hex[:8]}"
    member_a = f"{prefix}-a"
    member_b = f"{prefix}-b"
    setup_id = f"{prefix}-setup"
    finalizer_id = f"{prefix}-fin"
    prereqs = (setup_id,) if with_setup else ()
    nodes: list[TaskGraphNode] = [
        TaskGraphNode(
            task=TaskCreate(task_id=member_a, type=f"{prefix}-a"),
            prerequisite_task_ids=prereqs,
        ),
        TaskGraphNode(
            task=TaskCreate(
                task_id=member_b,
                type=f"{prefix}-b",
                retry_policy=(
                    TaskRetryPolicy(max_attempts=3, initial_backoff_seconds=0.0)
                    if retry_b
                    else None
                ),
            ),
            prerequisite_task_ids=prereqs,
        ),
    ]
    if with_setup:
        nodes.append(TaskGraphNode(task=TaskCreate(task_id=setup_id, type=f"{prefix}-setup")))
    if with_finalizer:
        nodes.append(TaskGraphNode(task=TaskCreate(task_id=finalizer_id, type=f"{prefix}-fin")))
    return TaskGroupCreate(
        group_id=group_id,
        graph=TaskGraphCreate(graph_id=f"{prefix}-graph", nodes=tuple(nodes)),
        member_task_ids=(member_a, member_b),
        policy=TaskGroupPolicy(kind=policy),
        quiescence=(
            None
            if timeout_seconds is None
            else TaskGroupQuiescencePolicy(timeout_seconds=timeout_seconds)
        ),
        finalizer_task_id=finalizer_id if with_finalizer else None,
    )


async def test_list_task_groups_filters_and_keyset_pagination(store):
    assert await store.list_task_groups() == []

    app = CayuApp(task_store=store, enable_logging=False)
    prefix = uuid4().hex[:8]
    g_no_q = _make_group(f"{prefix}-01-plain", timeout_seconds=None)
    g_waiting = _make_group(f"{prefix}-02-waiting", timeout_seconds=60)
    g_draining = _make_group(f"{prefix}-03-draining", timeout_seconds=60, with_finalizer=True)
    g_attention = _make_group(f"{prefix}-04-attention", timeout_seconds=1, with_finalizer=True)
    g_quiescent = _make_group(f"{prefix}-05-quiescent", timeout_seconds=60, with_finalizer=True)

    for req in (g_no_q, g_waiting, g_draining, g_attention, g_quiescent):
        await app.create_task_group(req)

    # Put g_draining into DRAINING: start loser, complete winner.
    draining_b = await store.claim_task("w1", TaskQuery(type=g_draining.graph.nodes[1].task.type))
    assert draining_b is not None
    await store.mark_claimed_task_execution_started(
        draining_b.id, "w1", claim_generation=draining_b.claim_generation
    )
    await store.complete_task(g_draining.member_task_ids[0], {"ok": True})

    # Put g_attention into ATTENTION_REQUIRED: start loser, complete winner, wait past 1s timeout.
    att_b = await store.claim_task("w2", TaskQuery(type=g_attention.graph.nodes[1].task.type))
    assert att_b is not None
    await store.mark_claimed_task_execution_started(
        att_b.id, "w2", claim_generation=att_b.claim_generation
    )
    await store.complete_task(g_attention.member_task_ids[0], {"ok": True})
    await asyncio.sleep(1.1)
    att_snap = await app.reconcile_task_group(g_attention.group_id)
    assert att_snap.quiescence.status is TaskGroupQuiescenceStatus.ATTENTION_REQUIRED

    # Put g_quiescent into QUIESCENT: complete winner while loser never started.
    await store.complete_task(g_quiescent.member_task_ids[0], {"ok": True})
    q_snap = await app.load_task_group(g_quiescent.group_id)
    assert q_snap is not None and q_snap.quiescence.status is TaskGroupQuiescenceStatus.QUIESCENT

    # Filter all groups with pagination (after_group_id + limit).
    all_groups = await store.list_task_groups()
    created_ids = [
        g_no_q.group_id,
        g_waiting.group_id,
        g_draining.group_id,
        g_attention.group_id,
        g_quiescent.group_id,
    ]
    matched_ids = [
        item.receipt.group_id for item in all_groups if item.receipt.group_id in created_ids
    ]
    assert matched_ids == created_ids

    page1 = await store.list_task_groups(
        quiescence_statuses=(
            TaskGroupQuiescenceStatus.DRAINING,
            TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,
        ),
        limit=1,
    )
    assert len(page1) == 1
    attention_all = await store.list_task_groups(
        quiescence_statuses=(
            TaskGroupQuiescenceStatus.DRAINING,
            TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,
        ),
    )
    attention_ids = [
        item.receipt.group_id for item in attention_all if item.receipt.group_id in created_ids
    ]
    assert attention_ids == [g_draining.group_id, g_attention.group_id]

    after_draining = await store.list_task_groups(
        quiescence_statuses=(
            TaskGroupQuiescenceStatus.DRAINING,
            TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,
        ),
        after_group_id=g_draining.group_id,
        limit=1,
    )
    assert [item.receipt.group_id for item in after_draining] == [g_attention.group_id]

    # Single-status filter and empty sequence.
    only_attention = await store.list_task_groups(
        quiescence_statuses=(TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,),
    )
    assert g_attention.group_id in {item.receipt.group_id for item in only_attention}
    assert g_draining.group_id not in {item.receipt.group_id for item in only_attention}
    assert await store.list_task_groups(quiescence_statuses=()) == []

    # Validation checks.
    with pytest.raises(ValueError):
        await store.list_task_groups(limit=0)
    with pytest.raises(ValueError):
        await store.list_task_groups(limit=101)
    with pytest.raises(ValueError):
        await store.list_task_groups(quiescence_statuses="draining")  # type: ignore[arg-type]


async def test_find_task_group_id_covers_members_setup_finalizer_and_retry_descendant(store):
    app = CayuApp(task_store=store, enable_logging=False)
    req = _make_group(
        f"lookup-{uuid4().hex[:8]}",
        with_setup=True,
        with_finalizer=True,
        retry_b=True,
    )
    await app.create_task_group(req)
    standalone = await store.create_task(TaskCreate(type="standalone"))

    setup_id = next(
        node.task.task_id
        for node in req.graph.nodes
        if node.task.task_id not in req.member_task_ids
        and node.task.task_id != req.finalizer_task_id
    )
    member_a, member_b = req.member_task_ids
    finalizer_id = req.finalizer_task_id
    assert finalizer_id is not None

    # Complete setup so members become pending, then fail member_b with retry settlement.
    await store.complete_task(setup_id, {"ok": True})
    claimed_b = await store.claim_task("worker-r", TaskQuery(type=req.graph.nodes[1].task.type))
    assert claimed_b is not None
    started_b = await store.mark_claimed_task_execution_started(
        claimed_b.id, "worker-r", claim_generation=claimed_b.claim_generation
    )
    assert started_b.retry_series is not None
    retry_result = await store.settle_task_retry_attempt(
        TaskRetrySettlementRequest(
            task_id=started_b.id,
            worker_id="worker-r",
            lease_expires_at=started_b.lease_expires_at,
            claim_generation=started_b.claim_generation,
            causal_budget_id=started_b.retry_series.causal_budget_id,
            disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
            error={"code": "transient"},
            idempotency_key="retry-1",
        )
    )
    assert retry_result.successor is not None
    descendant_id = retry_result.successor.id
    assert retry_result.successor.graph_id is None

    assert await store.find_task_group_id(member_a) == req.group_id
    assert await store.find_task_group_id(member_b) == req.group_id
    assert await store.find_task_group_id(setup_id) == req.group_id
    assert await store.find_task_group_id(finalizer_id) == req.group_id
    assert await store.find_task_group_id(descendant_id) == req.group_id
    assert await store.find_task_group_id(standalone.id) is None
    assert await store.find_task_group_id("nonexistent-task") is None


async def test_scoped_access_enforced_for_list_and_find_group(store):
    prefix = uuid4().hex[:8]
    acme_rule = (
        SessionAccessRule(
            selectors=(
                SessionAccessSelector(
                    key="org", operator=LabelSelectorOperator.IN, values=("acme",)
                ),
            )
        ),
    )
    other_rule = (
        SessionAccessRule(
            selectors=(
                SessionAccessSelector(
                    key="org", operator=LabelSelectorOperator.IN, values=("other",)
                ),
            )
        ),
    )
    acme_scope = SessionAccessScope(read=acme_rule, create=acme_rule, execute=acme_rule)
    other_scope = SessionAccessScope(read=other_rule, create=other_rule, execute=other_rule)
    acme = ScopedTaskAccess(
        store, admitted=acme_scope, resolve=lambda: asyncio.sleep(0, acme_scope)
    )
    other = ScopedTaskAccess(
        store, admitted=other_scope, resolve=lambda: asyncio.sleep(0, other_scope)
    )

    own_req = _make_group(f"{prefix}-acme", timeout_seconds=None)
    foreign_req = _make_group(f"{prefix}-other", timeout_seconds=None)
    await acme.create_group(own_req, labels={"org": "acme"})
    await other.create_group(foreign_req, labels={"org": "other"})
    own_standalone = await acme.create(TaskCreate(type="standalone"), labels={"org": "acme"})
    foreign_standalone = await other.create(TaskCreate(type="standalone"), labels={"org": "other"})

    assert await acme.find_group_id(own_req.member_task_ids[0]) == own_req.group_id
    assert await acme.find_group_id(own_standalone.id) is None
    with pytest.raises(ResourceAccessDenied):
        await acme.find_group_id(foreign_req.member_task_ids[0])
    with pytest.raises(ResourceAccessDenied):
        await acme.find_group_id(foreign_standalone.id)
    with pytest.raises(ResourceAccessDenied):
        await acme.find_group_id(f"{prefix}-missing-task")

    # Direct store call under active scoped execution bounds refuses list and foreign lookup,
    # and does not leak whether foreign or nonexistent task ids belong to a group.
    class _OrgPolicy(ResourceAccessPolicy):
        @property
        def authority(self) -> str:
            return "test-authority"

        async def resolve(self, subject: str) -> ResourceAccessGrant:
            scope = acme_scope if subject == "acme-caller" else other_scope
            return ResourceAccessGrant(sessions=scope, tasks=scope)

    policy = _OrgPolicy()
    binding = ResourceExecutionBinding(
        authority=policy.authority,
        subject="acme-caller",
        admitted_json=encode_grant(ResourceAccessGrant(sessions=acme_scope, tasks=acme_scope)),
        policy_revision=0,
    )
    async with (
        execution_access(binding, policy, {"org": "acme"}, kind="tasks", action="read"),
        model_data_access(),
    ):
        with pytest.raises((ResourceAccessDenied, NotImplementedError)):
            await store.list_task_groups()
        assert await store.find_task_group_id(own_req.member_task_ids[0]) == own_req.group_id
        assert await store.find_task_group_id(own_standalone.id) is None
        with pytest.raises(ResourceAccessDenied):
            await store.find_task_group_id(foreign_req.member_task_ids[0])
        with pytest.raises(ResourceAccessDenied):
            await store.find_task_group_id(foreign_standalone.id)
        with pytest.raises(ResourceAccessDenied):
            await store.find_task_group_id(f"{prefix}-missing-task")


async def test_readonly_sqlite_and_crash_interrupted_unsettled_execution(tmp_path):
    db_path = tmp_path / "crash.sqlite"
    writer = SQLiteTaskStore(db_path, schema_mode=SchemaMode.CREATE)
    try:
        app = CayuApp(task_store=writer, enable_logging=False)
        req = _make_group("crash-group", timeout_seconds=60, with_finalizer=True)
        await app.create_task_group(req)
        member_a, member_b = req.member_task_ids
        claimed_b = await writer.claim_task(
            "worker-b", TaskQuery(type=req.graph.nodes[1].task.type)
        )
        assert claimed_b is not None
        started_b = await writer.mark_claimed_task_execution_started(
            claimed_b.id, "worker-b", claim_generation=claimed_b.claim_generation
        )
        await writer.complete_task(member_a, {"ok": True})
        # Durable write 1: loser terminalizes as cancelled; process dies before write 2
        # (_settle_task_group_execution) can run.
        current_b = await writer.load_task(started_b.id)
        assert current_b is not None
        cancel_req = _task_cancellation_terminalization_request(
            current_b, worker_id="worker-b", claim_generation=current_b.claim_generation
        )
        assert cancel_req is not None
        await writer.terminalize_task(cancel_req)
    finally:
        await writer.close()

    # Open read-only after simulated crash: inspection must not write and must classify cause 2.
    reader = SQLiteTaskStore(db_path, schema_mode=SchemaMode.VALIDATE, read_only=True)
    try:
        groups = await reader.list_task_groups(
            quiescence_statuses=(
                TaskGroupQuiescenceStatus.DRAINING,
                TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,
            )
        )
        assert [item.receipt.group_id for item in groups] == ["crash-group"]
        assert await reader.find_task_group_id(member_b) == "crash-group"
        snapshot = await reader.load_task_group("crash-group")
        assert snapshot is not None
        tasks = await load_group_inspection_tasks(reader, snapshot)
        view = inspect_task_group(snapshot, tasks=tasks)
        assert view["quiescence"]["status"] == "draining"
        assert view["quiescence"]["unsettled_task_ids"] == [member_b]
        assert len(view["open_executions"]) == 1
        assert view["open_executions"][0]["kind"] == "unsettled_worker_execution"
        assert view["open_executions"][0]["missing"] == ["execution_settlement"]
    finally:
        await reader.close()


async def test_all_five_unsettled_causes_and_group_next_steps():
    store = InMemoryTaskStore()
    app = CayuApp(task_store=store, enable_logging=False)
    now = datetime.now(UTC)

    # Cause 1 (active worker) + Cause 2 (terminal unsettled worker) + settled execution filtered out.
    req = _make_group("five-causes", timeout_seconds=60, with_finalizer=True)
    await app.create_task_group(req)
    _member_a, member_b = req.member_task_ids
    claimed_a = await store.claim_task("w-a", TaskQuery(type=req.graph.nodes[0].task.type))
    claimed_b = await store.claim_task("w-b", TaskQuery(type=req.graph.nodes[1].task.type))
    assert claimed_a is not None and claimed_b is not None
    started_a = await store.mark_claimed_task_execution_started(
        claimed_a.id, "w-a", claim_generation=claimed_a.claim_generation
    )
    started_b = await store.mark_claimed_task_execution_started(
        claimed_b.id, "w-b", claim_generation=claimed_b.claim_generation
    )
    await store.complete_task(
        started_a.id, {"ok": True}, worker_id="w-a", claim_generation=started_a.claim_generation
    )
    await store._settle_task_group_execution(started_a)
    snap = await app.load_task_group("five-causes")
    assert snap is not None
    tasks = await load_group_inspection_tasks(store, snap)

    # Cause 1: active worker execution (fresh lease & expired lease).
    view1 = inspect_task_group(snap, tasks=tasks, now=now)
    assert view1["quiescence"]["open_execution_count"] == 1
    assert len(view1["open_executions"]) == 1  # settled winner execution is excluded
    ex1 = view1["open_executions"][0]
    assert ex1["task_id"] == member_b
    assert ex1["kind"] == "active_worker_execution"
    assert ex1["missing"] == ["task_terminalization", "execution_settlement"]
    assert "to finish execution of task" in ex1["next_step"] and "w-b" in ex1["next_step"]

    expired_view = inspect_task_group(snap, tasks=tasks, now=now + timedelta(hours=2))
    assert expired_view["open_executions"][0]["lease_expired"] is True
    assert expired_view["quiescence"]["deadline_passed"] is True
    assert any("reconcile_task_group" in step for step in expired_view["next_steps"])

    # Cause 2: terminal task with unsettled worker execution.
    current_b = await store.load_task(member_b)
    assert current_b is not None
    cancel_req = _task_cancellation_terminalization_request(
        current_b, worker_id="w-b", claim_generation=current_b.claim_generation
    )
    assert cancel_req is not None
    await store.terminalize_task(cancel_req)
    snap2 = await app.load_task_group("five-causes")
    assert snap2 is not None
    tasks2 = await load_group_inspection_tasks(store, snap2)
    view2 = inspect_task_group(snap2, tasks=tasks2, now=now)
    ex2 = view2["open_executions"][0]
    assert ex2["kind"] == "unsettled_worker_execution"
    assert ex2["task_status"] == TaskStatus.CANCELLED.value
    assert ex2["missing"] == ["execution_settlement"]
    assert "cayu task fenced" in ex2["next_step"]

    # Cause 3: retained result_resolution callback (settled_at is None).
    assert started_b.started_at is not None
    rr_exec = TaskGroupExecutionObligation(
        task_id=member_b,
        claim_generation=started_b.claim_generation,
        worker_id="w-b",
        started_at=started_b.started_at,
        result_resolution=TaskGroupResultResolutionObligation(
            decision_id="dec-1",
            owner_id="a" * 32,
            settled_at=None,
        ),
    )
    snap3 = snap2.model_copy(
        update={"quiescence": snap2.quiescence.model_copy(update={"executions": (rr_exec,)})}
    )
    view3 = inspect_task_group(snap3, tasks=tasks2, now=now)
    ex3 = view3["open_executions"][0]
    assert ex3["kind"] == "result_resolution_pending"
    assert ex3["missing"] == ["result_resolution_settlement", "execution_settlement"]
    assert ex3["result_resolution"] == {
        "decision_id": "dec-1",
        "owner_id": "a" * 32,
        "settled_at": None,
    }
    assert "dec-1" in ex3["next_step"] and ("a" * 32) in ex3["next_step"]

    # Cause 4a: ownerless linked invocation missing BOTH owner_settled and release_record_sha256.
    inv_both = TaskGroupInvocationObligation(
        task_id=member_b,
        session_id="sess-inv",
        session_instance_id="inst-1",
        interaction_id="int-1",
        run_epoch=1,
        profile_fingerprint="b" * 64,
        owner_settled=False,
        release_record_sha256=None,
    )
    exec4a = TaskGroupExecutionObligation(
        task_id=member_b,
        claim_generation=0,
        worker_id=None,
        started_at=now,
        invocation=inv_both,
    )
    snap4a = snap2.model_copy(
        update={"quiescence": snap2.quiescence.model_copy(update={"executions": (exec4a,)})}
    )
    view4a = inspect_task_group(snap4a, tasks=tasks2, now=now)
    ex4a = view4a["open_executions"][0]
    assert ex4a["kind"] == "ownerless_invocation"
    assert ex4a["missing"] == ["invocation_owner_settlement", "invocation_release"]
    assert ex4a["invocation"]["owner_settled"] is False
    assert ex4a["invocation"]["released"] is False

    # Cause 4b: ownerless linked invocation missing ONLY release_record_sha256.
    inv_release_only = inv_both.model_copy(update={"owner_settled": True})
    exec4b = exec4a.model_copy(update={"invocation": inv_release_only})
    snap4b = snap2.model_copy(
        update={"quiescence": snap2.quiescence.model_copy(update={"executions": (exec4b,)})}
    )
    view4b = inspect_task_group(snap4b, tasks=tasks2, now=now)
    ex4b = view4b["open_executions"][0]
    assert ex4b["kind"] == "ownerless_invocation"
    assert ex4b["missing"] == ["invocation_release"]
    assert "reconcile_task_group" in ex4b["next_step"]

    # Cause 5a: unsettled member in unsettled_task_ids with NO open execution (unsettled_effects).
    snap5a = snap2.model_copy(
        update={"quiescence": snap2.quiescence.model_copy(update={"executions": ()})}
    )
    view5a = inspect_task_group(snap5a, tasks=tasks2, now=now)
    assert view5a["open_executions"] == []
    assert len(view5a["unsettled_members"]) == 1
    assert view5a["unsettled_members"][0]["task_id"] == member_b
    assert view5a["unsettled_members"][0]["kind"] == "unsettled_effects"
    assert view5a["unsettled_members"][0]["missing"] == ["unsettled_effects"]

    # Cause 5b: unsettled retry descendant (root terminal, retry descendant pending/unsettled).
    retry_req = _make_group("retry-desc-group", timeout_seconds=60, retry_b=True)
    await app.create_task_group(retry_req)
    ra, rb = retry_req.member_task_ids
    cb = await store.claim_task("w-retry", TaskQuery(type=retry_req.graph.nodes[1].task.type))
    assert cb is not None
    sb = await store.mark_claimed_task_execution_started(
        cb.id, "w-retry", claim_generation=cb.claim_generation
    )
    assert sb.retry_series is not None
    settled_retry = await store.settle_task_retry_attempt(
        TaskRetrySettlementRequest(
            task_id=sb.id,
            worker_id="w-retry",
            lease_expires_at=sb.lease_expires_at,
            claim_generation=sb.claim_generation,
            causal_budget_id=sb.retry_series.causal_budget_id,
            disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
            error={"code": "transient"},
            idempotency_key="retry-desc-1",
        )
    )
    assert settled_retry.successor is not None
    await store._settle_task_group_execution(sb)
    # Claim and start the retry descendant, then complete ra so group drains on descendant!
    c_desc = await store.claim_task("w-desc", TaskQuery(type=retry_req.graph.nodes[1].task.type))
    assert c_desc is not None and c_desc.id == settled_retry.successor.id
    await store.mark_claimed_task_execution_started(
        c_desc.id, "w-desc", claim_generation=c_desc.claim_generation
    )
    await store.complete_task(ra, {"ok": True})
    snap5b = await app.load_task_group("retry-desc-group")
    assert snap5b is not None
    tasks5b = await load_group_inspection_tasks(store, snap5b)
    view5b = inspect_task_group(snap5b, tasks=tasks5b, now=now)
    assert any(ex["task_id"] == c_desc.id for ex in view5b["open_executions"])
    assert len(view5b["unsettled_members"]) == 1
    assert view5b["unsettled_members"][0]["task_id"] == rb
    assert view5b["unsettled_members"][0]["descendant_task_id"] == c_desc.id
    assert view5b["unsettled_members"][0]["kind"] == "unsettled_retry_descendant"
    assert view5b["unsettled_members"][0]["missing"] == ["retry_descendant_settlement"]

    # ATTENTION_REQUIRED with all losers settled -> next_step names resolve_task_group_quiescence.
    att_settled = snap2.model_copy(
        update={
            "quiescence": snap2.quiescence.model_copy(
                update={
                    "status": TaskGroupQuiescenceStatus.ATTENTION_REQUIRED,
                    "unsettled_task_ids": (),
                    "executions": (),
                }
            )
        }
    )
    att_view = inspect_task_group(att_settled, tasks=tasks2, now=now + timedelta(hours=2))
    assert att_view["quiescence"]["deadline_passed"] is True
    assert any("resolve_task_group_quiescence" in step for step in att_view["next_steps"])

    # DRAINING with no unsettled losers but an open winner execution must not report
    # "0 unsettled member(s)".
    assert started_a.started_at is not None
    open_winner_exec = TaskGroupExecutionObligation(
        task_id=started_a.id,
        claim_generation=started_a.claim_generation,
        worker_id="w-a",
        started_at=started_a.started_at,
    )
    draining_open_winner = snap2.model_copy(
        update={
            "quiescence": snap2.quiescence.model_copy(
                update={
                    "status": TaskGroupQuiescenceStatus.DRAINING,
                    "unsettled_task_ids": (),
                    "executions": (open_winner_exec,),
                }
            )
        }
    )
    draining_winner_view = inspect_task_group(draining_open_winner, tasks=tasks2, now=now)
    assert not any("0 unsettled member(s)" in step for step in draining_winner_view["next_steps"])
    assert any("reconcile_task_group" in step for step in draining_winner_view["next_steps"])
    assert any(
        "1 open execution(s) still await return acknowledgement" in step
        for step in draining_winner_view["next_steps"]
    )

    # Naive `now` and naive `lease_expires_at` normalize to UTC without raising TypeError.
    naive_past = (now - timedelta(hours=1)).replace(tzinfo=None)
    naive_future = (now + timedelta(hours=2)).replace(tzinfo=None)
    naive_tasks = {
        **tasks,
        member_b: tasks[member_b].model_copy(update={"lease_expires_at": naive_past}),
    }
    naive_view = inspect_task_group(snap, tasks=naive_tasks, now=naive_future)
    assert naive_view["quiescence"]["deadline_passed"] is True
    assert naive_view["open_executions"][0]["lease_expired"] is True


@pytest.mark.parametrize("missing", ["list_task_groups", "find_task_group_id"])
async def test_custom_quiescence_store_without_optional_inspection_still_admits_groups(missing):
    from cayu.tasks.store import TaskStore

    partial_store = type(
        "PartialInspectionStore", (InMemoryTaskStore,), {missing: getattr(TaskStore, missing)}
    )()
    app = CayuApp(task_store=partial_store, enable_logging=False)
    req = _make_group("partial-group", timeout_seconds=60)
    receipt = await app.create_task_group(req)
    assert receipt.group_id == "partial-group"
    with pytest.raises(NotImplementedError):
        if missing == "list_task_groups":
            await partial_store.list_task_groups()
        else:
            await partial_store.find_task_group_id(req.member_task_ids[0])
