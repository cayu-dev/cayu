"""CLI and HTTP route inspection for task groups and unsettled execution obligations."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, cast

import pytest

from cayu import CayuApp
from cayu._resource_access_binding import ResourceExecutionBinding
from cayu.cli import main
from cayu.cli._cloud_agent_api import CayuApi, CayuApiError
from cayu.cli._task_readers import ApiTaskReader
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
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskGraphCreate,
    TaskGraphNode,
    TaskGroupCreate,
    TaskGroupPolicy,
    TaskGroupQuiescencePolicy,
    TaskRetryPolicy,
)
from cayu.tasks._cancellation import _task_cancellation_terminalization_request
from cayu.tasks.access import ScopedTaskAccess
from cayu.tasks.queries import TaskQuery
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetrySettlementRequest
from cayu.vaults.redaction import SecretRedactor


def _seed_terminal_unsettled_loser(db_path: Path) -> None:
    async def setup() -> None:
        store = SQLiteTaskStore(db_path, schema_mode=SchemaMode.CREATE)
        try:
            app = CayuApp(task_store=store, enable_logging=False)
            await app.create_task_group(
                TaskGroupCreate(
                    group_id="race-group",
                    graph=TaskGraphCreate(
                        graph_id="race-graph",
                        nodes=(
                            TaskGraphNode(task=TaskCreate(task_id="winner", type="member-a")),
                            TaskGraphNode(task=TaskCreate(task_id="loser", type="member-b")),
                            TaskGraphNode(task=TaskCreate(task_id="finalize", type="finalize")),
                        ),
                    ),
                    member_task_ids=("winner", "loser"),
                    policy=TaskGroupPolicy(kind="first_success"),
                    quiescence=TaskGroupQuiescencePolicy(timeout_seconds=60),
                    finalizer_task_id="finalize",
                )
            )
            await app.create_task_group(
                TaskGroupCreate(
                    group_id="quiet-group",
                    graph=TaskGraphCreate(
                        graph_id="quiet-graph",
                        nodes=(
                            TaskGraphNode(task=TaskCreate(task_id="qa", type="q-a")),
                            TaskGraphNode(task=TaskCreate(task_id="qb", type="q-b")),
                        ),
                    ),
                    member_task_ids=("qa", "qb"),
                    policy=TaskGroupPolicy(kind="first_success"),
                    quiescence=TaskGroupQuiescencePolicy(timeout_seconds=60),
                )
            )
            await store.complete_task("qa", {"ok": True})

            winner = await store.claim_task("worker-a", TaskQuery(type="member-a"))
            loser = await store.claim_task("worker-b", TaskQuery(type="member-b"))
            assert winner is not None and loser is not None
            winner_started = await store.mark_claimed_task_execution_started(
                winner.id, "worker-a", claim_generation=winner.claim_generation
            )
            loser_started = await store.mark_claimed_task_execution_started(
                loser.id, "worker-b", claim_generation=loser.claim_generation
            )
            await store.complete_task(
                winner_started.id,
                {"ok": True},
                worker_id="worker-a",
                claim_generation=winner_started.claim_generation,
            )
            await store._settle_task_group_execution(winner_started)
            # Loser terminates as cancelled and drops its lease, while its execution return is never acknowledged.
            current_loser = await store.load_task(loser_started.id)
            assert current_loser is not None
            cancel_req = _task_cancellation_terminalization_request(
                current_loser,
                worker_id="worker-b",
                claim_generation=current_loser.claim_generation,
            )
            assert cancel_req is not None
            await store.terminalize_task(cancel_req)
        finally:
            await store.close()

    asyncio.run(setup())


def test_reproduces_terminal_unsettled_loser_visibility(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "groups.sqlite"
    _seed_terminal_unsettled_loser(db_path)

    # A terminal loser whose lease is cleared does not appear in `cayu task fenced`.
    assert main(["task", "fenced", "--sqlite", str(db_path), "--json"]) == 0
    fenced = json.loads(capsys.readouterr().out)
    assert fenced["tasks"] == []

    # `cayu task show loser` names its task group so an operator can jump straight to it.
    assert main(["task", "show", "loser", "--sqlite", str(db_path), "--json"]) == 0
    shown_task = json.loads(capsys.readouterr().out)
    assert shown_task["task"]["status"] == "cancelled"
    assert shown_task["task"]["task_group_id"] == "race-group"

    # Table output of `cayu task show` also prints the group id and inspection hint.
    assert main(["task", "show", "loser", "--sqlite", str(db_path)]) == 0
    task_table = capsys.readouterr().out
    assert "task_group_id" in task_table
    assert "cayu task group show race-group" in task_table

    # `cayu task group list` lists attention groups by default (excluding quiet-group).
    assert main(["task", "group", "list", "--sqlite", str(db_path), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [item["group_id"] for item in listed["groups"]] == ["race-group"]
    assert listed["groups"][0]["quiescence"]["status"] == "draining"
    assert listed["groups"][0]["quiescence"]["unsettled_task_ids"] == ["loser"]

    # `--all` returns every group; `--status` filters explicitly; `--limit`/`--after` paginate.
    assert main(["task", "group", "list", "--all", "--sqlite", str(db_path), "--json"]) == 0
    all_listed = json.loads(capsys.readouterr().out)
    assert [item["group_id"] for item in all_listed["groups"]] == ["quiet-group", "race-group"]

    assert (
        main(
            [
                "task",
                "group",
                "list",
                "--status",
                "quiescent",
                "--sqlite",
                str(db_path),
                "--json",
            ]
        )
        == 0
    )
    only_quiet = json.loads(capsys.readouterr().out)
    assert [item["group_id"] for item in only_quiet["groups"]] == ["quiet-group"]

    assert (
        main(
            [
                "task",
                "group",
                "list",
                "--all",
                "--limit",
                "1",
                "--sqlite",
                str(db_path),
                "--json",
            ]
        )
        == 0
    )
    page1 = json.loads(capsys.readouterr().out)
    assert [item["group_id"] for item in page1["groups"]] == ["quiet-group"]
    assert page1["next_after_group_id"] == "quiet-group"

    assert (
        main(
            [
                "task",
                "group",
                "list",
                "--all",
                "--after",
                "quiet-group",
                "--limit",
                "1",
                "--sqlite",
                str(db_path),
                "--json",
            ]
        )
        == 0
    )
    page2 = json.loads(capsys.readouterr().out)
    assert [item["group_id"] for item in page2["groups"]] == ["race-group"]

    # Passing both --all and --status is rejected with exit code 2.
    assert (
        main(
            [
                "task",
                "group",
                "list",
                "--all",
                "--status",
                "draining",
                "--sqlite",
                str(db_path),
            ]
        )
        == 2
    )
    capsys.readouterr()

    # `cayu task group show` details the decision, barrier, finalizer, and open execution.
    assert main(["task", "group", "show", "race-group", "--sqlite", str(db_path), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)["group"]
    assert shown["group_id"] == "race-group"
    assert shown["decision"]["status"] == "succeeded"
    assert shown["quiescence"]["status"] == "draining"
    assert shown["quiescence"]["deadline"] is not None
    assert shown["finalizer"]["task_id"] == "finalize"
    assert shown["finalizer"]["status"] == "waiting"
    assert shown["quiescence"]["unsettled_task_ids"] == ["loser"]
    assert len(shown["open_executions"]) == 1
    execution = shown["open_executions"][0]
    assert execution["task_id"] == "loser"
    assert execution["worker_id"] == "worker-b"
    assert execution["task_status"] == "cancelled"
    assert execution["kind"] == "unsettled_worker_execution"
    assert "execution_settlement" in execution["missing"]
    assert execution["next_step"]

    # Table rendering for list and show.
    assert main(["task", "group", "list", "--sqlite", str(db_path)]) == 0
    list_table = capsys.readouterr().out
    assert "race-group" in list_table and "draining" in list_table

    assert main(["task", "group", "show", "race-group", "--sqlite", str(db_path)]) == 0
    show_table = capsys.readouterr().out
    assert "Open executions" in show_table
    assert "unsettled_worker_execution" in show_table
    assert "Next steps" in show_table

    # Unknown group returns exit code 1 with clear error message.
    assert main(["task", "group", "show", "missing-group", "--sqlite", str(db_path), "--json"]) == 1
    missing = json.loads(capsys.readouterr().out)
    assert "Task group not found: missing-group" in missing["error"]["message"]


def test_task_group_routes_cli_via_server_and_application_redaction_and_errors(
    monkeypatch, capsys
) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.cli import _cloud_agent_api
    from cayu.server import ServerConfig, create_server

    secret_marker = "secret-redaction-sentinel-value"
    store = InMemoryTaskStore()

    async def seed() -> str:
        app = CayuApp(task_store=store, enable_logging=False)
        await app.create_task_group(
            TaskGroupCreate(
                group_id="api-race",
                graph=TaskGraphCreate(
                    graph_id="api-race-graph",
                    nodes=(
                        TaskGraphNode(task=TaskCreate(task_id="api-a", type="api-a")),
                        TaskGraphNode(
                            task=TaskCreate(
                                task_id="api-b",
                                type="api-b",
                                retry_policy=TaskRetryPolicy(
                                    max_attempts=2, initial_backoff_seconds=0.0
                                ),
                            )
                        ),
                        TaskGraphNode(task=TaskCreate(task_id="api-fin", type="api-fin")),
                    ),
                ),
                member_task_ids=("api-a", "api-b"),
                policy=TaskGroupPolicy(kind="first_success"),
                quiescence=TaskGroupQuiescencePolicy(timeout_seconds=60),
                finalizer_task_id="api-fin",
            )
        )
        await store.create_task(TaskCreate(task_id="standalone-task", type="standalone"))
        await app.create_task_group(
            TaskGroupCreate(
                group_id="orders/vote-1",
                graph=TaskGraphCreate(
                    graph_id="orders-vote-graph",
                    nodes=(TaskGraphNode(task=TaskCreate(task_id="order-task-1", type="order")),),
                ),
                member_task_ids=("order-task-1",),
                policy=TaskGroupPolicy(kind="all"),
            )
        )
        # Start api-b with a secret-bearing worker id, settle a retry to create a descendant,
        # start the descendant, and complete api-a so the group drains.
        claimed_b = await store.claim_task(f"worker-{secret_marker}", TaskQuery(type="api-b"))
        assert claimed_b is not None
        started_b = await store.mark_claimed_task_execution_started(
            claimed_b.id, f"worker-{secret_marker}", claim_generation=claimed_b.claim_generation
        )
        assert started_b.retry_series is not None
        retried = await store.settle_task_retry_attempt(
            TaskRetrySettlementRequest(
                task_id=started_b.id,
                worker_id=f"worker-{secret_marker}",
                lease_expires_at=started_b.lease_expires_at,
                claim_generation=started_b.claim_generation,
                causal_budget_id=started_b.retry_series.causal_budget_id,
                disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                error={"code": "retry"},
                idempotency_key="api-retry-1",
            )
        )
        assert retried.successor is not None
        await store._settle_task_group_execution(started_b)
        claimed_desc = await store.claim_task(f"worker-{secret_marker}", TaskQuery(type="api-b"))
        assert claimed_desc is not None and claimed_desc.id == retried.successor.id
        await store.mark_claimed_task_execution_started(
            claimed_desc.id,
            f"worker-{secret_marker}",
            claim_generation=claimed_desc.claim_generation,
        )
        await store.complete_task("api-a", {"ok": True})
        return claimed_desc.id

    descendant_id = asyncio.run(seed())
    app = CayuApp(
        task_store=store,
        enable_logging=False,
        secret_redactor=SecretRedactor([secret_marker]),
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        # HTTP route assertions + redaction.
        list_resp = client.get("/api/task-groups")
        assert list_resp.status_code == 200
        assert [item["group_id"] for item in list_resp.json()["groups"]] == ["api-race"]
        assert secret_marker not in list_resp.text

        show_resp = client.get("/api/task-groups/api-race")
        assert show_resp.status_code == 200
        assert secret_marker not in show_resp.text
        detail = show_resp.json()
        assert detail["group_id"] == "api-race"
        assert detail["finalizer"]["task_id"] == "api-fin"
        assert len(detail["open_executions"]) == 1
        assert detail["open_executions"][0]["task_id"] == descendant_id

        assert client.get("/api/task-groups/unknown-group").status_code == 404

        # Slash-bearing group IDs resolve through both percent-encoded and path-segmented URLs
        # as well as ApiTaskReader.
        assert client.get("/api/task-groups/orders%2Fvote-1").json()["group_id"] == "orders/vote-1"
        assert client.get("/api/task-groups/orders/vote-1").json()["group_id"] == "orders/vote-1"
        direct_reader = ApiTaskReader(
            CayuApi("http://testserver", http=cast("Any", client)),
            source={"kind": "server", "url": "http://testserver"},
        )
        slash_group = asyncio.run(direct_reader.load_task_group("orders/vote-1"))
        assert slash_group is not None and slash_group["group_id"] == "orders/vote-1"

        # GET /api/tasks/{task_id} includes task_group_id for member, finalizer, and retry descendant.
        assert client.get("/api/tasks/api-a").json()["task_group_id"] == "api-race"
        assert client.get("/api/tasks/api-fin").json()["task_group_id"] == "api-race"
        assert client.get(f"/api/tasks/{descendant_id}").json()["task_group_id"] == "api-race"
        assert client.get("/api/tasks/standalone-task").json()["task_group_id"] is None

        # CLI via --server-url and --application.
        original = CayuApi.__init__

        def through_test_client(self, base_url, *args, **kwargs):
            kwargs["http"] = client
            original(self, "http://testserver", *args, **kwargs)

        monkeypatch.setattr(CayuApi, "__init__", through_test_client)
        monkeypatch.setattr(
            _cloud_agent_api,
            "open_cloud_agent_api",
            lambda application, **kwargs: CayuApi("http://cloud.invalid"),
        )

        assert (
            main(["task", "group", "list", "--server-url", "http://127.0.0.1:8000", "--json"]) == 0
        )
        cli_list = json.loads(capsys.readouterr().out)
        assert cli_list["source"]["kind"] == "server"
        assert [item["group_id"] for item in cli_list["groups"]] == ["api-race"]

        assert (
            main(["task", "group", "show", "api-race", "--application", "sample-agent", "--json"])
            == 0
        )
        cli_show = json.loads(capsys.readouterr().out)
        assert cli_show["source"]["kind"] == "cayu_cloud"
        assert cli_show["group"]["group_id"] == "api-race"
        assert secret_marker not in json.dumps(cli_show)

        assert (
            main(
                [
                    "task",
                    "group",
                    "show",
                    "orders/vote-1",
                    "--server-url",
                    "http://127.0.0.1:8000",
                    "--json",
                ]
            )
            == 0
        )
        cli_slash = json.loads(capsys.readouterr().out)
        assert cli_slash["group"]["group_id"] == "orders/vote-1"

        assert main(["task", "show", descendant_id, "--application", "sample-agent", "--json"]) == 0
        cli_task = json.loads(capsys.readouterr().out)
        assert cli_task["task"]["task_group_id"] == "api-race"


def test_task_group_routes_scoped_access_and_unsupported_stores() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.server import ServerConfig, create_server

    # 1. Unconfigured task store -> 501.
    no_store_app = CayuApp(task_store=None, enable_logging=False)
    with TestClient(create_server(no_store_app, config=ServerConfig.local_development())) as client:
        assert client.get("/api/task-groups").status_code == 501
        assert client.get("/api/task-groups/any-group").status_code == 501

    # 2. Task store with supports_task_groups = False -> 501.
    class NoGroupsStore(InMemoryTaskStore):
        supports_task_groups = False

    no_groups_app = CayuApp(task_store=NoGroupsStore(), enable_logging=False)
    with TestClient(
        create_server(no_groups_app, config=ServerConfig.local_development())
    ) as client:
        assert client.get("/api/task-groups").status_code == 501
        assert client.get("/api/task-groups/any-group").status_code == 501

    # 2b. Custom quiescence store without optional list_task_groups / find_task_group_id:
    # admission succeeds, GET /api/task-groups returns 501, GET /api/tasks/{id} stays 200.
    from cayu.tasks.store import TaskStore

    partial_store = type(
        "LegacyQuiescenceStore",
        (InMemoryTaskStore,),
        {
            "list_task_groups": TaskStore.list_task_groups,
            "find_task_group_id": TaskStore.find_task_group_id,
        },
    )()
    partial_app = CayuApp(task_store=partial_store, enable_logging=False)
    asyncio.run(
        partial_app.create_task_group(
            TaskGroupCreate(
                group_id="legacy-group",
                graph=TaskGraphCreate(
                    graph_id="legacy-graph",
                    nodes=(TaskGraphNode(task=TaskCreate(task_id="legacy-t1", type="work")),),
                ),
                member_task_ids=("legacy-t1",),
                policy=TaskGroupPolicy(kind="all"),
                quiescence=TaskGroupQuiescencePolicy(timeout_seconds=60),
            )
        )
    )
    with TestClient(create_server(partial_app, config=ServerConfig.local_development())) as client:
        assert client.get("/api/task-groups").status_code == 501
        assert client.get("/api/task-groups/legacy-group").status_code == 200
        legacy_task = client.get("/api/tasks/legacy-t1")
        assert legacy_task.status_code == 200
        assert legacy_task.json()["task_group_id"] is None

    # 3. Scoped caller: 403 on list, 403 on foreign & missing group, 200 on own group.
    store = InMemoryTaskStore()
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

    async def seed_scoped() -> None:
        await acme.create_group(
            TaskGroupCreate(
                group_id="acme-group",
                graph=TaskGraphCreate(
                    graph_id="acme-graph",
                    nodes=(TaskGraphNode(task=TaskCreate(task_id="acme-t1", type="work")),),
                ),
                member_task_ids=("acme-t1",),
                policy=TaskGroupPolicy(kind="all"),
            ),
            labels={"org": "acme"},
        )
        await other.create_group(
            TaskGroupCreate(
                group_id="other-group",
                graph=TaskGraphCreate(
                    graph_id="other-graph",
                    nodes=(TaskGraphNode(task=TaskCreate(task_id="other-t1", type="work")),),
                ),
                member_task_ids=("other-t1",),
                policy=TaskGroupPolicy(kind="all"),
            ),
            labels={"org": "other"},
        )

    asyncio.run(seed_scoped())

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
    scoped_app = CayuApp(task_store=store, enable_logging=False)
    server = create_server(scoped_app, config=ServerConfig.local_development())

    @server.middleware("http")
    async def attach_acme_bounds(request, call_next):
        async with (
            execution_access(binding, policy, {"org": "acme"}, kind="tasks", action="read"),
            model_data_access(),
        ):
            return await call_next(request)

    with TestClient(server) as client:
        assert client.get("/api/task-groups").status_code == 403
        assert client.get("/api/task-groups/other-group").status_code == 403
        assert client.get("/api/task-groups/missing-group").status_code == 403
        own = client.get("/api/task-groups/acme-group")
        assert own.status_code == 200
        assert own.json()["group_id"] == "acme-group"
        own_task = client.get("/api/tasks/acme-t1")
        assert own_task.status_code == 200
        assert own_task.json()["task_group_id"] == "acme-group"


def test_api_task_reader_handles_older_server_without_task_group_routes() -> None:
    pytest.importorskip("fastapi")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    older = FastAPI()

    @older.get("/api/app")
    def app_info():
        return {"name": "older-agent"}

    @older.get("/api/tasks/{task_id}")
    def old_task(task_id: str):
        return {"id": task_id, "type": "work", "status": "completed"}

    with TestClient(older) as client:
        reader = ApiTaskReader(
            CayuApi("http://testserver", http=cast("Any", client)),
            source={"kind": "server", "url": "http://testserver"},
        )
        # Missing task_group_id on older GET /tasks/{task_id} normalizes to None.
        loaded = asyncio.run(reader.load_task("t-old"))
        assert loaded is not None
        assert loaded["task_group_id"] is None

        # Fresh ApiTaskReader instances (CayuApi._base is None) must probe /app on 404
        # and convert to CayuApiError("unsupported") naming GET /task-groups.
        fresh_list_reader = ApiTaskReader(
            CayuApi("http://testserver", http=cast("Any", client)),
            source={"kind": "server", "url": "http://testserver"},
        )
        with pytest.raises(CayuApiError) as list_exc:
            asyncio.run(fresh_list_reader.list_task_groups())
        assert list_exc.value.category == "unsupported"
        assert "GET /task-groups" in str(list_exc.value)

        fresh_show_reader = ApiTaskReader(
            CayuApi("http://testserver", http=cast("Any", client)),
            source={"kind": "server", "url": "http://testserver"},
        )
        with pytest.raises(CayuApiError) as show_exc:
            asyncio.run(fresh_show_reader.load_task_group("any-group"))
        assert show_exc.value.category == "unsupported"
        assert "GET /task-groups" in str(show_exc.value)

    # A non-Cayu server returning 404 on both /task-groups and /app stays "not_served".
    non_cayu = FastAPI()
    with TestClient(non_cayu) as client:
        non_cayu_reader = ApiTaskReader(
            CayuApi("http://testserver", http=cast("Any", client)),
            source={"kind": "server", "url": "http://testserver"},
        )
        with pytest.raises(CayuApiError) as non_cayu_list:
            asyncio.run(non_cayu_reader.list_task_groups())
        assert non_cayu_list.value.category == "not_served"

        non_cayu_show_reader = ApiTaskReader(
            CayuApi("http://testserver", http=cast("Any", client)),
            source={"kind": "server", "url": "http://testserver"},
        )
        with pytest.raises(CayuApiError) as non_cayu_show:
            asyncio.run(non_cayu_show_reader.load_task_group("any-group"))
        assert non_cayu_show.value.category == "not_served"


def test_store_task_reader_converts_partial_store_not_implemented_and_quotes_hint(
    tmp_path: Path, capsys
) -> None:
    from cayu.cli._task_readers import StoreTaskReader
    from cayu.tasks.store import TaskStore

    partial_store = type(
        "PartialTaskGroupStore",
        (InMemoryTaskStore,),
        {
            "list_task_groups": TaskStore.list_task_groups,
            "load_task_group": TaskStore.load_task_group,
        },
    )()
    reader = StoreTaskReader(partial_store, source={"kind": "memory"})
    with pytest.raises(CayuApiError) as list_exc:
        asyncio.run(reader.list_task_groups())
    assert list_exc.value.category == "unsupported"

    with pytest.raises(CayuApiError) as show_exc:
        asyncio.run(reader.load_task_group("any-group"))
    assert show_exc.value.category == "unsupported"

    # A task group id with spaces is shell-quoted in `cayu task show`'s copy-paste hint.
    db_path = tmp_path / "quoted.sqlite"

    async def seed_spaced() -> None:
        store = SQLiteTaskStore(db_path, schema_mode=SchemaMode.CREATE)
        try:
            app = CayuApp(task_store=store, enable_logging=False)
            await app.create_task_group(
                TaskGroupCreate(
                    group_id="my group",
                    graph=TaskGraphCreate(
                        graph_id="spaced-graph",
                        nodes=(TaskGraphNode(task=TaskCreate(task_id="spaced-task", type="work")),),
                    ),
                    member_task_ids=("spaced-task",),
                    policy=TaskGroupPolicy(kind="all"),
                )
            )
        finally:
            await store.close()

    asyncio.run(seed_spaced())
    assert main(["task", "show", "spaced-task", "--sqlite", str(db_path)]) == 0
    out = capsys.readouterr().out
    assert "cayu task group show 'my group'" in out
