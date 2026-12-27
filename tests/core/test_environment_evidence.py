"""``environment_evidence``: what a session's events prove about its sandboxes and bindings.

Every test reads events that a run stored. An earlier release's events are a run's own, less
what that release didn't write.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.core.test_environment_allocation_record_faults import (
    SESSION_ID as FAULT_SESSION_ID,
)
from tests.core.test_environment_allocation_record_faults import (
    Binding,
    Case,
    Provider,
    World,
    faulty_store_calls,  # noqa: F401 - makes the stores of the fault cases fail
    run_with_fault,
)
from tests.core.test_environment_allocation_records import SESSION_ID, run_session
from tests.core.test_human_review import identity
from tests.core.test_prepared_admission_public import native_stores as native_stores
from tests.core.test_producer_queued_answer import queue_behind_answer
from tests.core.test_producer_unsaved_workspace import ENVIRONMENT as PRODUCER_ENVIRONMENT
from tests.core.test_producer_unsaved_workspace import answering_producer
from tests.egress.test_aws_lambda_microvm_recoverable_allocation import (
    _skip_guest_preflight,  # noqa: F401 - the fake MicroVM has no guest to prepare
)
from tests.egress.test_sandbox_coding import _EditTool, _ExternalWriterTool, _project, _run_session
from tests.environments.test_aws_lambda_microvm_factory import (
    LambdaWorld,
    WritePlan,
    _fast_client_token_retries,  # noqa: F401
    call,
    done,
)
from tests.environments.test_lambda_microvm_shared_allocations import _PlanThenSolve, _ReadPlan

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.cli import main
from cayu.cli import session as session_cli
from cayu.cli._agent_session_reader import AgentSessionReader
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryResult,
    EnvironmentSpec,
    SyncBinding,
)
from cayu.events import EventType
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.sessions import InMemorySessionStore, SessionEnvironmentEvidence, environment_evidence
from cayu.sessions._environment_evidence import _evidence
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import EventRecord
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import SQLiteSessionStore
from cayu.workspaces import LocalWorkspace

IDENTITY = identity("sandbox")


class Turns(Provider):
    """One model turn for each outcome: ``complete``, ``fail`` or ``interrupt``."""

    def __init__(self, *outcomes: str) -> None:
        self._outcomes = iter(outcomes)

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self._outcome = next(self._outcomes)
        async for event in super().stream(request):
            yield event


def records(store: InMemorySessionStore, session_id: str) -> list[EventRecord]:
    query = EventQuery(session_id=session_id, limit=5000)
    return asyncio.run(InMemorySessionStore.query_events(store, query))


def fault_case(
    *outcomes: str, by_name: bool = False
) -> tuple[SessionEnvironmentEvidence, list[EventRecord]]:
    case = Case(by_name=by_name, attests=True, keeps_interrupted=True, outcomes=outcomes)
    store = InMemorySessionStore()
    case.run(store)
    stored = records(store, FAULT_SESSION_ID)
    return _evidence(FAULT_SESSION_ID, stored), stored


def less(
    stored: list[EventRecord], keeps: Callable[[EventType, dict[str, Any]], dict[str, Any] | None]
) -> list[EventRecord]:
    """``stored`` with each payload as ``keeps`` returns it, without those it drops."""

    return [
        record.model_copy(update={"event": record.event.model_copy(update={"payload": payload})})
        for record in stored
        if (payload := keeps(EventType(record.event.type), dict(record.event.payload))) is not None
    ]


def endings(evidence: SessionEnvironmentEvidence) -> list[tuple[bool, str, str | None]]:
    return [
        (item.allocation_id is not None, item.disposal, item.disposal_proof)
        for item in evidence.allocations
    ]


@pytest.mark.parametrize(
    ("outcomes", "by_name", "expected"),
    [
        (("complete",), False, [(True, "disposed", "finalized")]),
        # The sandbox was kept, so nothing says that it is gone.
        (("interrupt",), False, [(True, "unknown", None)]),
        # A reconnect is no second sandbox.
        (("interrupt", "interrupt", "complete"), False, [(True, "disposed", "finalized")]),
        (("fail", "complete"), False, [(True, "disposed", "finalized")] * 2),
        (("complete", "complete"), True, [(True, "disposed", "attested"), (True, "unknown", None)]),
    ],
)
def test_each_sandbox_is_listed_once_with_its_proven_ending(outcomes, by_name, expected) -> None:
    evidence, stored = fault_case(*outcomes, by_name=by_name)
    assert evidence.session_start_stored
    assert endings(evidence) == expected
    assert {item.factory_type for item in evidence.allocations} == {"Factory"}
    assert [item.bind for item in evidence.bindings] == ["completed"] * len(outcomes)
    assert {item.copy_back for item in evidence.bindings} == {"unknown"}
    completed = [r.event for r in stored if r.event.type == EventType.ENVIRONMENT_FACTORY_COMPLETED]
    # A reconnect names the sandbox it reconnected to.
    assert all(event.payload["allocation_id"] for event in completed)
    assert len({event.payload["allocation_id"] for event in completed}) == len(expected)


def test_an_earlier_releases_reconnect_is_no_second_sandbox() -> None:
    _, stored = fault_case("interrupt", "complete")
    first = next(r for r in stored if r.event.type == EventType.ENVIRONMENT_FACTORY_COMPLETED)

    def unnamed(kind: EventType, payload: dict[str, Any]) -> dict[str, Any]:
        if kind is EventType.ENVIRONMENT_FACTORY_COMPLETED and payload != first.event.payload:
            del payload["allocation_id"]
        return payload

    def without_records(kind: EventType, payload: dict[str, Any]) -> dict[str, Any] | None:
        return None if kind is EventType.ENVIRONMENT_ALLOCATION else unnamed(kind, payload)

    # The release before named only what it created, the one before that kept no records.
    assert endings(_evidence("s", less(stored, unnamed))) == [(True, "disposed", "finalized")]
    assert endings(_evidence("s", less(stored, without_records))) == [(True, "unknown", None)]


@pytest.mark.parametrize("group", range(4))
def test_no_answer_is_ahead_of_the_containers(group: int, monkeypatch) -> None:
    seen: list[InMemorySessionStore] = []
    run = Case.run

    def remember(self: Case, store: InMemorySessionStore) -> None:
        seen.append(store)
        run(self, store)

    monkeypatch.setattr(Case, "run", remember)
    for seed in range(group, 24, 4):
        case = run_with_fault(seed)
        case.world.dead, case.world.faults = False, []
        evidence = _evidence(FAULT_SESSION_ID, records(seen[-1], FAULT_SESSION_ID))
        found = {item.allocation_id: item for item in evidence.allocations if item.allocation_id}
        named = [item for item in evidence.allocations if item.allocation_id]
        what = (seed, case.describe())
        assert len(found) == len(named), what
        assert set(case.world.created.values()) <= set(found), what
        for allocation in case.world.living.values():
            assert found[allocation].disposal == "unknown", what
        for allocation in case.world.created.values():
            assert found[allocation].disposal != "never_created", what


class _UnnamedFactory(EnvironmentFactory):
    """A factory that doesn't name its allocations, as one without a durable scope."""

    execution_profile_identity = IDENTITY
    secret_resolution_scope = "static"

    async def create(self, request: Any) -> EnvironmentFactoryResult:
        binding = Binding(World(), "container", keeps_interrupted=True)
        return EnvironmentFactoryResult(
            environment=Environment(
                EnvironmentSpec(name=request.environment_name), binding=binding
            ),
            reconnect_metadata={"container_id": "container"},
        )


def test_a_reconnect_of_an_unnamed_sandbox_is_no_second_one() -> None:
    async def scenario() -> tuple[SessionEnvironmentEvidence, ...]:
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(Turns("interrupt", "complete"), default=True)
        app.register_agent(AgentSpec(name="agent", model="fake-model"))
        app.register_environment_factory(
            EnvironmentSpec(name="sandbox", execution_profile_identity=IDENTITY),
            _UnnamedFactory(),
            default=True,
        )
        messages = [Message.text("user", "go")]

        async def interrupt() -> None:
            async for _ in app.interrupt_session(InterruptSessionRequest(session_id="s")):
                pass

        async with asyncio.TaskGroup() as tasks:
            async for event in app.run(
                RunRequest(agent_name="agent", session_id="s", messages=messages)
            ):
                if event.type is EventType.MODEL_TEXT_DELTA:
                    tasks.create_task(interrupt())
        async for _ in app.resume(ResumeRequest(session_id="s", messages=messages)):
            pass
        return await environment_evidence(store, session_ids=["s"])

    (evidence,) = asyncio.run(scenario())
    assert len(evidence.bindings) == 2
    assert endings(evidence) == [(False, "unknown", None)]


def _sync_app(tmp_path: Path, store: Any, *outcomes: str, **options: Any) -> CayuApp:
    source, target = tmp_path / "source", tmp_path / "target"
    for path in (source, target):
        path.mkdir()
    (source / "a.txt").write_text("a")
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(Turns(*outcomes))
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    app.register_environment(
        Environment(
            EnvironmentSpec(name="sync"),
            workspace=LocalWorkspace(source, workspace_id="source"),
            binding=SyncBinding(
                target_workspace=LocalWorkspace(target, workspace_id="target"),
                copy_back_scope="all",
                **options,
            ),
        ),
        default=True,
    )
    return app


@pytest.mark.parametrize(
    ("sync_back", "turn", "expected"),
    [
        ("always", "complete", ("completed", "published", 1)),
        ("on_success", "complete", ("completed", "published", 1)),
        ("on_success", "fail", ("failed", "not_published", None)),
        ("never", "complete", ("completed", "not_published", None)),
    ],
)
def test_a_copy_back_is_what_its_policy_and_receipt_prove(
    tmp_path, sync_back, turn, expected
) -> None:
    async def scenario() -> tuple[SessionEnvironmentEvidence, ...]:
        store = InMemorySessionStore()
        app = _sync_app(tmp_path, store, turn, sync_back=sync_back)
        messages = [Message.text("user", "go")]
        async for _ in app.run(
            RunRequest(agent_name="assistant", session_id="s", messages=messages)
        ):
            pass
        return await environment_evidence(store, session_ids=["s"])

    (evidence,) = asyncio.run(scenario())
    (binding,) = evidence.bindings
    assert (binding.outcome, binding.copy_back, binding.copied_files) == expected
    assert binding.finalization == "completed" and binding.started_at and binding.finalized_at
    assert evidence.allocations == ()


def test_an_environment_bound_again_has_a_second_binding(tmp_path) -> None:
    async def scenario() -> tuple[SessionEnvironmentEvidence, ...]:
        store = InMemorySessionStore()
        app = _sync_app(tmp_path, store, "complete", "fail", sync_back="on_success")
        messages = [Message.text("user", "go")]
        async for _ in app.run(
            RunRequest(agent_name="assistant", session_id="s", messages=messages)
        ):
            pass
        async for _ in app.resume(ResumeRequest(session_id="s", messages=messages)):
            pass
        return await environment_evidence(store, session_ids=["s"])

    (evidence,) = asyncio.run(scenario())
    first, second = evidence.bindings
    # The registration is the same, so its id is too.
    assert first.binding_generation_id == second.binding_generation_id
    assert (first.outcome, first.copy_back, first.copied_files) == ("completed", "published", 1)
    assert (second.outcome, second.copy_back, second.copied_files) == (
        "failed",
        "not_published",
        None,
    )
    assert first.finalized_at < second.started_at


@pytest.mark.parametrize(
    ("sync_back", "copy_back"), [("on_success", "unknown"), ("never", "not_published")]
)
def test_an_attempt_without_an_end_may_have_written(tmp_path, sync_back, copy_back) -> None:
    async def run() -> list[EventRecord]:
        store = InMemorySessionStore()
        app = _sync_app(tmp_path, store, "fail", sync_back=sync_back)
        messages = [Message.text("user", "go")]
        async for _ in app.run(
            RunRequest(agent_name="assistant", session_id="s", messages=messages)
        ):
            pass
        return await store.query_events(EventQuery(session_id="s", limit=5000))

    stored = asyncio.run(run())
    assert _evidence("s", stored).bindings[0].copy_back == "not_published"
    # A worker lost during a finalization leaves its start, and the next one starts again.
    start = EventType.ENVIRONMENT_BINDING_FINALIZE_STARTED
    twice = [r for record in stored for r in [record] * (1 + (record.event.type == start))]
    (binding,) = _evidence("s", twice).bindings
    assert (binding.finalization, binding.copy_back) == ("completed", copy_back)


class _FullAfterOneFile(LocalWorkspace):
    """A source that takes one file of a copy-back and then no more."""

    full = True

    async def write_bytes(self, path: str, content: bytes) -> None:
        if self.full and path == "b.txt":
            raise OSError("No space left on device")
        await super().write_bytes(path, content)


@pytest.mark.anyio
async def test_a_failed_copy_of_a_completed_turn_is_not_called_unpublished(
    native_stores, monkeypatch, tmp_path
) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()

    def edit() -> None:
        for name in ("a.txt", "b.txt"):
            (target / name).write_text("edited")

    queue_behind_answer(monkeypatch, before=edit)
    environment = Environment(
        PRODUCER_ENVIRONMENT,
        workspace=_FullAfterOneFile(source, workspace_id="source"),
        binding=SyncBinding(
            target_workspace=LocalWorkspace(target, workspace_id="target"), sync_back="on_success"
        ),
    )
    _, _, session, _, _, execute = await answering_producer(
        native_stores, monkeypatch, None, environment=environment
    )
    with contextlib.suppress(RuntimeError):
        await execute()
    assert [path.name for path in source.iterdir()] == ["a.txt"]
    (evidence,) = await environment_evidence(native_stores[1], session_ids=[session.id])
    (binding,) = evidence.bindings
    assert (binding.outcome, binding.finalization) == ("interrupted", "failed")
    assert (binding.copy_back, binding.copied_files) == ("unknown", None)


@pytest.mark.parametrize("conflict", [False, True])
def test_a_copy_back_behind_virtual_egress_is_known(tmp_path, conflict) -> None:
    source, disk = _project(tmp_path)
    tool = _ExternalWriterTool(source) if conflict else _EditTool()
    events = _run_session(tmp_path, source, disk, tool)
    stored = [EventRecord(sequence=i, event=event) for i, event in enumerate(events, start=1)]
    (binding,) = _evidence("coding", stored).bindings
    assert (source / "calc_fixed.py").exists() is not conflict
    assert (binding.finalization, binding.copy_back) == (
        ("failed", "unknown") if conflict else ("completed", "published")
    )
    assert (binding.copied_files is None) is conflict


@pytest.mark.parametrize("shared", [False, True])
def test_a_microvm_is_gone_only_where_its_own_session_recorded_it(tmp_path, shared) -> None:
    world = LambdaWorld(tmp_path)

    async def scenario() -> tuple[SessionEnvironmentEvidence, ...]:
        agents = {"planner": [WritePlan()], "solver": [_ReadPlan()]}
        app = world.app(call("write_plan"), done(), call("read_plan"), done(), agents=agents)
        try:
            if shared:
                stream = _PlanThenSolve(app, solve=True).run("run")
            else:
                messages = [Message.text("user", "plan")]
                stream = app.run(
                    RunRequest(session_id="solo", agent_name="planner", messages=messages)
                )
            async for _ in stream:
                pass
            with sqlite3.connect(world.database) as connection:
                sessions = [row[0] for row in connection.execute("SELECT id FROM cayu_sessions")]
            return await environment_evidence(app.session_store, session_ids=sessions)
        finally:
            await world.close()

    found = [item for item in asyncio.run(scenario()) if item.allocations]
    (microvm,) = world.model.created_ids()
    assert world.state(microvm) == "TERMINATED"
    if shared:
        # The run owns the MicroVM and no session's events say what became of it.
        assert [endings(item) for item in found] == [[(False, "unknown", None)]] * 2
    else:
        assert [endings(item) for item in found] == [[(True, "disposed", "finalized")]]
        assert found[0].allocations[0].resource_id == microvm
    # Its own disk is the workspace, so no copy-back is claimed or denied.
    assert {b.copy_back for item in found for b in item.bindings} == {"unknown"}


def test_a_session_without_its_first_events_says_so() -> None:
    _, stored = fault_case("fail", "complete")
    ended = next(i for i, r in enumerate(stored) if r.event.payload.get("proof") == "finalized")
    # What pruning leaves when it stops between the two invocations.
    evidence = _evidence("s", stored[ended + 1 :])
    assert not evidence.session_start_stored
    assert endings(evidence) == [(True, "disposed", "finalized")]


def test_a_session_that_does_not_exist_is_an_error() -> None:
    with pytest.raises(KeyError):
        asyncio.run(environment_evidence(InMemorySessionStore(), session_ids=["missing"]))


def test_the_command_names_the_sandbox_and_the_server_does_not(
    tmp_path, capsys, monkeypatch
) -> None:
    path = tmp_path / "sessions.sqlite"

    async def prepare() -> tuple[CayuApp, dict]:
        return await run_session(SQLiteSessionStore(path))

    app, facts = asyncio.run(prepare())
    capsys.readouterr()
    command = ["session", "environments", SESSION_ID, "--sqlite", str(path)]
    assert main([*command, "--json"]) == 0
    (allocation,) = json.loads(capsys.readouterr().out)["allocations"]
    assert allocation["resource_id"] == facts["resource_id"]
    assert main([*command, "--table"]) == 0
    table = capsys.readouterr()
    assert "disposed" in table.out and facts["resource_id"] in table.out and not table.err

    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        response = client.get(f"/api/sessions/{SESSION_ID}/environments")
        assert response.status_code == 200, response.text
        (allocation,) = response.json()["allocations"]
        assert allocation["disposal"] == "disposed" and allocation["resource_named"] is True
        for name in ("allocation_id", "resource_id", "resource_name"):
            assert facts[name] not in response.text
        assert client.get("/api/sessions/missing/environments").status_code == 404

        class Api:
            """A running Agent's API, as the command reaches it."""

            def get(self, path: str, **_options: object) -> dict:
                return client.get(f"/api{path}").json()

            def close(self) -> None: ...

        monkeypatch.setattr(
            session_cli, "_open_server_reader", lambda _args: AgentSessionReader(Api())
        )
        remote = ["session", "environments", SESSION_ID, "--server-url", "http://127.0.0.1:1"]
        assert main([*remote, "--table"]) == 0
    table = capsys.readouterr()
    assert "disposed" in table.out and "finalized" in table.out
    assert facts["resource_id"] not in table.out
