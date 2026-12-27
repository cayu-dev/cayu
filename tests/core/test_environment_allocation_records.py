"""Where an environment allocation's records go, and who sees which part of them."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from tests.core.test_environment_allocation_record_faults import Factory, World
from tests.core.test_environment_allocation_recovery import (
    _close_store,
    _create_session,
    _open_store,
    allocation_store_case,  # noqa: F401
)
from tests.core.test_support_bundles import _context
from tests.evals.test_candidate_runtime_outcomes import _note_step, _NoteTool

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.budgets.run_limits import RunLimits
from cayu.cli import main
from cayu.environments import (
    EnvironmentAllocationIntent,
    EnvironmentFactoryOperation,
    EnvironmentSpec,
)
from cayu.evals import (
    EvalCase,
    EvalSuite,
    FinalOutputContains,
    ScriptedModelProvider,
    run_eval_suite,
    trajectory_from_session,
)
from cayu.events import EventType, _validate_custom_event_type
from cayu.providers import ModelStreamEvent
from cayu.runtime._checkpoint_store import runtime_checkpoint_session_store
from cayu.runtime._environment_allocation import DurableEnvironmentAllocationContext
from cayu.runtime._environment_allocation_records import (
    allocation_event,
    load_allocation_event,
    publish_allocation_step,
)
from cayu.runtime.evidence import (
    RuntimeEvidenceRequest,
    RuntimeEvidenceWarningCode,
    runtime_evidence,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.server import ServerConfig, create_server
from cayu.sessions import InMemorySessionStore, SessionStore
from cayu.storage import SQLiteSessionStore
from cayu.support_bundles import builtin_support_collectors, collect_support_bundle

SESSION_ID = "sess_records"


def sandboxed_app(store: SessionStore, *turns: list[ModelStreamEvent]) -> tuple[CayuApp, World]:
    world = World()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(ScriptedModelProvider(list(turns)), default=True)
    app.register_agent(AgentSpec(name="agent", model="fake-model"), tools=[_NoteTool()])
    app.register_environment_factory(
        EnvironmentSpec(
            name="sandbox",
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:sandbox", behavior_version="1", implementation_version="1"
            ),
        ),
        Factory(world, by_name=False, attests=True, keeps_interrupted=True),
        default=True,
    )
    return app, world


def answer(text: str = "done") -> list[ModelStreamEvent]:
    return [ModelStreamEvent.text_delta(text), ModelStreamEvent.completed({})]


def request(**values: Any) -> RunRequest:
    return RunRequest(agent_name="agent", messages=[Message.text("user", "work")], **values)


async def run_session(store: SessionStore) -> tuple[CayuApp, dict[str, Any]]:
    app, _ = sandboxed_app(store, answer())
    events = [event async for event in app.run(request(session_id=SESSION_ID))]
    assert events[-1].type is EventType.SESSION_COMPLETED
    assert EventType.ENVIRONMENT_ALLOCATION not in {event.type for event in events}
    facts: dict[str, Any] = {}
    for event in await store.load_events(SESSION_ID):
        if event.type == EventType.ENVIRONMENT_ALLOCATION:
            facts |= event.payload
    return app, facts


def test_every_stored_event_type_has_a_value_and_an_earlier_release_reads_it() -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        await run_session(store)
        types = [event.type for event in await store.load_events(SESSION_ID)]
        # Application code reads `event.type.value` of every event a session holds.
        assert "custom.cayu.environment.allocation" in [kind.value for kind in types]
        assert all(type(kind) is EventType for kind in types)

    asyncio.run(scenario())
    # An earlier release takes a type it doesn't know only in the `custom.` namespace.
    assert _validate_custom_event_type(EventType.ENVIRONMENT_ALLOCATION.value)


def test_a_provider_id_that_is_no_string_is_left_out_of_the_record(monkeypatch) -> None:
    named = DurableEnvironmentAllocationContext.name_resource

    def numeric(self, *, resource_id=None, resource_name=None) -> None:
        named(self, resource_id=resource_id and 123, resource_name=resource_name)

    monkeypatch.setattr(DurableEnvironmentAllocationContext, "name_resource", numeric)
    _, facts = asyncio.run(run_session(InMemorySessionStore()))
    assert facts["allocation_id"] and "resource_id" not in facts


def test_a_step_commits_with_its_checkpoint_change(allocation_store_case) -> None:  # noqa: F811
    async def scenario() -> None:
        raw = await _open_store(allocation_store_case)
        session_id = f"sess_{uuid4().hex}"
        intent = EnvironmentAllocationIntent(
            allocation_id=f"ealloc_{uuid4().hex}",
            session_id=session_id,
            environment_name="sandbox",
            provider="fake",
            adapter_generation="fake.v1",
            requested_operation=EnvironmentFactoryOperation.CREATE,
        )
        store = runtime_checkpoint_session_store(raw)

        def note(text: str):
            def transform(_session: Any, current: dict[str, Any] | None) -> dict[str, Any]:
                return {**(current or {}), "test_note": text}

            return transform

        def refuse(_session: Any, _current: Any) -> dict[str, Any]:
            raise RuntimeError("lost its expected state")

        async def stored() -> tuple[Any, bool, str | None]:
            checkpoint = await store.load_checkpoint(session_id) or {}
            prepared = await load_allocation_event(store, intent, "prepared")
            ended = await load_allocation_event(store, intent, "disposed")
            return (
                checkpoint.get("test_note"),
                prepared is not None,
                None if ended is None else ended.payload["proof"],
            )

        async def publish(transform: Any, step: Any, **facts: str) -> None:
            event = allocation_event(intent, step, **facts)
            await publish_allocation_step(store, session_id, transform, event)

        try:
            await _create_session(raw, session_id=session_id)
            with pytest.raises(RuntimeError, match="expected state"):
                await publish(refuse, "prepared")
            assert await stored() == (None, False, None)
            await publish(note("prepared"), "prepared")
            assert await stored() == ("prepared", True, None)
            # Another writer of the same step loses as a whole.
            with pytest.raises(ValueError, match="already exists"):
                await publish(note("again"), "prepared")
            assert await stored() == ("prepared", True, None)
            await publish(note("gone"), "disposed", proof="finalized")
            assert await stored() == ("gone", True, "finalized")
            # A later proof of the same ending changes the checkpoint, not the record.
            await publish(note("retired"), "disposed", proof="attested")
            assert await stored() == ("retired", True, "finalized")
        finally:
            await _close_store(raw)

    asyncio.run(scenario())


def test_the_records_name_the_resource_only_to_the_store(tmp_path, capsys) -> None:
    database = tmp_path / "sessions.sqlite"

    async def shown() -> tuple[dict[str, Any], list[str]]:
        store = SQLiteSessionStore(database)
        try:
            app, facts = await run_session(store)
            evidence = await runtime_evidence(
                app,
                RuntimeEvidenceRequest(root_session_id=SESSION_ID, max_sessions=1, max_events=500),
            )
            assert RuntimeEvidenceWarningCode.UNKNOWN_EVENT_TYPE not in {
                warning.code for warning in evidence.warnings
            }
            trajectory = await trajectory_from_session(app, SESSION_ID)
            assert EventType.ENVIRONMENT_ALLOCATION not in {e.type for e in trajectory.events}
            bundle = await collect_support_bundle(
                _context(app=app), builtin_support_collectors(session_selectors=(SESSION_ID,))
            )
            return facts, [
                evidence.model_dump_json(),
                trajectory.model_dump_json(),
                bundle.model_dump_json(),
            ]
        finally:
            await store.close()

    facts, texts = asyncio.run(shown())
    names = (facts["resource_id"], facts["resource_name"])
    assert names == ("container-1", f"name-{facts['allocation_id']}")

    store = SQLiteSessionStore(database)
    app, _ = sandboxed_app(store)
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        for path in (
            "events",
            "events/stream",
            "event-heads",
            "trace",
            "timing",
            "state",
            "summary",
            "interactions",
        ):
            response = client.get(f"/api/sessions/{SESSION_ID}/{path}")
            assert response.status_code == 200, (path, response.text)
            texts.append(response.text)
        listed = client.get(f"/api/sessions/{SESSION_ID}/events").json()["events"]
    asyncio.run(store.close())

    for command in ("show", "overview"):
        assert main(["session", command, SESSION_ID, "--sqlite", str(database)]) == 0
        texts.append(capsys.readouterr().out)
    command = ["events", SESSION_ID, "--include-payload", "4096", "--sqlite", str(database)]
    assert main(["session", *command]) == 0
    texts.append(capsys.readouterr().out)
    assert facts["allocation_id"] in texts[-1]

    records = [e["payload"] for e in listed if e["type"] == EventType.ENVIRONMENT_ALLOCATION]
    assert [r["phase"] for r in records] == ["prepared", "acknowledged", "disposed"]
    assert records[-1]["proof"] == "finalized"

    for text in texts:
        assert not any(name in text for name in names), text[:2000]


@pytest.mark.parametrize("limited", [False, True])
def test_an_eval_of_a_sandboxed_agent_keeps_complete_evidence(limited: bool) -> None:
    """The run doesn't emit the records, so the evidence must not miss them in the run."""

    async def scenario() -> None:
        store = InMemorySessionStore()
        turns = [_note_step("call-1"), _note_step("call-2")] if limited else [answer("one")]
        app, _ = sandboxed_app(store, *turns)
        run = request(limits=RunLimits(max_total_tokens=5) if limited else RunLimits())
        case = EvalCase(id="case", request=run, assertions=[FinalOutputContains("one")])
        result = await run_eval_suite(app, EvalSuite(id="suite", cases=[case]))
        (trial,) = result.cases[0].trials
        assert trial.evidence_complete, trial.error
        assert (trial.execution_limit is not None) is limited
        assert trial.session_id is not None
        stored = await store.load_events(trial.session_id)
        assert EventType.ENVIRONMENT_ALLOCATION in {event.type for event in stored}
        assert EventType.ENVIRONMENT_ALLOCATION not in json.dumps(trial.model_dump(mode="json"))

    asyncio.run(scenario())
