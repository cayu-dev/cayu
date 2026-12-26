"""A reviewed build may advance exactly one enrolled standing session."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import patch

import pytest
from tests.core.test_delivery_completion_proof import _SQLiteOwner
from tests.core.test_runtime_tool_exposure import _RecordingTool, _tool_names

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime._first_delivery import _deliver_first_text_run, _FirstDeliveryPin
from cayu.runtime._settled_delivery import _deliver_settled_text_resume, _SettledDeliveryPin
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.standing import StandingScope, register_standing_agent, register_standing_deployment
from cayu.standing_deployment import (
    StandingDeployment,
    _key,
    _prepare_deployment,
    _publish_enrollment,
)
from cayu.tools.exposure import ToolCapabilityCeiling

_SCOPE = ("tasks", "sessions", "caller", "access")


class _Registry:
    def __init__(self):
        self.records = {}
        self.current = True
        self.held = False

    async def load(self, key):
        return self.records.get(key)

    async def compare_and_set(self, key, expected, value):
        if self.records.get(key) != expected:
            return False
        self.records[key] = value
        return True

    @asynccontextmanager
    async def lease(self, deployment, event):
        assert not self.held and deployment.registry is self and event
        self.held = True
        try:
            yield lambda: self.current and self.held
        finally:
            self.held = False


class _Tool(_RecordingTool):
    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version="1", implementation_version="1"
        )


class _Provider(ScriptedModelProvider):
    @property
    def execution_profile_identity(self):
        return ExecutionProfileBehaviorIdentity(
            name=self.name, behavior_version="1", implementation_version="1"
        )

    def __init__(self, invoke=None, *, turns=1):
        batches = []
        if invoke:
            batches.append(
                [
                    ModelStreamEvent.tool_call(id="call", name=invoke, arguments={"value": "go"}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            )
        for _ in range(turns):
            batches.append([ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()])
        super().__init__(batches)


def _app(store, tools, provider, **kwargs):
    app = CayuApp(session_store=store, enable_logging=False, **kwargs)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="plain", model="plain"), tools=tools)
    return app


async def _approved(app, registry, revision, additions=()):
    reviewed = await app.inspect_candidate_execution_profile("plain")
    return StandingDeployment(
        revision=revision,
        registry=registry,
        lease=registry.lease,
        reason="Install reviewed tools.",
        actor=ResolutionActor(subject="operator", source=ResolutionActorSource.SYSTEM),
        profile_fingerprint=reviewed.execution_profile.fingerprint,
        catalogue=tuple(app.get_agent("plain").tools),
        additions=additions,
    )


async def _turn(app, path, deployment, event, previous=None, *, publish=True):
    pin = (
        _FirstDeliveryPin("thread", "plain", event)
        if previous is None
        else _SettledDeliveryPin(
            "thread", previous.session_instance_id, previous.released_run_epoch, "plain", event
        )
    )
    owner = _SQLiteOwner(
        path, kind="first" if previous is None else "settled", key=("sessions", "access", event)
    )
    async with _prepare_deployment(
        app, deployment, scope=_SCOPE, pin=pin, event_key=event, previous=previous
    ) as approval:
        assert approval and approval.stage
        if isinstance(pin, _FirstDeliveryPin):
            assert approval.grant is None
            await _deliver_first_text_run(app, owner, pin=pin, approval=approval)
            result = await _deliver_first_text_run(app, owner, pin=pin)
        else:
            await _deliver_settled_text_resume(
                app, owner, pin=pin, deployment=approval.grant, approval=approval
            )
            result = await _deliver_settled_text_resume(app, owner, pin=pin)
    assert result and result.completion
    if publish:
        await _publish_enrollment(
            app,
            deployment,
            scope=_SCOPE,
            event_key=event,
            pin=pin,
            proof=result.completion,
            stage=approval.stage,
        )
    return pin, result.completion, approval.stage


def test_original_catalogue_survives_lost_publication_and_two_upgrades(tmp_path):
    async def scenario():
        store, registry = InMemorySessionStore(), _Registry()
        path = tmp_path / "steps.sqlite"
        async with _app(store, [_Tool("read"), _Tool("hidden")], _Provider()) as app:
            initial = await _approved(app, registry, "one")
            run = app._run_private

            def restricted(request, **kwargs):
                ceiling = ToolCapabilityCeiling(tool_names=("read",))
                return run(
                    request.model_copy(update={"tool_capability_ceiling": ceiling}), **kwargs
                )

            with patch.object(app, "_run_private", restricted):
                first, creation, stage = await _turn(app, path, initial, "one", publish=False)
        previous = creation
        for revision, names in (("two", ("read", "write")), ("three", ("write", "list"))):
            tool = _Tool(names[-1])
            provider = _Provider(tool.name)
            async with _app(store, [_Tool(names[0]), _Tool("hidden"), tool], provider) as app:
                # A rollout may also approve a tool already hidden on this thread.
                approved = await _approved(app, registry, revision, ("hidden", tool.name))
                if revision == "two":
                    for _ in range(2):
                        await _publish_enrollment(
                            app,
                            approved,
                            scope=_SCOPE,
                            event_key="one",
                            pin=first,
                            proof=creation,
                            stage=stage,
                        )
                pin, previous, _ = await _turn(app, path, approved, revision, previous)
                assert tool.calls == [{"value": "go"}]
                key = _key(_SCOPE, pin, instance=creation.session_instance_id)
                saved = json.loads(registry.records[key])
                assert saved["creation"]["completion_event_id"] == creation.completion_event_id
                assert saved["latest"]["completion_event_id"] == previous.completion_event_id
                assert saved["catalogue"] == [names[0], "hidden", tool.name]
                assert saved["ceiling"] == _tool_names(provider.requests[0]) == list(names)
                assert saved["revision"] == revision
                assert not registry.held

    asyncio.run(scenario())


def test_refusal_before_election_and_compatible_strict_turn(tmp_path):
    async def scenario():
        store, registry = InMemorySessionStore(), _Registry()
        async with _app(store, [_Tool("read")], _Provider()) as app:
            approved = await _approved(app, registry, "one")
            _, previous, _ = await _turn(app, tmp_path / "steps.sqlite", approved, "one")
            pin = _SettledDeliveryPin("thread", previous.session_instance_id, 2, "plain", "two")
            async with _prepare_deployment(
                app, "strict", scope=_SCOPE, event_key="two", pin=pin, previous=previous
            ) as grant:
                assert grant is None
        provider = _Provider()
        async with _app(store, [_Tool("read"), _Tool("write")], provider) as app:
            approved = await _approved(app, registry, "two", ("write",))

            async def denied(setting, scope=_SCOPE, proof=previous):
                with pytest.raises(PermissionError):
                    async with _prepare_deployment(
                        app, setting, scope=scope, event_key="two", pin=pin, previous=proof
                    ):
                        pytest.fail("unexpected authorization")

            await denied("strict")
            await denied(replace(approved, additions=()))
            await denied(replace(approved, profile_fingerprint="0" * 64))
            await denied(replace(approved, catalogue=("write",)))
            await denied(approved, proof=replace(previous, completion_event_id="wrong"))
            for index in range(4):
                scope = list(_SCOPE)
                scope[index] = "another"
                await denied(approved, tuple(scope))
            async with _prepare_deployment(
                app, approved, scope=_SCOPE, pin=pin, event_key="two", previous=previous
            ) as grant:
                assert grant is not None
                grant.require_current()
                registry.current = False
                with pytest.raises(PermissionError):
                    grant.require_current()
            await denied(approved)
            assert not provider.requests
            session = await store.load("thread")
            assert session and session.run_epoch == 2

    asyncio.run(scenario())


def test_inherited_build_across_reopened_workers(tmp_path):
    from tests.core.test_standing import _Clock, _stores, _work_once
    from tests.core.test_standing_adoption import _Tool as ConfiguredTool

    from cayu.tasks import TaskStatus

    async def scenario():
        clock, registry = _Clock(), _Registry()
        original = None
        for event, names, setting, invoke, count in (
            ("start", ("read", "old"), "first", "read", 0),
            ("add", ("read", "old", "new"), "first", "new", 1),
            ("remove", ("read", "new"), "first", "read", 2),
            ("change", ("read", "new"), "changed", "read", 3),
            ("repeat", ("read", "new"), "changed", "read", 3),
        ):
            store, tasks, steps = _stores("sqlite", tmp_path, clock)
            tools = {n: ConfiguredTool(n, setting if n == "read" else "stable") for n in names}
            provider = _Provider(invoke)
            async with _app(
                store,
                list(tools.values()),
                provider,
                task_store=tasks,
                task_step_store=steps,
                owned_resources=(store, tasks, steps),
            ) as app:
                approved = await _approved(
                    app,
                    registry,
                    "change" if event == "repeat" else event,
                    ("new",) if "new" in names else (),
                )
                register_standing_deployment(
                    app, "plain", scope=StandingScope(*_SCOPE), deployment=approved
                )
                agent = register_standing_agent(
                    app, "plain", scope=StandingScope(*_SCOPE), defer_seconds=1
                )
                task = await agent.enqueue(app, thread_key="thread", event_id=event, text=event)
                await _work_once(app, tasks, agent, event)
                done = await tasks.load_task(task.id)
                assert done.status is TaskStatus.COMPLETED
                sid = agent.session_id("thread")
                session = await store.load(sid)
                original = original or session.instance_id
                assert session.instance_id == original
                assert session.tool_capability_ceiling.tool_names == names
                assert _tool_names(provider.requests[0]) == list(names)
                assert tools[invoke].calls == [{"value": "go"}]
                assert tools[invoke].setting in str(provider.requests[1].messages)
                decisions = [
                    e.payload
                    for e in await store.load_events(sid)
                    if e.type == EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    and e.payload["decision"] == "adopted"
                ]
                assert len(decisions) == count
                assert len({d["idempotency_identity"] for d in decisions}) == count
                for decision in decisions:
                    assert decision["actor"]["subject"] == approved.actor.subject
                    assert decision["reason"] == approved.reason
                    assert decision["authority_decision"] == "authorized"
                assert app.execution_profile_policy_identity is None
            clock.advance(1)

    asyncio.run(scenario())


def test_default_is_local_to_the_app_agent_and_exact_scope(tmp_path):
    from tests.core.test_standing import _Clock, _stores, _work_once

    from cayu.standing import StandingInputError
    from cayu.tasks import TaskStatus

    async def scenario():
        registry, scope = _Registry(), StandingScope(*_SCOPE)
        registry.current = False
        store, tasks, steps = _stores("memory", tmp_path, _Clock())
        for fresh in (False, True):
            async with _app(
                store, [], _Provider(turns=5), task_store=tasks, task_step_store=steps
            ) as app:
                approved = await _approved(app, registry, "approved")
                if fresh:
                    cases = [("plain", scope)]
                else:
                    app.register_agent(AgentSpec(name="second", model="plain"))
                    register_standing_deployment(app, "plain", scope=scope, deployment=approved)
                    with pytest.raises(StandingInputError, match="once"):
                        register_standing_deployment(app, "plain", scope=scope, deployment=approved)
                    with pytest.raises(StandingInputError, match="Conflicting"):
                        register_standing_agent(
                            app,
                            "plain",
                            scope=scope,
                            defer_seconds=1,
                            deployment=replace(approved, revision="different"),
                        )
                    cases = [("second", scope)]
                    cases.extend(
                        ("plain", replace(scope, **{name: "other"})) for name in scope.__slots__
                    )
                for name, target in cases:
                    agent = register_standing_agent(app, name, scope=target, defer_seconds=1)
                    with pytest.raises(StandingInputError, match="before"):
                        register_standing_deployment(app, name, scope=target, deployment=approved)
                    task = await agent.enqueue(app, thread_key="thread", event_id="one", text="go")
                    await _work_once(app, tasks, agent, "worker")
                    assert (await tasks.load_task(task.id)).status is TaskStatus.COMPLETED
                assert not registry.records

    asyncio.run(scenario())


def test_inherited_build_waits_for_the_original_question(tmp_path):
    from tests.core.test_standing import _Clock, _stores, _work_once
    from tests.core.test_standing_adoption import _Provider as QuestionProvider

    from cayu.tasks import TaskStatus
    from cayu.tools import UserInputTool

    async def scenario():
        clock, registry = _Clock(), _Registry()
        store, tasks, steps = _stores("memory", tmp_path, clock)
        for event in ("question", "followup"):
            provider = QuestionProvider("ask_user")
            tools: list[UserInputTool | _Tool] = [UserInputTool()]
            if event == "followup":
                tools.append(_Tool("new"))
            async with _app(store, tools, provider, task_store=tasks, task_step_store=steps) as app:
                scope = StandingScope(*_SCOPE)
                approved = await _approved(
                    app, registry, event, ("new",) if event == "followup" else ()
                )
                register_standing_deployment(app, "plain", scope=scope, deployment=approved)
                agent = register_standing_agent(
                    app, "plain", scope=scope, defer_seconds=10, deployment=None
                )
                task = await agent.enqueue(app, thread_key="thread", event_id=event, text=event)
                await _work_once(app, tasks, agent, event)
                assert (await tasks.load_task(task.id)).status is TaskStatus.PENDING
                sid = agent.session_id("thread")
                (pending,) = (await store.query_pending_actions_for_sessions([sid])).actions
                if event == "question":
                    assert pending.input_id and len(provider.requests) == 1
                    question, staged = pending.input_id, registry.records.copy()
                    assert len(staged) == 1
                else:
                    assert not provider.requests and not await steps.list_steps(task.id)
                    assert pending.input_id == question and registry.records == staged
            clock.advance(1)

    asyncio.run(scenario())


def test_public_standing_registration_replays_without_fresh_authority():
    from cayu.standing import _pin_from_record
    from cayu.tasks import InMemoryTaskStepStore, InMemoryTaskStore, TaskDeferred, TaskStatus

    async def scenario():
        registry = _Registry()
        store, tasks, steps = InMemorySessionStore(), InMemoryTaskStore(), InMemoryTaskStepStore()
        original = None
        for event in ("one", "two", "three"):
            provider = _Provider("write" if event == "two" else None)
            tools = [_Tool("read")]
            if event != "one":
                tools.append(_Tool("write"))
            async with _app(store, tools, provider, task_store=tasks, task_step_store=steps) as app:
                approved = await _approved(
                    app, registry, event, ("write",) if event == "two" else ()
                )
                outcomes = []

                def observe(outcome, outcomes=outcomes, event=event):
                    outcomes.append(outcome)
                    if event == "two":
                        raise RuntimeError("observer failure")

                standing = register_standing_agent(
                    app,
                    "plain",
                    scope=StandingScope(*_SCOPE),
                    defer_seconds=1,
                    deployment=approved,
                    on_outcome=observe,
                )
                task = await standing.enqueue(app, thread_key="thread", event_id=event, text=event)
                assert "deployment" not in task.input
                claimed = await tasks.claim_task("worker", query=standing.query)
                assert claimed and claimed.id == task.id
                if event == "two":
                    with patch(
                        "cayu.standing.complete_managed_task",
                        side_effect=TimeoutError("lost task completion"),
                    ):
                        delayed = await standing.handler(app, claimed, "worker")
                    assert delayed == TaskDeferred(delay_seconds=standing.defer_seconds)
                    generation = claimed.claim_generation
                    await tasks.release_task(task.id, "worker", claim_generation=generation)
                    claimed = await tasks.claim_task("worker", query=standing.query)
                    assert claimed and claimed.claim_generation > generation
                    registry.current = False
                await standing.handler(app, claimed, "worker")
                registry.current = True
                saved = await tasks.load_task(task.id)
                assert saved and saved.status is TaskStatus.COMPLETED and saved.result
                assert saved.result["completion_event_id"] == outcomes[0].completion_event_id
                if event == "one":
                    original = saved.result["completion_event_id"]
                if event == "two":
                    assert len(provider.requests) == 2 and tools[-1].calls == [{"value": "go"}]
                    assert outcomes[0].elected and not outcomes[1].elected
                    records = await steps.list_steps(task.id)
                    pins = [r for r in records if r.step.startswith("cayu:standing:pin:")]
                    assert len(pins) == 1 and pins[0].step.endswith(":g1")
                    assert pins[0].result["previous"]["completion_event_id"] == original
                    claim = next(r for r in records if r.step.startswith("cayu:claim:"))
                    pin = _pin_from_record(pins[0].result, task.input)
                    assert claim.result["data"]["intent"] == pin.intent_sha256
                    assert pins[0].result["intent_sha256"] == task.input["intent_sha256"]
                    assert task.input["intent_sha256"] != pin.intent_sha256
                else:
                    assert len(provider.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("committed", [False, True], ids=["before_commit", "lost_reply"])
def test_standing_completion_disconnect_preserves_delivery(backend, committed, tmp_path):
    from tests.core.test_standing import _Clock, _stores, _work_once

    from cayu.tasks import TaskStatus

    async def scenario():
        clock = _Clock()
        store, tasks, steps = _stores(backend, tmp_path, clock)
        tool, provider, outcomes = _Tool("write"), _Provider("write", turns=2), []
        async with _app(store, [tool], provider, task_store=tasks, task_step_store=steps) as app:
            agent = register_standing_agent(
                app,
                "plain",
                scope=StandingScope(*_SCOPE),
                defer_seconds=10,
                on_outcome=outcomes.append,
            )
            first = await agent.enqueue(app, thread_key="thread", event_id="one", text="one")
            complete = tasks.complete_task

            async def disconnect(*args, **kwargs):
                if committed:
                    await complete(*args, **kwargs)
                raise ConnectionError("connection lost")

            with patch.object(tasks, "complete_task", disconnect):
                await _work_once(app, tasks, agent, "worker")
            (original,) = outcomes
            assert original.elected and original.completion_event_id
            saved = await tasks.load_task(first.id)
            assert saved.status is (TaskStatus.COMPLETED if committed else TaskStatus.PENDING)
            clock.advance(1)
            later = await agent.enqueue(app, thread_key="thread", event_id="two", text="two")
            await _work_once(app, tasks, agent, "worker")
            if committed:
                assert saved.result == original.to_result_dict()
                assert await tasks.load_task(first.id) == saved
            else:
                assert outcomes[-1].reason == "elected_event_pending"
                assert not await steps.list_steps(later.id)
                clock.now = saved.available_at
                await _work_once(app, tasks, agent, "worker")
                replay = await tasks.load_task(first.id)
                assert replay.status is TaskStatus.COMPLETED
                assert replay.result == {**original.to_result_dict(), "elected": False}
                assert len(provider.requests) == 2
                clock.now = (await tasks.load_task(later.id)).available_at
                await _work_once(app, tasks, agent, "worker")
            assert (await tasks.load_task(later.id)).status is TaskStatus.COMPLETED
            assert len(provider.requests) == 3 and tool.calls == [{"value": "go"}]

    asyncio.run(scenario())


def test_registry_outage_replays_only_publication_after_restart(tmp_path):
    from tests.core.test_standing import _Clock, _stores, _work_once

    from cayu.tasks import TaskStatus

    async def scenario():
        clock, registry, outcomes = _Clock(), _Registry(), []
        tool = _Tool("write")
        commit = registry.compare_and_set

        async def lose_reply(*args):
            assert await commit(*args)
            raise TimeoutError("lost enrollment reply")

        for revision in ("winner", "unconfigured", "replacement"):
            store, tasks, steps = _stores("sqlite", tmp_path, clock)
            provider = _Provider("write" if revision == "winner" else None)
            async with _app(
                store, [tool], provider, task_store=tasks, task_step_store=steps
            ) as app:
                if revision != "unconfigured":
                    register_standing_deployment(
                        app,
                        "plain",
                        scope=StandingScope(*_SCOPE),
                        deployment=await _approved(app, registry, revision),
                    )
                agent = register_standing_agent(
                    app,
                    "plain",
                    scope=StandingScope(*_SCOPE),
                    defer_seconds=10,
                    on_outcome=outcomes.append,
                )
                first = await agent.enqueue(app, thread_key="thread", event_id="one", text="one")
                if revision == "winner":
                    with patch.object(registry, "load", side_effect=TimeoutError):
                        await _work_once(app, tasks, agent, "worker")
                    saved = await tasks.load_task(first.id)
                    assert saved.status is TaskStatus.PENDING and saved.available_at
                    assert not outcomes and len(provider.requests) == 2
                    assert tool.calls == [{"value": "go"}]
                    clock.now = saved.available_at
                    continue

                if revision == "unconfigured":
                    await _work_once(app, tasks, agent, revision)
                    saved = await tasks.load_task(first.id)
                    assert saved.status is TaskStatus.PENDING and not provider.requests
                    assert not outcomes and len(registry.records) == 1
                    clock.now = saved.available_at
                    continue
                registry.current = False
                (stage,) = registry.records.values()
                with (
                    patch.object(registry, "compare_and_set", side_effect=lose_reply) as cas,
                    patch.object(registry, "load", side_effect=[stage, ConnectionError]),
                ):
                    await _work_once(app, tasks, agent, "replacement")
                cas.assert_awaited_once()
                saved = await tasks.load_task(first.id)
                assert saved.status is TaskStatus.PENDING and not outcomes
                committed = registry.records.copy()
                clock.advance(1)
                later = await agent.enqueue(app, thread_key="thread", event_id="two", text="two")
                await _work_once(app, tasks, agent, "replacement")
                assert outcomes[-1].reason == "elected_event_pending"
                assert not await steps.list_steps(later.id)
                clock.now = saved.available_at
                await _work_once(app, tasks, agent, "replacement")
                done = await tasks.load_task(first.id)
                assert done.status is TaskStatus.COMPLETED and not done.result["elected"]
                assert registry.records == committed and not provider.requests
                (record,) = [json.loads(v) for v in committed.values() if '"latest"' in v]
                assert record["revision"] == "winner"
                assert record["latest"]["completion_event_id"] == done.result["completion_event_id"]
                registry.current = True
                clock.now = (await tasks.load_task(later.id)).available_at
                await _work_once(app, tasks, agent, "replacement")
                assert (await tasks.load_task(later.id)).status is TaskStatus.COMPLETED
                assert len(provider.requests) == 1 and tool.calls == [{"value": "go"}]

    asyncio.run(scenario())


def test_registry_publication_defers_only_unresolved_transport_failures():
    from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
    from cayu.standing_deployment import _EnrollmentUnavailable, _write
    from cayu.tasks import InMemoryTaskStore
    from cayu.tasks._execution_settlement import (
        TaskExecutionSettlement,
        TaskExecutionSettlementPending,
    )

    async def scenario():
        registry = _Registry()
        expired = ExecutionDeadlineExceeded(ExecutionDeadline.after(0), "load")
        pending = TaskExecutionSettlementPending(TaskExecutionSettlement(InMemoryTaskStore()))
        value = {"revision": "winner"}
        commit = registry.compare_and_set

        async def lose_reply(*args):
            assert await commit(*args)
            raise RuntimeError("custom adapter lost its reply")

        with patch.object(registry, "compare_and_set", side_effect=lose_reply) as cas:
            await _write(registry, "key", None, value, publishing=True)
        cas.assert_awaited_once()
        for failure in (PermissionError(), expired, pending):
            with (
                patch.object(registry, "compare_and_set", side_effect=failure),
                patch.object(registry, "load") as read,
                pytest.raises(type(failure)),
            ):
                await _write(registry, "key", None, value, publishing=True)
            read.assert_not_awaited()

        for reply, readback, error in (
            (RuntimeError, None, RuntimeError),
            (RuntimeError, TimeoutError, RuntimeError),
            (TimeoutError, None, _EnrollmentUnavailable),
            (TimeoutError, ConnectionError, _EnrollmentUnavailable),
            (False, ConnectionError, _EnrollmentUnavailable),
            (False, None, PermissionError),
            (TimeoutError, "different", PermissionError),
            (TimeoutError, ValueError, ValueError),
            (TimeoutError, PermissionError, PermissionError),
            (TimeoutError, asyncio.CancelledError, asyncio.CancelledError),
            (TimeoutError, expired, ExecutionDeadlineExceeded),
            (TimeoutError, pending, TaskExecutionSettlementPending),
        ):
            with (
                patch.object(registry, "compare_and_set", side_effect=[reply]) as cas,
                patch.object(registry, "load", side_effect=[readback]) as read,
                pytest.raises(error),
            ):
                await _write(registry, "key", None, value, publishing=True)
            cas.assert_awaited_once()
            read.assert_awaited_once()

    asyncio.run(scenario())


def test_strict_registration_blocks_new_tools_before_claim():
    from cayu.standing import (
        StandingDeliveryError,
        StandingInputError,
    )
    from cayu.tasks import InMemoryTaskStepStore, InMemoryTaskStore

    async def scenario():
        store, tasks, steps = InMemorySessionStore(), InMemoryTaskStore(), InMemoryTaskStepStore()
        other, registry = None, _Registry()
        for event in ("first", "next"):
            tools = [_Tool("read")] if event == "first" else [_Tool("read"), _Tool("write")]
            provider = _Provider()
            async with _app(store, tools, provider, task_store=tasks, task_step_store=steps) as app:
                scope = StandingScope(*_SCOPE)
                approved = await _approved(
                    app, registry, event, ("write",) if event == "next" else ()
                )
                register_standing_deployment(app, "plain", scope=scope, deployment=approved)
                with pytest.raises(StandingInputError):
                    register_standing_agent(
                        app,
                        "plain",
                        scope=scope,
                        defer_seconds=1,
                        deployment="auto",  # ty: ignore[invalid-argument-type]
                    )
                agent = register_standing_agent(
                    app,
                    "plain",
                    scope=scope,
                    defer_seconds=1,
                    deployment="strict" if event == "next" else None,
                )
                task = await agent.enqueue(app, thread_key="thread", event_id=event, text=event)
                claimed = await tasks.claim_task("worker", query=agent.query)
                assert claimed and claimed.id == task.id
                if event == "first":
                    await agent.handler(app, claimed, "worker")
                else:
                    assert other is not None
                    with pytest.raises(StandingDeliveryError, match="registered application"):
                        await agent.handler(other, claimed, "worker")
                    with pytest.raises(PermissionError, match="Strict"):
                        await agent.handler(app, claimed, "worker")
                    assert not provider.requests
                    assert all(
                        "managed-delivery:" not in step.step
                        for step in await steps.list_steps(task.id)
                    )
                other = app

    asyncio.run(scenario())
