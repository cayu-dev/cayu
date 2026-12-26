"""The reviewed build stays authorized through the standing worker's native submit."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
from unittest.mock import patch

import pytest
from tests.core.test_execution_profiles import RecordingExecutionProfilePolicy
from tests.core.test_standing_deployment import _SCOPE, _app, _approved, _Provider, _Registry, _Tool

from cayu import AgentSpec, CayuApp, EventType
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.budgets import BudgetLimit, BudgetPolicy
from cayu.context.thinking import ThinkingConfig
from cayu.environments import NO_ENVIRONMENT, Environment, EnvironmentSpec
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyResult,
)
from cayu.runtime import (
    _execution_profile_comparison,
    _execution_profile_continuation,
    _settled_delivery,
)
from cayu.runtime._delivery_outcome import _CompletedDeliveryProof
from cayu.runtime._first_delivery import _FirstDeliveryHandoff, _FirstDeliveryPin
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import InMemorySessionStore
from cayu.sessions._execution_profile_checkpoint import execution_profile_from_session_metadata
from cayu.standing import (
    StandingDeliveryError,
    StandingScope,
    register_standing_agent,
    register_standing_deployment,
    standing_session_id,
)
from cayu.standing_deployment import _json, _key, _prepare_deployment, _publish_enrollment, _write
from cayu.tasks import InMemoryTaskStepStore, InMemoryTaskStore, TaskStatus, run_task_worker
from cayu.tasks.steps import TaskSteps


class _Host:
    def __init__(self):
        self.sessions = InMemorySessionStore()
        self.tasks = InMemoryTaskStore()
        self.steps = InMemoryTaskStepStore()
        self.registry = _Registry()

    def app(self, names, provider, *, policy=None):
        return _app(
            self.sessions,
            [_Tool(name) for name in names],
            provider,
            task_store=self.tasks,
            task_step_store=self.steps,
            execution_profile_policy=policy,
        )

    async def register(self, app, revision, additions=(), *, approval=None):
        return register_standing_agent(
            app,
            "plain",
            scope=StandingScope(*_SCOPE),
            defer_seconds=1,
            deployment=approval or await _approved(app, self.registry, revision, additions),
        )

    async def deliver(self, app, agent, event, thread="thread"):
        task = await agent.enqueue(app, event_id=event, thread_key=thread, text=event)
        assert (
            await run_task_worker(
                app, self.tasks, agent.handler, worker_id="worker", query=agent.query, max_tasks=1
            )
            == 1
        )
        saved = await self.tasks.load_task(task.id)
        assert saved and saved.status == TaskStatus.COMPLETED, saved and saved.error
        return saved

    def enrollments(self):
        return {
            r["latest"]["session_id"]: r
            for r in map(json.loads, self.registry.records.values())
            if "latest" in r
        }


@pytest.mark.parametrize("settled", [False, True], ids=["first", "unchanged"])
@pytest.mark.parametrize(
    "boundary", ["before_election", "election", "acknowledgement", "last_read"]
)
def test_revoke_before_native_submission(settled, boundary):
    async def scenario():
        host = _Host()
        if settled:
            async with host.app(["read"], _Provider()) as app:
                await host.deliver(app, await host.register(app, "one"), "seed")
        provider = _Provider()
        async with host.app(["read"], provider) as app:
            agent = await host.register(app, "two")
            before = await host.sessions.load(agent.session_id("thread"))
            task = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id
            began = saved = False
            begin, save = TaskSteps.begin, TaskSteps.save
            target, name = (
                (_settled_delivery, "_load_authorized_no_write_snapshot")
                if settled
                else (_FirstDeliveryHandoff, "_require_live_creation_access")
            )
            read = getattr(target, name)

            def revoke():
                assert host.registry.held
                host.registry.current = False

            async def elect(*args, **kwargs):
                nonlocal began
                result = await begin(*args, **kwargs)
                began = True
                if boundary == "election":
                    revoke()
                return result

            async def acknowledge(*args, **kwargs):
                nonlocal saved
                result = await save(*args, **kwargs)
                if boundary == "before_election" and ":deployment:g" in args[1]:
                    revoke()
                if began:
                    saved = True
                    if boundary == "acknowledgement":
                        revoke()
                return result

            async def final_read(*args, **kwargs):
                result = await read(*args, **kwargs)
                if saved and boundary == "last_read":
                    revoke()
                return result

            with (
                patch.object(TaskSteps, "begin", elect),
                patch.object(TaskSteps, "save", acknowledge),
                patch.object(target, name, final_read),
                pytest.raises(ResourceAccessDenied),
            ):
                await agent.handler(app, claimed, "worker")
            assert began == (boundary != "before_election")
            assert saved == (boundary in {"acknowledgement", "last_read"})
            assert not host.registry.held and not provider.requests
            assert await host.sessions.load(agent.session_id("thread")) == before

    asyncio.run(scenario())


def test_abandoned_stage_and_replay_use_only_the_elected_revision():
    async def scenario():
        host = _Host()
        for revision in ("abandoned", "winner", "observer"):
            provider = _Provider()
            async with host.app(["read"], provider) as app:
                agent = await host.register(app, revision)
                task = await agent.enqueue(app, thread_key="thread", event_id="event", text="same")
                claimed = await host.tasks.claim_task("worker", query=agent.query)
                assert claimed and claimed.id == task.id
                if revision == "observer":
                    host.registry.current = False
                    with (
                        patch.object(host.registry, "load", return_value=None),
                        pytest.raises(PermissionError, match="winning revision"),
                    ):
                        await agent.handler(app, claimed, "worker")
                    assert not host.enrollments()
                    await agent.handler(app, claimed, "worker")
                    assert not provider.requests
                    assert host.enrollments()[agent.session_id("thread")]["revision"] == "winner"
                    return
                stop = (
                    "cayu.tasks.steps.TaskSteps.begin"
                    if revision == "abandoned"
                    else "cayu.standing._publish_enrollment"
                )
                with (
                    patch(stop, side_effect=asyncio.CancelledError),
                    pytest.raises(asyncio.CancelledError),
                ):
                    await agent.handler(app, claimed, "worker")
                assert len(provider.requests) == (revision == "winner")
                assert not host.registry.held and not host.enrollments()
                await host.tasks.release_task(
                    task.id, "worker", claim_generation=claimed.claim_generation
                )

    asyncio.run(scenario())


def test_lost_stage_and_enrollment_replies_do_not_repeat_writes_or_turns():
    async def scenario():
        host = _Host()
        original = host.registry.compare_and_set
        attempts = []

        async def lose(key, expected, value):
            attempts.append(key)
            assert await original(key, expected, value)
            raise TimeoutError("lost reply")

        with patch.object(host.registry, "compare_and_set", lose):
            for revision in ("one", "two"):
                provider = _Provider()
                async with host.app(["read"], provider) as app:
                    agent = await host.register(app, revision)
                    await host.deliver(app, agent, revision)
                    assert len(provider.requests) == 1
        assert len(attempts) == 4 and len(set(attempts)) == 3

        for error in (TimeoutError, PermissionError, asyncio.CancelledError):
            with (
                patch.object(host.registry, "compare_and_set", side_effect=error) as cas,
                patch.object(host.registry, "load", return_value="different") as read,
                pytest.raises(error),
            ):
                await _write(host.registry, "key", None, {"revision": "new"})
            cas.assert_awaited_once()
            assert read.await_count == (error is TimeoutError)
        with (
            patch.object(host.registry, "compare_and_set", side_effect=TimeoutError) as cas,
            patch.object(host.registry, "load", side_effect=OSError) as read,
            pytest.raises(TimeoutError) as lost,
        ):
            await _write(host.registry, "key", None, {"revision": "new"})
        assert isinstance(lost.value.__cause__, OSError)
        cas.assert_awaited_once()
        read.assert_awaited_once()
        await _write(host.registry, "key", None, {"revision": "new"})
        await _write(host.registry, "key", None, {"revision": "new"})
        with pytest.raises(PermissionError, match="concurrently"):
            await _write(host.registry, "key", None, {"revision": "other"})

    asyncio.run(scenario())


async def _enroll_before_runtime_upgrade(host, monkeypatch):
    def set_runtime(version):
        for module in (_execution_profile_comparison, _execution_profile_continuation):
            monkeypatch.setattr(module, "_runtime_version", lambda: version)

    set_runtime("1.0.0")
    async with host.app(["read"], _Provider()) as app:
        approval = await _approved(app, host.registry, "original")
        agent = await host.register(app, "original", approval=approval)
        await host.deliver(app, agent, "seed")
    set_runtime("2.0.0")
    return agent.session_id("thread"), approval


def test_approved_runtime_upgrade_keeps_the_thread_enrolled(monkeypatch):
    async def scenario():
        host = _Host()
        sid, _ = await _enroll_before_runtime_upgrade(host, monkeypatch)
        original = host.enrollments()[sid]
        provider = _Provider(turns=2)
        async with host.app(["read"], provider) as app:
            agent = await host.register(app, "upgrade")
            for count, event in enumerate(("upgrade", "next"), start=1):
                task = await host.deliver(app, agent, event)
                assert len(provider.requests) == count
                session = await host.sessions.load(sid)
                assert session and session.runtime_version == "2.0.0"
                current = host.enrollments()[sid]
                assert current["creation"] == original["creation"]
                assert (
                    current["latest"]["completion_event_id"] == task.result["completion_event_id"]
                )
                assert current["profile"] != original["profile"]
                assert current["ceiling"] == ["read"]
                assert current["grant"] is None

        provider = _Provider()
        async with host.app(["read", "write"], provider) as app:
            agent = await host.register(app, "tools", ("write",))
            await host.deliver(app, agent, "tools")
            assert len(provider.requests) == 1
            assert host.enrollments()[sid]["ceiling"] == ["read", "write"]

    asyncio.run(scenario())


async def _check_compatible_replay(app, approved, task, current):
    # Replay after a committed publication whose acknowledgement was lost.
    proof = _CompletedDeliveryProof(**current["latest"])
    pin = _settled_delivery._SettledDeliveryPin(
        proof.session_id,
        proof.session_instance_id,
        proof.admitted_run_epoch - 1,
        "plain",
        task.input["text"],
    )
    event = task.input["event_key"]
    claim = next(
        s for s in await app.task_step_store.list_steps(task.id) if s.step.startswith("cayu:claim:")
    )
    stage = claim.result["data"]["stage"]
    key = _key(_SCOPE, pin, event=event, stage=stage)
    winning = json.loads(approved.registry.records[key])
    assert winning["profile"] == approved.profile_fingerprint != current["profile"]
    for legacy in (False, True):
        registry = _Registry()
        published = current.copy()
        if legacy:
            # Older writers used the active profile and had no exclusion history.
            del winning["excluded"], published["excluded"]
            prior = json.loads(winning["prior"])
            del prior["excluded"]
            winning["prior"] = _json(prior)
            published["profile"] = winning["profile"]
        encoded = _json(winning)
        digest = sha256(encoded.encode()).hexdigest()
        registry.records[_key(_SCOPE, pin, event=event, stage=digest)] = encoded
        registry.records[_key(_SCOPE, pin, instance=proof.session_instance_id)] = _json(published)
        before = registry.records.copy()
        await _publish_enrollment(
            app,
            replace(approved, registry=registry),
            scope=_SCOPE,
            event_key=event,
            pin=pin,
            proof=proof,
            stage=digest,
        )
        assert registry.records == before


def test_compatible_runtime_reuse_then_approved_tool_change(monkeypatch):
    async def scenario():
        host = _Host()
        sid, _ = await _enroll_before_runtime_upgrade(host, monkeypatch)
        original = host.enrollments()[sid]
        scope = StandingScope(*_SCOPE)
        for event in ("upgrade", "repeat"):
            policy = RecordingExecutionProfilePolicy(
                ExecutionProfilePolicyResult(
                    action=ExecutionProfilePolicyAction.COMPATIBLE_REUSE, reason="Same build."
                )
            )
            provider = _Provider()
            async with host.app(["read"], provider, policy=policy) as app:
                approved = await _approved(app, host.registry, "upgrade")
                register_standing_deployment(app, "plain", scope=scope, deployment=approved)
                agent = register_standing_agent(app, "plain", scope=scope, defer_seconds=1)
                task = await host.deliver(app, agent, event)
                (request,) = policy.requests
                assert request.changed_component_classes == (
                    ExecutionProfileComponentClass.RUNTIME,
                )
                assert request.intent is None
                current = host.enrollments()[sid]
                assert current["creation"] == original["creation"]
                assert current["excluded"] == original["excluded"] and current["grant"] is None
                assert (
                    current["latest"]["completion_event_id"] == task.result["completion_event_id"]
                )
                proof = _CompletedDeliveryProof(**current["latest"])
                receipt = proof.original_admission(await host.sessions.load_checkpoint(sid))
                assert receipt and receipt.active_profile.profile == request.candidate_profile
                expected = execution_profile_from_session_metadata(receipt.result_session.metadata)
                assert expected == request.expected_profile != request.candidate_profile
                assert expected.fingerprint == current["profile"] == original["profile"]
                if event == "upgrade":
                    await _check_compatible_replay(app, approved, task, current)
                assert len(provider.requests) == 1

        provider = _Provider("write")
        async with host.app(["read", "write"], provider) as app:
            approved = await _approved(app, host.registry, "tools", ("write",))
            register_standing_deployment(app, "plain", scope=scope, deployment=approved)
            agent = register_standing_agent(app, "plain", scope=scope, defer_seconds=1)
            task = await agent.enqueue(app, thread_key="thread", event_id="tools", text="tools")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id
            # Neither a different receipt expectation nor a different active
            # invocation may pass on the strength of the other matching profile.
            with (
                patch(
                    "cayu.runtime._standing_adoption.execution_profile_from_session_metadata",
                    return_value=request.candidate_profile,
                ),
                pytest.raises(PermissionError, match="predecessor admission"),
            ):
                await agent.handler(app, claimed, "worker")
            changed_tools = await app.inspect_candidate_execution_profile("plain")
            for profile, reason in (
                (expected, "predecessor admission"),
                (changed_tools.execution_profile, "settled profile"),
            ):
                with (
                    patch(
                        "cayu.runtime._standing_adoption.active_invocation_execution_profile_from_checkpoint",
                        return_value=receipt.active_profile.model_copy(update={"profile": profile}),
                    ),
                    pytest.raises(PermissionError, match=reason),
                ):
                    await agent.handler(app, claimed, "worker")
            assert not provider.requests and host.enrollments()[sid] == current
            assert not any(
                s.step.startswith("cayu:claim:") for s in await host.steps.list_steps(task.id)
            )
            await agent.handler(app, claimed, "worker")
            done = await host.tasks.load_task(task.id)
            assert done and done.status is TaskStatus.COMPLETED
            assert len(provider.requests) == 2 and "ran write" in str(provider.requests[1].messages)
            decisions = [
                e.payload
                for e in await host.sessions.load_events(sid)
                if e.type == EventType.SESSION_EXECUTION_PROFILE_DECIDED
            ]
            assert [d["decision"] for d in decisions] == [
                "compatible_reuse",
                "compatible_reuse",
                "adopted",
            ]
            assert decisions[-1]["authority_decision"] == "authorized"
            assert decisions[-1]["expected_profile"]["fingerprint"] == original["profile"]
            assert (
                decisions[-1]["candidate_profile"]["fingerprint"]
                == host.enrollments()[sid]["profile"]
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["unapproved", "provider"])
def test_runtime_upgrade_still_requires_approval_and_no_other_drift(monkeypatch, change):
    class ChangedProvider(_Provider):
        @property
        def execution_profile_identity(self):
            return super().execution_profile_identity.model_copy(update={"behavior_version": "2"})

    async def scenario():
        host = _Host()
        sid, original = await _enroll_before_runtime_upgrade(host, monkeypatch)
        before = await host.sessions.load(sid)
        provider = _Provider() if change == "unapproved" else ChangedProvider()
        async with host.app(["read"], provider) as app:
            approval = (
                original if change == "unapproved" else await _approved(app, host.registry, "new")
            )
            agent = await host.register(app, "new", approval=approval)
            task = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id
            reason = "profile differs" if change == "unapproved" else "tool-only change"
            with pytest.raises(PermissionError, match=reason):
                await agent.handler(app, claimed, "worker")
            assert not any(
                s.step.startswith("cayu:claim:") for s in await host.steps.list_steps(task.id)
            )
            assert not provider.requests and await host.sessions.load(sid) == before

    asyncio.run(scenario())


def test_approved_runtime_upgrade_respects_application_policy(monkeypatch):
    async def scenario():
        host = _Host()
        sid, _ = await _enroll_before_runtime_upgrade(host, monkeypatch)
        original = host.enrollments()[sid]
        policy = RecordingExecutionProfilePolicy(
            ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.REJECT, reason="Keep the original runtime."
            )
        )
        provider = _Provider()
        async with host.app(["read"], provider, policy=policy) as app:
            agent = await host.register(app, "upgrade")
            task = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id
            with pytest.raises(ExecutionProfileMismatchError):
                await agent.handler(app, claimed, "worker")
            (request,) = policy.requests
            assert request.changed_component_classes == (ExecutionProfileComponentClass.RUNTIME,)
            assert request.intent is None
            assert not provider.requests and host.enrollments()[sid] == original
            session = await host.sessions.load(sid)
            assert session and session.runtime_version == "1.0.0"

    asyncio.run(scenario())


def test_one_rollout_upgrades_threads_from_different_catalogues():
    async def scenario():
        host = _Host()
        for names, additions, threads in (
            (["read"], (), ["a", "b"]),
            (["read", "write"], ("write",), ["a"]),
            (["read", "write", "list"], ("write", "list"), ["a", "b"]),
        ):
            provider = _Provider(turns=len(threads))
            async with host.app(names, provider) as app:
                agent = await host.register(app, names[-1], additions)
                for thread in threads:
                    await host.deliver(app, agent, thread + names[-1], thread)
                    assert host.enrollments()[agent.session_id(thread)]["ceiling"] == names

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "environment,expected", [(None, "default"), ("chosen", "chosen"), (NO_ENVIRONMENT, None)]
)
def test_approval_inspects_the_actual_new_environment_and_budget(environment, expected):
    async def scenario():
        host, provider = _Host(), _Provider()
        sid = standing_session_id(StandingScope(*_SCOPE), "plain", "thread")
        budget = BudgetPolicy(
            limits=(BudgetLimit.usd(1, scope="causal", key=sid, allow_unpriced=True),)
        )
        async with CayuApp(
            session_store=host.sessions,
            task_store=host.tasks,
            task_step_store=host.steps,
            budget_policy=budget,
            enable_logging=False,
        ) as app:
            app.register_provider(provider, default=True)
            app.register_environment(Environment(EnvironmentSpec(name="default")), default=True)
            app.register_environment(Environment(EnvironmentSpec(name="chosen")))
            app.register_agent(AgentSpec(name="plain", model="plain"), environment_name=environment)
            reviewed = await app.inspect_candidate_execution_profile(
                "plain", environment_name=expected, causal_budget_id=sid
            )
            wrong = await _approved(app, host.registry, "one")
            assert wrong.profile_fingerprint != reviewed.execution_profile.fingerprint
            with pytest.raises(PermissionError, match="profile differs"):
                async with _prepare_deployment(
                    app,
                    wrong,
                    scope=_SCOPE,
                    event_key="wrong",
                    pin=_FirstDeliveryPin(sid, "plain", "start"),
                    previous=None,
                ):
                    pytest.fail("unreviewed environment")
            assert not provider.requests and not host.registry.records
            assert await host.sessions.load(sid) is None
            approval = replace(wrong, profile_fingerprint=reviewed.execution_profile.fingerprint)
            agent = await host.register(app, "one", approval=approval)
            await host.deliver(app, agent, "one")
            created = await host.sessions.load(sid)
            assert (
                created and created.environment_name == expected and created.causal_budget_id == sid
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("changed", [False, True])
def test_incomplete_comparison_is_refused_before_reservation(changed):
    async def scenario():
        host = _Host()
        async with host.app(["read"], _Provider()) as app:
            await host.deliver(app, await host.register(app, "one"), "first")
        provider = _Provider()
        async with CayuApp(
            session_store=host.sessions,
            task_store=host.tasks,
            task_step_store=host.steps,
            enable_logging=False,
        ) as app:
            app.register_provider(provider, default=True)
            tools = [_Tool("read")]
            if changed:
                tools.append(_Tool("write"))
            app.register_agent(
                AgentSpec(name="plain", model="plain", thinking=ThinkingConfig(effort="high")),
                tools=tools,
            )
            agent = await host.register(app, "two", ("write",) if changed else ())
            task = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id
            with pytest.raises(PermissionError, match="complete profile comparison"):
                await agent.handler(app, claimed, "worker")
            assert not provider.requests
            assert not any(
                s.step.startswith("cayu:claim:") for s in await host.steps.list_steps(task.id)
            )

    asyncio.run(scenario())


def test_conclusive_blocker_skips_remaining_step_reads_but_checks_live_row():
    async def scenario():
        host = _Host()
        async with host.app(["read"], _Provider()) as app:
            agent = await host.register(app, "one")
            first = await agent.enqueue(app, thread_key="thread", event_id="old", text="old")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == first.id
            await host.tasks.release_task(
                first.id, "worker", claim_generation=claimed.claim_generation, defer_seconds=60
            )
            live = await agent.enqueue(app, thread_key="thread", event_id="next", text="next")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == live.id
            for i in range(4):
                await agent.enqueue(app, thread_key="thread", event_id=f"backlog-{i}", text="later")
            read = host.steps.load_step
            with patch.object(host.steps, "load_step", wraps=read) as reads:
                assert await agent.handler(app, claimed, "worker")
                assert [c.args[0] for c in reads.await_args_list] == [live.id, first.id]
            page = await host.tasks.list_tasks()
            with (
                patch.object(
                    host.tasks, "list_tasks", return_value=[t for t in page if t.id != live.id]
                ),
                pytest.raises(StandingDeliveryError, match="disappeared"),
            ):
                await agent.handler(app, claimed, "worker")

    asyncio.run(scenario())


def test_lease_fences_commit_without_polling_under_the_store_lock():
    async def scenario():
        host = _Host()
        original = host.registry.lease

        @asynccontextmanager
        async def lease(deployment, event):
            async with original(deployment, event) as current:

                def check():
                    assert not host.sessions._lock.locked()
                    return current()

                yield check

        for event, names, additions in (
            ("first", ["read"], ()),
            ("same", ["read"], ()),
            ("upgrade", ["read", "write"], ("write",)),
        ):
            async with host.app(names, _Provider()) as app:
                manifest = await _approved(app, host.registry, event, additions)
                agent = await host.register(app, event, approval=replace(manifest, lease=lease))
                store = app._runtime_session_store
                submit = store.apply_invocation_lifecycle_command
                committed = []

                async def apply(command, submit=submit, committed=committed):
                    assert host.registry.held
                    result = await submit(command)
                    assert host.registry.held
                    committed.append(result)
                    return result

                with patch.object(store, "apply_invocation_lifecycle_command", apply):
                    await host.deliver(app, agent, event)
                assert committed and not host.registry.held

    asyncio.run(scenario())
