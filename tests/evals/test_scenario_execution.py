from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator

import pytest
from pydantic import SecretStr

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.evals.execution import CorpusExecutionLimits, CorpusTarget, compile_corpus_suite
from cayu.evals.memory_attribution import (
    EVAL_MEMORY_ATTRIBUTION_MAX_BYTES,
    eval_memory_attribution_bounds_for_trial_count,
    eval_memory_attribution_max_bytes_for_trial_count,
    eval_memory_attribution_source_limit_for_trial_count,
)
from cayu.evals.scenario import (
    EvalScenarioDocumentV2,
    ScenarioApprovalCheckpointEventV2,
    ScenarioInitialInputEventV2,
    ScenarioInputV2,
    ScenarioQueuedInputEventV2,
    ScenarioResumedInputEventV2,
    ScenarioTextPartV2,
    ScenarioUserMessageV2,
)
from cayu.evals.scenario_execution import corpus_for_eval_scenario, run_compiled_eval_scenario
from cayu.evals.scenario_preflight import ScenarioLaunchSettingsV2, preflight_eval_scenario
from cayu.evals.store import (
    EvalRunInvocation,
    EvalRunRequest,
    EvalScenarioApprovalSubmission,
    EvalScenarioArtifactReference,
    EvalScenarioRunInvocation,
    EvalScenarioTrialFailureCode,
    EvalScenarioTrialPhase,
    EvalStoreTransientContention,
    InMemoryEvalStore,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.messages import Message
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import SessionMessageQuery
from cayu.sessions.requests import RunRequest
from cayu.storage.evals_sqlite import SQLiteEvalStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.user_input import UserInputTool


class _ApprovalProvider(ModelProvider):
    name = "scenario-approval-provider"

    def __init__(self, *, request_approval: bool = True) -> None:
        self.request_count = 0
        self.request_approval = request_approval

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:scenario-approval-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        del request
        self.request_count += 1
        if self.request_approval and self.request_count == 1:
            yield ModelStreamEvent.tool_call(
                id="call-approval",
                name="review_action",
                arguments={},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("approved answer")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _UserInputProvider(ModelProvider):
    name = "scenario-user-input-provider"

    def __init__(self) -> None:
        self.request_count = 0

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:scenario-user-input-provider",
            behavior_version="1",
            implementation_version="1",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        del request
        self.request_count += 1
        if self.request_count == 1:
            yield ModelStreamEvent.tool_call(
                id="call-environment",
                name="ask_user",
                arguments={"question": "Which environment?"},
            )
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            return
        yield ModelStreamEvent.text_delta("resumed with authored input")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


class _ReviewTool(Tool):
    spec = ToolSpec(
        name="review_action",
        description="Perform one reviewed action.",
        input_schema={"type": "object", "properties": {}},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:scenario-review-tool",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        return ToolResult(content="reviewed")


def _scenario(*, occurrence: int = 1, queued: bool = False) -> EvalScenarioDocumentV2:
    scenario_input = ScenarioInputV2.create(
        (ScenarioUserMessageV2.create((ScenarioTextPartV2(text="Review this request."),)),)
    )
    return EvalScenarioDocumentV2.create(
        id="review-request",
        target_key="assistant.default",
        name="Review request",
        events=(
            ScenarioInitialInputEventV2(
                sequence=0,
                id="initial",
                input=scenario_input,
            ),
            *(
                (
                    ScenarioQueuedInputEventV2(
                        sequence=1,
                        id="queued-follow-up",
                        input=scenario_input,
                        delivery_mode="next_turn",
                    ),
                )
                if queued
                else ()
            ),
            ScenarioApprovalCheckpointEventV2(
                sequence=2 if queued else 1,
                id="review-approval",
                tool_name="review_action",
                occurrence=occurrence,
            ),
        ),
    )


def _approval_target(
    provider: ModelProvider,
    *,
    session_store=None,
    max_trials: int = 2,
) -> CorpusTarget:
    app = CayuApp(session_store=session_store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="scenario-model"),
        tools=[_ReviewTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )
    return CorpusTarget(
        key="assistant.default",
        app=app,
        request_base=RunRequest(
            agent_name="assistant",
            messages=[],
            max_steps=8,
        ),
        bootstrap_messages=(Message.text("system", "Follow policy."),),
        application_release_id="release-current",
        limits=CorpusExecutionLimits(max_trials=max_trials, max_concurrency=2),
    )


def _user_input_target(provider: ModelProvider) -> CorpusTarget:
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="scenario-model"),
        tools=[UserInputTool()],
    )
    return CorpusTarget(
        key="assistant.default",
        app=app,
        request_base=RunRequest(agent_name="assistant", messages=[], max_steps=8),
        application_release_id="release-current",
    )


def _resumed_scenario() -> EvalScenarioDocumentV2:
    return EvalScenarioDocumentV2.create(
        id="resume-request",
        target_key="assistant.default",
        name="Resume request",
        events=(
            ScenarioInitialInputEventV2(
                sequence=0,
                id="initial",
                input=ScenarioInputV2.create(
                    (
                        ScenarioUserMessageV2.create(
                            (ScenarioTextPartV2(text="Ask which environment to use."),)
                        ),
                    )
                ),
            ),
            ScenarioResumedInputEventV2(
                sequence=1,
                id="environment-answer",
                resume_kind="user_input",
                input=ScenarioInputV2.create(
                    (ScenarioUserMessageV2.create((ScenarioTextPartV2(text="production"),)),)
                ),
            ),
        ),
    )


def _manual_resume_scenario() -> EvalScenarioDocumentV2:
    return EvalScenarioDocumentV2.create(
        id="manual-resume-request",
        target_key="assistant.default",
        name="Manual resume request",
        events=(
            ScenarioInitialInputEventV2(
                sequence=0,
                id="initial",
                input=ScenarioInputV2.create(
                    (
                        ScenarioUserMessageV2.create(
                            (ScenarioTextPartV2(text="Complete the first interaction."),)
                        ),
                    )
                ),
            ),
            ScenarioResumedInputEventV2(
                sequence=1,
                id="follow-up",
                resume_kind="manual_recovery",
                input=ScenarioInputV2.create(
                    (
                        ScenarioUserMessageV2.create(
                            (ScenarioTextPartV2(text="Complete the follow-up."),)
                        ),
                    )
                ),
            ),
        ),
    )


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_scenario_execution_waits_for_fresh_approval_and_publishes_corpus_result(
    tmp_path, queued, backend
) -> None:
    async def exercise() -> None:
        provider = _ApprovalProvider()
        session_store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(tmp_path / "scenario.sqlite")
        )
        target = _approval_target(provider, session_store=session_store)
        app = target.app
        scenario = _scenario(queued=queued)
        settings = ScenarioLaunchSettingsV2(timeout_seconds=30)
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            settings,
            actor_authorized=True,
        )
        assert preflight.ready is True
        assert preflight.binding is not None
        binding = preflight.binding
        scenario_invocation = EvalScenarioRunInvocation(
            scenario_revision=scenario.revision,
            binding_revision=binding.revision,
            environment_name=binding.environment_name,
            trials=binding.trials,
            timeout_seconds=binding.timeout_seconds,
            artifact_references=tuple(
                EvalScenarioArtifactReference(
                    requirement_id=item.requirement_id,
                    artifact_id=item.artifact_id,
                )
                for item in binding.artifacts
            ),
        )
        invocation = EvalRunInvocation(
            max_steps=binding.max_steps,
            limits=binding.operator_run_limits,
            cost_budget=binding.cost_budget,
            scenario=scenario_invocation,
        )
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")

        class ApprovalObservedEvalStore(InMemoryEvalStore):
            def __init__(self):
                super().__init__()
                self.approval_ready = asyncio.Event()

            async def update_scenario_trial(self, claim, trial):
                record = await super().update_scenario_trial(claim, trial)
                if trial.phase == EvalScenarioTrialPhase.AWAITING_APPROVAL:
                    self.approval_ready.set()
                return record

        store = ApprovalObservedEvalStore()
        await store.save_scenario(scenario, redact_json=app.redact_json)
        await store.save_corpus(corpus, redact_json=app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-run",
            idempotency_key="sha256:" + "a" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=invocation,
        )
        await store.admit_run(request, redact_json=app.redact_json)
        lease = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert lease is not None
        execution = asyncio.create_task(
            run_compiled_eval_scenario(
                target,
                compiled,
                scenario,
                binding,
                store=store,
                claim=lease.claim,
                max_concurrency=1,
                poll_seconds=0.001,
            )
        )
        # Wait for the committed progress boundary rather than repeatedly
        # copying an in-memory run while SQLite's worker threads need to run.
        approval_ready = asyncio.create_task(store.approval_ready.wait())
        try:
            done, _ = await asyncio.wait(
                {execution, approval_ready}, timeout=30, return_when=asyncio.FIRST_COMPLETED
            )
            if execution in done:
                await execution
                pytest.fail("Scenario finished before its approval checkpoint.")
            assert approval_ready in done, "Scenario did not publish its approval checkpoint."
        finally:
            approval_ready.cancel()
            await asyncio.gather(approval_ready, return_exceptions=True)
            if not store.approval_ready.is_set():
                execution.cancel()
                await asyncio.gather(execution, return_exceptions=True)
        run = await store.load_run(request.run_id)
        assert run is not None
        progress = run.scenario_progress
        assert progress is not None
        assert progress.trials[0].phase == "awaiting_approval"
        await store.submit_scenario_approval(
            request.run_id,
            EvalScenarioApprovalSubmission(
                expected_progress_revision=progress.revision,
                trial_number=1,
                event_id="review-approval",
                decision="approve",
                actor_id="reviewer",
            ),
        )
        result = await execution
        published = await store.publish_result(
            lease.claim,
            result,
            redact_json=app.redact_json,
        )

        assert published.status == "completed"
        assert published.scenario_progress is not None
        assert published.scenario_progress.trials[0].phase == "completed"
        assert result.run.status == "passed"
        assert result.run.cases[0].trials[0].output.text == "approved answer"
        assert provider.request_count == 2
        if queued:
            session_id = published.scenario_progress.trials[0].session_id
            assert session_id is not None
            read_store = (
                SQLiteSessionStore(tmp_path / "scenario.sqlite")
                if backend == "sqlite"
                else session_store
            )
            page = await read_store.inspect_session_messages(
                SessionMessageQuery(session_id=session_id)
            )
            assert len(page.records) == 1
            message = page.records[0].message
            assert message is not None
            assert message.requested_by is not None
            assert message.requested_by.subject == "cayu:eval-scenario"
            assert message.requested_by.source == "system"
            assert page.records[0].status == "delivered"

    asyncio.run(exercise())


@pytest.mark.parametrize("positional_background", [None, False, True])
def test_scenario_execution_partitions_memory_limits_before_trial_dispatch(
    positional_background,
) -> None:
    async def exercise() -> None:
        trial_count = 10
        provider = (
            _ApprovalProvider(request_approval=False)
            if positional_background is None
            else ScriptedModelProvider(
                [[ModelStreamEvent.completed()] for _ in range(trial_count)],
                background=positional_background,
            )
        )
        target = _approval_target(provider, max_trials=trial_count)
        scenario = _scenario()
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(
                trials=trial_count,
                max_concurrency=2,
                timeout_seconds=30,
            ),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = InMemoryEvalStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-memory-bounds",
            idempotency_key="sha256:" + "9" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=2,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        claimed = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert claimed is not None

        if positional_background is not None:
            with pytest.raises(ValueError, match="Concurrent eval suites"):
                await run_compiled_eval_scenario(
                    target,
                    compiled,
                    scenario,
                    binding,
                    store=store,
                    claim=claimed.claim,
                    max_concurrency=2,
                    poll_seconds=0.001,
                )
            assert provider.requests == []
            assert provider.background_operation_ids == ()
            retained = await store.load_run(claimed.claim.run_id)
            assert retained.scenario_progress is None
            return

        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=claimed.claim,
            max_concurrency=2,
            poll_seconds=0.001,
        )

        expected_bounds = eval_memory_attribution_bounds_for_trial_count(trial_count)
        expected_source_limit = eval_memory_attribution_source_limit_for_trial_count(trial_count)
        expected_max_bytes = eval_memory_attribution_max_bytes_for_trial_count(trial_count)
        assert expected_max_bytes < EVAL_MEMORY_ATTRIBUTION_MAX_BYTES
        trials = result.run.cases[0].trials
        assert len(trials) == trial_count
        assert provider.request_count == trial_count
        assert all(trial.memory_attribution.effective_bounds == expected_bounds for trial in trials)
        assert all(
            trial.memory_attribution.effective_source_limit == expected_source_limit
            for trial in trials
        )
        assert all(
            trial.memory_attribution.effective_max_bytes == expected_max_bytes for trial in trials
        )

    asyncio.run(exercise())


def test_scenario_checkpoint_contention_retries_without_trial_redispatch() -> None:
    class ContendedCheckpointStore(InMemoryEvalStore):
        def __init__(self) -> None:
            super().__init__()
            self.checkpoint_attempts = 0

        async def save_trial_checkpoint(self, *args, **kwargs) -> None:
            self.checkpoint_attempts += 1
            if self.checkpoint_attempts == 1:
                raise EvalStoreTransientContention("checkpoint publication deferred")
            await super().save_trial_checkpoint(*args, **kwargs)

    async def exercise() -> None:
        provider = _ApprovalProvider(request_approval=False)
        target = _approval_target(provider, max_trials=1)
        scenario = _scenario()
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(
                trials=1,
                max_concurrency=1,
                timeout_seconds=30,
            ),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = ContendedCheckpointStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-checkpoint-contention",
            idempotency_key="sha256:" + "7" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        claimed = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert claimed is not None

        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=claimed.claim,
            max_concurrency=1,
            poll_seconds=0.001,
        )

        assert len(result.run.cases[0].trials) == 1
        assert store.checkpoint_attempts == 2
        assert provider.request_count == 1

    asyncio.run(exercise())


def test_scenario_execution_resumes_only_missing_durable_terminal_trials() -> None:
    class CheckpointCrashStore(InMemoryEvalStore):
        def __init__(self) -> None:
            super().__init__()
            self.crash_after_first_checkpoint = True

        async def save_trial_checkpoint(self, claim, checkpoint, *, redact_json) -> None:
            await super().save_trial_checkpoint(
                claim,
                checkpoint,
                redact_json=redact_json,
            )
            if self.crash_after_first_checkpoint:
                self.crash_after_first_checkpoint = False
                raise RuntimeError("simulated process loss after durable checkpoint")

    async def exercise() -> None:
        trial_count = 3
        provider = _ApprovalProvider(request_approval=False)
        target = _approval_target(provider, max_trials=trial_count)
        scenario = EvalScenarioDocumentV2.create(
            id="simple-restart",
            target_key=target.key,
            name="Simple restart",
            events=(
                ScenarioInitialInputEventV2(
                    sequence=0,
                    id="initial",
                    input=ScenarioInputV2.create(
                        (
                            ScenarioUserMessageV2.create(
                                (ScenarioTextPartV2(text="Complete this request."),)
                            ),
                        )
                    ),
                ),
            ),
        )
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(
                trials=trial_count,
                max_concurrency=1,
                timeout_seconds=30,
            ),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = CheckpointCrashStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-terminal-restart",
            idempotency_key="sha256:" + "e" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        first = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert first is not None
        with pytest.raises(ExceptionGroup, match="unhandled errors in a TaskGroup"):
            await run_compiled_eval_scenario(
                target,
                compiled,
                scenario,
                binding,
                store=store,
                claim=first.claim,
                max_concurrency=1,
                poll_seconds=0.001,
            )
        assert provider.request_count == 1
        await store.release_run(first.claim)

        second = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert second is not None
        assert second.run.scenario_progress is not None
        assert second.run.scenario_progress.trials[0].phase == "completed"
        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=second.claim,
            max_concurrency=1,
            poll_seconds=0.001,
        )

        assert provider.request_count == trial_count
        assert [trial.trial_number for trial in result.run.cases[0].trials] == [1, 2, 3]
        assert result.run.cases[0].reliability.passed_trials == trial_count

    asyncio.run(exercise())


def test_scenario_execution_rejects_the_wrong_approval_occurrence() -> None:
    async def exercise() -> None:
        target = _approval_target(_ApprovalProvider())
        scenario = _scenario(occurrence=2)
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(timeout_seconds=30),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = InMemoryEvalStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-occurrence-run",
            idempotency_key="sha256:" + "e" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        claimed = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert claimed is not None

        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=claimed.claim,
            max_concurrency=1,
            poll_seconds=0.001,
        )

        run = await store.load_run(request.run_id)
        assert run is not None and run.scenario_progress is not None
        trial = run.scenario_progress.trials[0]
        assert trial.phase is EvalScenarioTrialPhase.ERROR
        assert trial.failure_code == "expected_approval_unavailable"
        assert result.run.status == "error"
        assert result.run.cases[0].trials[0].code == "execution_failed"

    asyncio.run(exercise())


def test_scenario_execution_timeout_closes_pending_trial_progress() -> None:
    async def exercise() -> None:
        target = _approval_target(_ApprovalProvider())
        scenario = _scenario()
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(timeout_seconds=1),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = InMemoryEvalStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-timeout-run",
            idempotency_key="sha256:" + "a" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        claimed = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert claimed is not None

        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=claimed.claim,
            max_concurrency=1,
            poll_seconds=0.001,
        )

        run = await store.load_run(request.run_id)
        assert run is not None and run.scenario_progress is not None
        trial = run.scenario_progress.trials[0]
        assert trial.phase is EvalScenarioTrialPhase.ERROR
        assert trial.failure_code is EvalScenarioTrialFailureCode.EXECUTION_FAILED
        assert result.run.status == "error"
        assert result.run.cases[0].trials[0].code == "case_timeout"

    asyncio.run(exercise())


def test_scenario_resumed_input_recovers_the_same_checkpoint_after_claim_release() -> None:
    async def exercise() -> None:
        provider = _UserInputProvider()
        target = _user_input_target(provider)
        scenario = _resumed_scenario()
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(timeout_seconds=30),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = InMemoryEvalStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-resume-run",
            idempotency_key="sha256:" + "d" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        first = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert first is not None
        checkpoint_written = asyncio.Event()
        hold_checkpoint = asyncio.Event()
        original_update = store.update_scenario_trial

        async def pause_after_resume_checkpoint(claim, trial):
            updated = await original_update(claim, trial)
            if trial.phase is EvalScenarioTrialPhase.AWAITING_RESUME:
                checkpoint_written.set()
                await hold_checkpoint.wait()
            return updated

        store.update_scenario_trial = pause_after_resume_checkpoint  # type: ignore[method-assign]
        first_execution = asyncio.create_task(
            run_compiled_eval_scenario(
                target,
                compiled,
                scenario,
                binding,
                store=store,
                claim=first.claim,
                max_concurrency=1,
                poll_seconds=0.001,
            )
        )
        await asyncio.wait_for(checkpoint_written.wait(), timeout=5)
        waiting = await store.load_run(request.run_id)
        assert waiting is not None and waiting.scenario_progress is not None
        waiting_trial = waiting.scenario_progress.trials[0]
        assert waiting_trial.phase is EvalScenarioTrialPhase.AWAITING_RESUME
        assert waiting_trial.pending_event_id == "environment-answer"
        assert waiting_trial.pending_input_id is not None
        first_execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_execution
        store.update_scenario_trial = original_update  # type: ignore[method-assign]
        await store.release_run(first.claim)

        second = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert second is not None and second.run.scenario_progress is not None
        resumed = second.run.scenario_progress.trials[0]
        assert resumed.phase is EvalScenarioTrialPhase.AWAITING_RESUME
        assert resumed.session_id == waiting_trial.session_id
        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=second.claim,
            max_concurrency=1,
            poll_seconds=0.001,
        )
        published = await store.publish_result(
            second.claim,
            result,
            redact_json=target.app.redact_json,
        )
        assert published.status == "completed"
        assert result.run.status == "passed"
        assert result.run.cases[0].trials[0].output.text == "resumed with authored input"
        assert provider.request_count == 2

    asyncio.run(exercise())


def test_scenario_session_resume_recovers_the_same_checkpoint_after_claim_release() -> None:
    async def exercise() -> None:
        provider = _ApprovalProvider(request_approval=False)
        target = _approval_target(provider)
        scenario = _manual_resume_scenario()
        preflight = await preflight_eval_scenario(
            scenario,
            target,
            ScenarioLaunchSettingsV2(timeout_seconds=30),
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")
        store = InMemoryEvalStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-manual-resume-run",
            idempotency_key="sha256:" + "f" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        first = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert first is not None
        checkpoint_written = asyncio.Event()
        hold_checkpoint = asyncio.Event()
        original_update = store.update_scenario_trial

        async def pause_after_resume_checkpoint(claim, trial):
            updated = await original_update(claim, trial)
            if (
                trial.phase is EvalScenarioTrialPhase.AWAITING_RESUME
                and trial.pending_resume_kind == "manual_recovery"
            ):
                checkpoint_written.set()
                await hold_checkpoint.wait()
            return updated

        store.update_scenario_trial = pause_after_resume_checkpoint  # type: ignore[method-assign]
        first_execution = asyncio.create_task(
            run_compiled_eval_scenario(
                target,
                compiled,
                scenario,
                binding,
                store=store,
                claim=first.claim,
                max_concurrency=1,
                poll_seconds=0.001,
            )
        )
        await asyncio.wait_for(checkpoint_written.wait(), timeout=5)
        first_execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_execution
        store.update_scenario_trial = original_update  # type: ignore[method-assign]
        await store.release_run(first.claim)

        second = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert second is not None and second.run.scenario_progress is not None
        resumed = second.run.scenario_progress.trials[0]
        assert resumed.phase is EvalScenarioTrialPhase.AWAITING_RESUME
        assert resumed.pending_event_id == "follow-up"
        assert resumed.pending_resume_kind == "manual_recovery"
        result = await run_compiled_eval_scenario(
            target,
            compiled,
            scenario,
            binding,
            store=store,
            claim=second.claim,
            max_concurrency=1,
            poll_seconds=0.001,
        )
        assert result.run.status == "passed"
        assert result.run.cases[0].trials[0].output.text == "approved answer"
        assert provider.request_count == 2

    asyncio.run(exercise())


def test_scenario_approval_checkpoint_recovers_after_sqlite_coordinator_restart(
    tmp_path,
) -> None:
    async def exercise() -> None:
        eval_path = tmp_path / "evals.sqlite"
        runtime_path = tmp_path / "runtime.sqlite"
        key = base64.urlsafe_b64encode(bytes([7]) * 32).decode("ascii").rstrip("=")
        alias_codec = PublicAuthorityAliasCodec(
            PublicAuthorityAliasKeyring(
                active_key_id="test",
                keys={"test": SecretStr(key)},
            )
        )
        first_runtime_store = SQLiteSessionStore(
            runtime_path,
            public_authority_alias_codec=alias_codec,
        )
        first_provider = _ApprovalProvider()
        first_target = _approval_target(first_provider, session_store=first_runtime_store)
        scenario = _scenario()
        settings = ScenarioLaunchSettingsV2(timeout_seconds=30)
        preflight = await preflight_eval_scenario(
            scenario,
            first_target,
            settings,
            actor_authorized=True,
        )
        assert preflight.binding is not None
        binding = preflight.binding
        invocation = EvalRunInvocation(
            max_steps=binding.max_steps,
            limits=binding.operator_run_limits,
            cost_budget=binding.cost_budget,
            scenario=EvalScenarioRunInvocation(
                scenario_revision=scenario.revision,
                binding_revision=binding.revision,
                environment_name=binding.environment_name,
                trials=binding.trials,
                timeout_seconds=binding.timeout_seconds,
            ),
        )
        corpus = corpus_for_eval_scenario(scenario, binding, first_target)
        first_compiled = compile_corpus_suite(corpus, first_target, "scenario")
        first_store = SQLiteEvalStore(eval_path)
        await first_store.save_scenario(scenario, redact_json=first_target.app.redact_json)
        await first_store.save_corpus(corpus, redact_json=first_target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-restart-run",
            idempotency_key="sha256:" + "c" * 64,
            corpus_revision=corpus.revision,
            target_key=first_target.key,
            suite_id="scenario",
            suite_revision=first_compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=invocation,
        )
        await first_store.admit_run(request, redact_json=first_target.app.redact_json)
        first_lease = await first_store.claim_run(target_key=first_target.key, lease_seconds=30)
        assert first_lease is not None
        first_execution = asyncio.create_task(
            run_compiled_eval_scenario(
                first_target,
                first_compiled,
                scenario,
                binding,
                store=first_store,
                claim=first_lease.claim,
                max_concurrency=1,
                poll_seconds=0.001,
            )
        )
        while True:
            waiting = await first_store.load_run(request.run_id)
            assert waiting is not None
            if (
                waiting.scenario_progress is not None
                and waiting.scenario_progress.trials[0].phase == "awaiting_approval"
            ):
                break
            await asyncio.sleep(0)
        first_execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_execution
        await first_store.release_run(first_lease.claim)
        await first_runtime_store.close()
        await first_store.close()

        second_runtime_store = SQLiteSessionStore(
            runtime_path,
            public_authority_alias_codec=alias_codec,
        )
        second_provider = _ApprovalProvider(request_approval=False)
        second_target = _approval_target(second_provider, session_store=second_runtime_store)
        second_preflight = await preflight_eval_scenario(
            scenario,
            second_target,
            settings,
            actor_authorized=True,
        )
        assert second_preflight.binding == binding
        second_compiled = compile_corpus_suite(corpus, second_target, "scenario")
        second_store = SQLiteEvalStore(eval_path)
        try:
            second_lease = await second_store.claim_run(
                target_key=second_target.key,
                lease_seconds=30,
            )
            assert second_lease is not None
            resumed = second_lease.run.scenario_progress
            assert resumed is not None
            assert resumed.trials[0].phase == "awaiting_approval"
            assert resumed.trials[0].session_id is not None
            second_execution = asyncio.create_task(
                run_compiled_eval_scenario(
                    second_target,
                    second_compiled,
                    scenario,
                    binding,
                    store=second_store,
                    claim=second_lease.claim,
                    max_concurrency=1,
                    poll_seconds=0.001,
                )
            )
            await second_store.submit_scenario_approval(
                request.run_id,
                EvalScenarioApprovalSubmission(
                    expected_progress_revision=resumed.revision,
                    trial_number=1,
                    event_id="review-approval",
                    decision="approve",
                    actor_id="restart-reviewer",
                ),
            )
            result = await second_execution
            execution_record = await second_store.load_run(request.run_id)
            assert execution_record is not None
            assert execution_record.scenario_progress is not None
            execution_trial = execution_record.scenario_progress.trials[0]
            published = await second_store.publish_result(
                second_lease.claim,
                result,
                redact_json=second_target.app.redact_json,
            )
            assert published.status == "completed"
            trial = result.run.cases[0].trials[0]
            assert result.run.status == "passed", (
                trial.status,
                trial.code,
                trial.message,
                execution_trial.phase,
                execution_trial.failure_code,
                second_provider.request_count,
            )
            assert trial.output.text == "approved answer"
            assert first_provider.request_count == 1
            assert second_provider.request_count == 1
        finally:
            await second_runtime_store.close()
            await second_store.close()

    asyncio.run(exercise())


class _RecordingAnswerProvider(_ApprovalProvider):
    def __init__(self, *, fail_first: bool = False) -> None:
        super().__init__(request_approval=False)
        self.texts: list[list[str]] = []
        self.fail_first = fail_first

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.texts.append(
            [
                part.text
                for message in request.messages
                for part in message.content
                if hasattr(part, "text")
            ]
        )
        if self.fail_first:
            raise RuntimeError("provider unavailable")
        async for event in super().stream(request):
            yield event


async def _run_queued_text_scenario(provider, steps):
    """Run initial input "first" followed by ``(delivery_mode, text)`` queued steps."""

    target = _approval_target(provider)

    def text_input(text: str) -> ScenarioInputV2:
        return ScenarioInputV2.create(
            (ScenarioUserMessageV2.create((ScenarioTextPartV2(text=text),)),)
        )

    scenario = EvalScenarioDocumentV2.create(
        id="queued-steps",
        target_key="assistant.default",
        name="Queued steps",
        events=(
            ScenarioInitialInputEventV2(sequence=0, id="initial", input=text_input("first")),
            *(
                ScenarioQueuedInputEventV2(
                    sequence=index,
                    id=f"step-{index}",
                    input=text_input(text),
                    delivery_mode=mode,
                )
                for index, (mode, text) in enumerate(steps, start=1)
            ),
        ),
    )
    preflight = await preflight_eval_scenario(
        scenario,
        target,
        ScenarioLaunchSettingsV2(timeout_seconds=30),
        actor_authorized=True,
    )
    assert preflight.binding is not None
    binding = preflight.binding
    corpus = corpus_for_eval_scenario(scenario, binding, target)
    compiled = compile_corpus_suite(corpus, target, "scenario")
    store = InMemoryEvalStore()
    await store.save_scenario(scenario, redact_json=target.app.redact_json)
    await store.save_corpus(corpus, redact_json=target.app.redact_json)
    request = EvalRunRequest(
        run_id="scenario-queued-steps",
        idempotency_key="sha256:" + "7" * 64,
        corpus_revision=corpus.revision,
        target_key=target.key,
        suite_id="scenario",
        suite_revision=compiled.run_contract.suite_revision,
        max_concurrency=1,
        invocation=EvalRunInvocation(
            max_steps=binding.max_steps,
            limits=binding.operator_run_limits,
            cost_budget=binding.cost_budget,
            scenario=EvalScenarioRunInvocation(
                scenario_revision=scenario.revision,
                binding_revision=binding.revision,
                environment_name=binding.environment_name,
                trials=binding.trials,
                timeout_seconds=binding.timeout_seconds,
            ),
        ),
    )
    await store.admit_run(request, redact_json=target.app.redact_json)
    claimed = await store.claim_run(target_key=target.key, lease_seconds=30)
    assert claimed is not None
    result = await run_compiled_eval_scenario(
        target,
        compiled,
        scenario,
        binding,
        store=store,
        claim=claimed.claim,
        max_concurrency=1,
        poll_seconds=0.001,
    )
    run = await store.load_run(request.run_id)
    assert run is not None and run.scenario_progress is not None
    return result, run.scenario_progress.trials


def test_scenario_on_idle_step_arrives_after_the_first_answer() -> None:
    async def exercise() -> None:
        provider = _RecordingAnswerProvider()
        result, _ = await _run_queued_text_scenario(provider, [("on_idle", "after the answer")])

        assert result.run.status == "passed"
        # A "When idle" step arrives after the first completed model step,
        # never in the first model request.
        assert len(provider.texts) == 2
        assert "after the answer" not in provider.texts[0]
        assert provider.texts[1][-1] == "after the answer"

    asyncio.run(exercise())


def test_scenario_steps_after_an_on_idle_step_wait_with_it() -> None:
    async def exercise() -> None:
        provider = _RecordingAnswerProvider()
        await _run_queued_text_scenario(
            provider, [("on_idle", "idle step"), ("next_turn", "later next-turn step")]
        )

        # Steps keep their listed order: the next-turn step listed after the
        # on-idle step is held with it, then delivered first at the boundary.
        assert len(provider.texts) == 2
        assert provider.texts[0][-1] == "first"
        assert provider.texts[1][-2:] == ["later next-turn step", "idle step"]

    asyncio.run(exercise())


def test_scenario_failing_first_model_step_grades_the_held_on_idle_step_as_unreached() -> None:
    async def exercise() -> None:
        provider = _RecordingAnswerProvider(fail_first=True)
        result, trials = await _run_queued_text_scenario(provider, [("on_idle", "never sent")])

        # The session failed before any model step completed: the trial is
        # graded as a failed run, not reported as a harness error.
        assert len(provider.texts) == 1
        assert result.run.status == "failed"
        assert [trial.phase for trial in trials] == [EvalScenarioTrialPhase.COMPLETED]
        assert trials[0].failure_code is None

    asyncio.run(exercise())


class _FinalReviewTool(_ReviewTool):
    spec = _ReviewTool.spec.model_copy(update={"effect": ToolEffect.IDEMPOTENT})


def test_scenario_on_idle_step_after_an_approval_that_ends_the_turn_is_delivered() -> None:
    async def exercise() -> None:
        # The first request calls the approval-gated tool; after approval that
        # tool's result ends the turn, so the resolution stream has no model
        # step. The on-idle step must still reach the agent at idle.
        provider = _RecordingAnswerProvider()
        provider.request_approval = True
        app = CayuApp(enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="scenario-model"),
            tools=[_FinalReviewTool()],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
        target = CorpusTarget(
            key="assistant.default",
            app=app,
            request_base=RunRequest(
                agent_name="assistant",
                messages=[],
                max_steps=8,
                tool_completion={"tool_names": ["review_action"]},
            ),
            application_release_id="release-current",
        )

        def text_input(text: str) -> ScenarioInputV2:
            return ScenarioInputV2.create(
                (ScenarioUserMessageV2.create((ScenarioTextPartV2(text=text),)),)
            )

        scenario = EvalScenarioDocumentV2.create(
            id="approval-then-idle",
            target_key="assistant.default",
            name="Approval then idle",
            events=(
                ScenarioInitialInputEventV2(sequence=0, id="initial", input=text_input("first")),
                ScenarioApprovalCheckpointEventV2(
                    sequence=1, id="review-approval", tool_name="review_action", occurrence=1
                ),
                ScenarioQueuedInputEventV2(
                    sequence=2,
                    id="idle-after-approval",
                    input=text_input("after the approved tool"),
                    delivery_mode="on_idle",
                ),
            ),
        )
        preflight = await preflight_eval_scenario(
            scenario, target, ScenarioLaunchSettingsV2(timeout_seconds=30), actor_authorized=True
        )
        assert preflight.binding is not None
        binding = preflight.binding
        corpus = corpus_for_eval_scenario(scenario, binding, target)
        compiled = compile_corpus_suite(corpus, target, "scenario")

        class ApprovalObservedEvalStore(InMemoryEvalStore):
            def __init__(self):
                super().__init__()
                self.approval_ready = asyncio.Event()

            async def update_scenario_trial(self, claim, trial):
                record = await super().update_scenario_trial(claim, trial)
                if trial.phase == EvalScenarioTrialPhase.AWAITING_APPROVAL:
                    self.approval_ready.set()
                return record

        store = ApprovalObservedEvalStore()
        await store.save_scenario(scenario, redact_json=target.app.redact_json)
        await store.save_corpus(corpus, redact_json=target.app.redact_json)
        request = EvalRunRequest(
            run_id="scenario-approval-then-idle",
            idempotency_key="sha256:" + "6" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id="scenario",
            suite_revision=compiled.run_contract.suite_revision,
            max_concurrency=1,
            invocation=EvalRunInvocation(
                max_steps=binding.max_steps,
                limits=binding.operator_run_limits,
                cost_budget=binding.cost_budget,
                scenario=EvalScenarioRunInvocation(
                    scenario_revision=scenario.revision,
                    binding_revision=binding.revision,
                    environment_name=binding.environment_name,
                    trials=binding.trials,
                    timeout_seconds=binding.timeout_seconds,
                ),
            ),
        )
        await store.admit_run(request, redact_json=target.app.redact_json)
        lease = await store.claim_run(target_key=target.key, lease_seconds=30)
        assert lease is not None
        execution = asyncio.create_task(
            run_compiled_eval_scenario(
                target,
                compiled,
                scenario,
                binding,
                store=store,
                claim=lease.claim,
                max_concurrency=1,
                poll_seconds=0.001,
            )
        )
        try:
            await asyncio.wait_for(store.approval_ready.wait(), 30)
        finally:
            if not store.approval_ready.is_set():
                execution.cancel()
                await asyncio.gather(execution, return_exceptions=True)
        run = await store.load_run(request.run_id)
        assert run is not None and run.scenario_progress is not None
        await store.submit_scenario_approval(
            request.run_id,
            EvalScenarioApprovalSubmission(
                expected_progress_revision=run.scenario_progress.revision,
                trial_number=1,
                event_id="review-approval",
                decision="approve",
                actor_id="reviewer",
            ),
        )
        await asyncio.wait_for(execution, 30)

        assert len(provider.texts) == 2
        assert "after the approved tool" not in provider.texts[0]
        assert provider.texts[1][-1] == "after the approved tool"
        session_id = f"{lease.claim.run_id}-scenario-{lease.claim.epoch}-1"
        page = await target.app.session_store.inspect_session_messages(
            SessionMessageQuery(session_id=session_id)
        )
        assert [record.status for record in page.records] == ["delivered"]

    asyncio.run(exercise())
