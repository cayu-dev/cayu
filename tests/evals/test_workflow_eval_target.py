from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from tests.core.test_model_slots import FakeBroker

from cayu._workspace_mutation import WorkspaceMutationSettlementError
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.cli import main
from cayu.configuration import CayuConfig, EvalConfig
from cayu.connections import ModelSlots
from cayu.evals.assertions import (
    ChildSessionCompleted,
    FinalOutputContains,
    ToolCalled,
    ToolsCalledInOrder,
)
from cayu.evals.corpus import (
    CorpusUserMessageSpec,
    EvalCaseSpec,
    EvalCorpusDocument,
    EvalSuiteSpec,
    EvaluationEvidencePolicySpec,
    EvaluationSourceIdentityV1,
    FinalOutputEqualsAssertionSpec,
    ProcessEventsInOrderAssertionSpec,
    RunInputSpec,
    ToolCalledAssertionSpec,
    TrialRequestSpec,
)
from cayu.evals.execution import (
    WorkflowEvalTarget,
    _run_compiled_corpus_suite,
    compile_corpus_suite,
    run_corpus_suite,
)
from cayu.evals.execution_comparison import CorpusComparisonReason, compare_corpus_execution_results
from cayu.evals.execution_reporting import (
    corpus_execution_result_from_json,
    corpus_execution_result_to_json,
    render_corpus_execution_html,
)
from cayu.evals.models import EvalRun, EvalStatus
from cayu.evals.reporting import (
    load_eval_run,
    load_trajectory,
    render_html_report,
    write_eval_run_json,
    write_trajectory_json,
)
from cayu.evals.result_contract import EvalTrialDiagnosticCode
from cayu.evals.runner import (
    EvalCase,
    EvalPlan,
    EvalSuite,
    evaluate_assertions,
    run_workflow_eval_suite,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.evals.workflow_target import (
    WORKFLOW_EVAL_DEFAULT_CLOSE_TIMEOUT_SECONDS,
    WorkflowEvalExecution,
    WorkflowEvalInstanceScope,
    WorkflowEvalResult,
    workflow_eval_output_sha256,
    workflow_eval_trial_session_id,
)
from cayu.messages import Message, MessageRole
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._run_identity import attention_withheld, is_eval_trial
from cayu.sessions.requests import RunRequest
from cayu.sessions.store import SessionStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from cayu.workflows.base import WorkflowSpec
from cayu.workflows.workflow import WorkflowBase, parallel, step

_REVISION = "sha256:" + "1" * 64
_SECOND_REVISION = "sha256:" + "2" * 64


class _EchoTool(Tool):
    spec = ToolSpec(
        name="echo",
        description="Echo text.",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:workflow-eval-echo-tool",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx
        return ToolResult(content=args["text"])


class _TwoChildWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="two-child-eval")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        await step(ctx, agent="first", step_id="first", prompt="first")
        second = await step(ctx, agent="second", step_id="second", prompt="second")
        yield await ctx.completed({"answer": second.text})


class _NoChildWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="no-child-eval")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        yield await ctx.completed({"answer": "done"})


class _MissingCompletionWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="missing-completion-eval")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()


class _DuplicateCompletionWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="duplicate-completion-eval")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        yield await ctx.completed({"answer": "first"})
        yield await ctx.completed({"answer": "second"})


class _FailingWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="failing-workflow-eval")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        raise RuntimeError("private workflow failure")


class _OverlappingWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="overlapping-workflow-eval")

    def __init__(self, app: CayuApp, *, case_id: str, state: dict) -> None:
        super().__init__(app)
        self._case_id = case_id
        self._state = state

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        self._state["active"] += 1
        self._state["max_active"] = max(
            self._state["max_active"],
            self._state["active"],
        )
        if self._state["active"] == 2:
            self._state["overlap"].set()
        try:
            await asyncio.wait_for(self._state["overlap"].wait(), timeout=1)
            yield await ctx.completed({"answer": self._case_id})
        finally:
            self._state["active"] -= 1


class _BlockingWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="blocking-workflow-eval")

    def __init__(self, app: CayuApp, *, started: asyncio.Event) -> None:
        super().__init__(app)
        self._started = started

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        self._started.set()
        await asyncio.Event().wait()
        yield await ctx.completed({"answer": "unreachable"})


class _ParallelEvidenceWorkflow(WorkflowBase):
    spec = WorkflowSpec(name="parallel-workflow-eval")

    async def run(self, session_id: str):
        ctx = self.context(session_id)
        yield await ctx.start()
        planner = await step(ctx, agent="planner", step_id="plan", prompt="plan")
        solver = await step(
            ctx,
            agent="solver",
            step_id="solve",
            prompt=planner.text,
        )
        verifiers = await parallel(
            [
                step(
                    ctx,
                    agent="verifier-a",
                    step_id="verify-a",
                    prompt=solver.text,
                ),
                step(
                    ctx,
                    agent="verifier-b",
                    step_id="verify-b",
                    prompt=solver.text,
                ),
            ]
        )
        verifier_outputs = verifiers.outputs
        branch = await step(
            ctx,
            agent="branch",
            step_id="branch",
            prompt="\n".join(str(output) for output in verifier_outputs),
        )
        adjudicator = await step(
            ctx,
            agent="adjudicator",
            step_id="adjudicate",
            prompt=branch.text,
        )
        yield await ctx.completed({"answer": adjudicator.text})


def _register_app(
    batches: list[list[ModelStreamEvent]] | None = None,
    *,
    session_store: SessionStore | None = None,
    config: CayuConfig | None = None,
    provider: ScriptedModelProvider | None = None,
) -> CayuApp:
    app = CayuApp(config=config, session_store=session_store, enable_logging=False)
    app.register_provider(provider or ScriptedModelProvider(batches or []), default=True)
    app.register_agent(AgentSpec(name="first", model="scripted-model"), tools=[_EchoTool()])
    app.register_agent(AgentSpec(name="second", model="scripted-model"), tools=[_EchoTool()])
    for agent_name in (
        "planner",
        "solver",
        "verifier-a",
        "verifier-b",
        "branch",
        "adjudicator",
    ):
        app.register_agent(AgentSpec(name=agent_name, model="scripted-model"))
    return app


def _target(
    app: CayuApp,
    workflow_type: type[WorkflowBase],
    *,
    factory: Callable | None = None,
    projector: Callable | None = None,
    instance_scope: WorkflowEvalInstanceScope = WorkflowEvalInstanceScope.SHARED,
    application_context: dict | None = None,
    implementation_revision: str = _REVISION,
    close_timeout_seconds: float = WORKFLOW_EVAL_DEFAULT_CLOSE_TIMEOUT_SECONDS,
) -> WorkflowEvalTarget:
    return WorkflowEvalTarget(
        key="workflow-target",
        app=app,
        close_timeout_seconds=close_timeout_seconds,
        request_base=RunRequest(agent_name="first", messages=[]),
        application_release_id="workflow-release",
        evidence_policy=EvaluationEvidencePolicySpec.standard(),
        workflow_spec=workflow_type.spec,
        implementation_revision=implementation_revision,
        result_projector_revision=_REVISION,
        execution_scope_revision=_REVISION,
        instance_scope=instance_scope,
        application_context={} if application_context is None else application_context,
        workflow_factory=(
            factory
            if factory is not None
            else lambda invocation: WorkflowEvalExecution(
                app=app,
                workflow=workflow_type(app),
            )
        ),
        result_projector=(
            projector
            if projector is not None
            else lambda evidence: WorkflowEvalResult(
                final_output=evidence.completion_event.payload["answer"],
                structured_output={"answer": evidence.completion_event.payload["answer"]},
            )
        ),
    )


def _suite(*assertions) -> EvalSuite:
    return EvalSuite(
        id="workflow-suite",
        cases=[
            EvalCase(
                id="workflow-case",
                request=RunRequest(
                    agent_name="first",
                    messages=[Message.text(MessageRole.USER, "run the workflow")],
                ),
                assertions=list(assertions),
            )
        ],
    )


def _corpus(*assertions, trials: int = 1) -> EvalCorpusDocument:
    policy = EvaluationEvidencePolicySpec.standard()
    suite = EvalSuiteSpec.create(
        id="workflow-suite",
        name="Workflow suite",
        trial_request=TrialRequestSpec(trials=trials, timeout_seconds=30),
    )
    case = EvalCaseSpec.create(
        id="workflow-case",
        suite_id=suite.id,
        name="Workflow case",
        source=EvaluationSourceIdentityV1(
            application_release_id="captured-release",
            app_manifest_schema_version="7",
            app_manifest_fingerprint="a" * 64,
            evidence_revision=_REVISION,
        ),
        input=RunInputSpec(messages=(CorpusUserMessageSpec(text="run the workflow"),)),
        assertions=assertions,
    )
    return EvalCorpusDocument.create(
        target_key="workflow-target",
        evidence_policy=policy,
        suites=(suite,),
        cases=(case,),
    )


def build_cli_app() -> CayuApp:
    return _register_app()


def build_cli_workflow_eval_plan() -> EvalPlan:
    app = _register_app()
    return EvalPlan(
        workflow_target=_target(app, _NoChildWorkflow),
        suite=_suite(FinalOutputContains("done")),
    )


def test_per_trial_app_reads_its_slots_before_workflow_profile_validation() -> None:
    broker = FakeBroker()
    broker.bind("primary", "bound-model")

    def build_app(reader):
        app = CayuApp(enable_logging=False, model_slots=reader)
        provider = ScriptedModelProvider(
            [
                [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed({})]
                for _ in range(2)
            ]
        )
        app.register_provider(provider, default=True)
        app.require_model("primary", default="fallback-model")
        for agent in ("first", "second"):
            app.register_agent(AgentSpec(name=agent, model="fixture-model"), model_slot="primary")
        return app, provider

    async def run():
        app, _ = build_app(ModelSlots(broker))
        reader = ModelSlots(broker)
        trials = []

        def factory(invocation):
            trial_app, provider = build_app(reader)
            trials.append((trial_app, provider))
            return WorkflowEvalExecution(app=trial_app, workflow=_TwoChildWorkflow(trial_app))

        target = _target(
            app,
            _TwoChildWorkflow,
            factory=factory,
            instance_scope=WorkflowEvalInstanceScope.PER_TRIAL,
        )
        try:
            await app.start_model_slots()
            result = await run_workflow_eval_suite(target, _suite(FinalOutputContains("done")))
            assert result.status is EvalStatus.PASSED, result.cases[0].trials[0].error
            assert [request.model for request in trials[0][1].requests] == ["bound-model"] * 2
            assert reader._task is None
        finally:
            for trial_app, _ in trials:
                await trial_app.aclose()
            await app.aclose()

    asyncio.run(run())


def test_workflow_eval_retains_root_children_tools_usage_and_typed_output(tmp_path) -> None:
    app = _register_app(
        [
            [
                ModelStreamEvent.tool_call(
                    id="first-call",
                    name="echo",
                    arguments={"text": "first"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("first done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="second-call",
                    name="echo",
                    arguments={"text": "second"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("second done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    result = asyncio.run(
        run_workflow_eval_suite(
            _target(app, _TwoChildWorkflow),
            _suite(
                ChildSessionCompleted(min_count=2),
                ToolCalled("echo"),
                ToolsCalledInOrder(["echo", "echo"]),
                FinalOutputContains("second done"),
            ),
            retain_trajectory=True,
        )
    )

    trial = result.cases[0].trials[0]
    assert result.status is EvalStatus.PASSED
    assert trial.status is EvalStatus.PASSED
    assert trial.final_output == "second done"
    assert trial.structured_output == {"answer": "second done"}
    assert trial.trajectory is not None
    assert trial.trajectory.workflow_output is not None
    assert trial.trajectory.workflow_output.structured_output == {"answer": "second done"}
    assert trial.trajectory.transcript == (Message.text(MessageRole.USER, "run the workflow"),)
    assert trial.trajectory.workflow_output.input_message_count == 1
    assert all(child.session is not None for child in trial.trajectory.children)
    assert [
        child.session.agent_name for child in trial.trajectory.children if child.session is not None
    ] == [
        "first",
        "second",
    ]
    assert trial.usage_summary is not None
    assert trial.usage_summary["model_steps"] == 4
    assert trial.usage_summary["tool_calls"] == 2
    assert trial.events_count == sum(
        len(node.events) for node in (trial.trajectory, *trial.trajectory.children)
    )
    tampered = trial.trajectory.model_copy(update={"final_output": "tampered"})
    with pytest.raises(ValueError, match="bound evidence"):
        asyncio.run(evaluate_assertions(tampered, [FinalOutputContains("tampered")]))
    tampered_input = trial.trajectory.model_copy(update={"transcript": ()})
    with pytest.raises(ValueError, match="input count"):
        asyncio.run(evaluate_assertions(tampered_input, [FinalOutputContains("second done")]))
    result_path = tmp_path / "workflow-run.json"
    write_eval_run_json(result, result_path)
    loaded = load_eval_run(result_path)
    assert loaded.cases[0].trials[0].structured_output == {"answer": "second done"}
    assert "second done" in render_html_report(loaded)
    trajectory_path = tmp_path / "workflow-trajectory.json"
    write_trajectory_json(trial.trajectory, trajectory_path)
    loaded_trajectory = load_trajectory(trajectory_path)
    assert loaded_trajectory.workflow_output == trial.trajectory.workflow_output


def test_every_session_a_workflow_trial_creates_is_an_eval_trial() -> None:
    app = _register_app(
        [
            [
                ModelStreamEvent.text_delta(f"{name} done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
            for name in ("first", "second")
        ]
    )

    async def run():
        result = await run_workflow_eval_suite(
            _target(app, _TwoChildWorkflow), _suite(FinalOutputContains("second done"))
        )
        return result, (await app.session_store.list_sessions()).sessions

    result, sessions = asyncio.run(run())

    assert result.status is EvalStatus.PASSED
    # A workflow target can be the deployed application, so its trials must stay out
    # of the human-attention handoff and Cayu Cloud's measures like any other trial.
    assert len(sessions) >= 3
    assert all(is_eval_trial(session) and attention_withheld(session) for session in sessions)


def test_parallel_workflow_retains_complete_bounded_child_evidence() -> None:
    app = _register_app(
        [
            [
                ModelStreamEvent.text_delta(output),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
            for output in (
                "plan",
                "solution",
                "verified-a",
                "verified-b",
                "branched",
                "final answer",
            )
        ]
    )
    result = asyncio.run(
        run_workflow_eval_suite(
            _target(app, _ParallelEvidenceWorkflow),
            _suite(
                ChildSessionCompleted(min_count=6),
                FinalOutputContains("final answer"),
            ),
            retain_trajectory=True,
        )
    )

    trial = result.cases[0].trials[0]
    assert result.status is EvalStatus.PASSED
    assert trial.trajectory is not None
    assert trial.usage_summary is not None
    assert trial.usage_summary["model_steps"] == 6
    assert [
        child.session.agent_name for child in trial.trajectory.children if child.session is not None
    ] == [
        "planner",
        "solver",
        "verifier-a",
        "verifier-b",
        "branch",
        "adjudicator",
    ]


def test_workflow_eval_runs_through_portable_corpus_and_publishes_identity() -> None:
    app = _register_app(
        [
            [
                ModelStreamEvent.tool_call(
                    id=f"{agent}-call",
                    name="echo",
                    arguments={"text": agent},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
            if phase == "tool"
            else [
                ModelStreamEvent.text_delta(f"{agent} done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
            for agent in ("first", "second")
            for phase in ("tool", "output")
        ]
    )
    target = _target(app, _TwoChildWorkflow)
    result = asyncio.run(
        run_corpus_suite(
            target,
            _corpus(
                FinalOutputEqualsAssertionSpec(id="output", expected="second done"),
                ToolCalledAssertionSpec(id="tools", tool_name="echo", min_count=2),
                ProcessEventsInOrderAssertionSpec(
                    id="process",
                    events=(
                        "session_started",
                        "session_completed",
                        "session_started",
                        "session_completed",
                    ),
                ),
            ),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    assert result.run.status == "passed"
    assert result.run.cases[0].trials[0].code is EvalTrialDiagnosticCode.PASSED
    assert result.target.workflow == target.identity()
    assert result.target.external_process is None
    loaded = corpus_execution_result_from_json(corpus_execution_result_to_json(result))
    assert loaded.target.workflow == target.identity()
    assert "workflow-target" in render_corpus_execution_html(loaded)


def test_workflow_target_revision_change_makes_result_comparison_incompatible() -> None:
    app = _register_app()
    corpus = _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done"))
    baseline = asyncio.run(
        run_corpus_suite(
            _target(app, _NoChildWorkflow),
            corpus,
            "workflow-suite",
            max_concurrency=1,
        )
    )
    current = asyncio.run(
        run_corpus_suite(
            _target(
                app,
                _NoChildWorkflow,
                implementation_revision=_SECOND_REVISION,
            ),
            corpus,
            "workflow-suite",
            max_concurrency=1,
        )
    )

    comparison = compare_corpus_execution_results(baseline, current)
    assert comparison.compatibility.reasons == (
        CorpusComparisonReason.EXTERNAL_TARGET_REVISION_MISMATCH,
    )


def test_workflow_eval_runs_against_sqlite_session_store(tmp_path) -> None:
    async def run() -> None:
        store = SQLiteSessionStore(tmp_path / "workflow-eval.sqlite")
        app = _register_app(session_store=store)
        try:
            result = await run_workflow_eval_suite(
                _target(app, _NoChildWorkflow),
                _suite(FinalOutputContains("done")),
                retain_trajectory=True,
            )
        finally:
            await store.close()

        trial = result.cases[0].trials[0]
        assert result.status is EvalStatus.PASSED
        assert trial.trajectory is not None
        assert trial.trajectory.workflow_output is not None
        assert trial.trajectory.workflow_output.workflow_name == _NoChildWorkflow.spec.name

    asyncio.run(run())


def test_workflow_eval_runs_against_postgres_session_store(postgres_dsn) -> None:
    from tests.core.postgres_contention_support import drop_cayu_tables

    from cayu.storage.migrations import SchemaMode
    from cayu.storage.postgres import PostgresSessionStore

    async def run() -> None:
        await drop_cayu_tables(postgres_dsn)
        store = PostgresSessionStore(
            postgres_dsn,
            min_size=1,
            max_size=4,
            schema_mode=SchemaMode.CREATE,
        )
        app = _register_app(session_store=store)
        try:
            result = await run_workflow_eval_suite(
                _target(app, _NoChildWorkflow),
                _suite(FinalOutputContains("done")),
                retain_trajectory=True,
            )
        finally:
            await store.close()

        trial = result.cases[0].trials[0]
        assert result.status is EvalStatus.PASSED
        assert trial.trajectory is not None
        assert trial.trajectory.workflow_output is not None

    asyncio.run(run())


def test_workflow_eval_recovery_replays_completed_children_without_provider_dispatch() -> None:
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="first-call",
                    name="echo",
                    arguments={"text": "first"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("first done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
            [
                ModelStreamEvent.tool_call(
                    id="second-call",
                    name="echo",
                    arguments={"text": "second"},
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            [
                ModelStreamEvent.text_delta("second done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ]
    )
    app = _register_app(provider=provider)
    target = _target(app, _TwoChildWorkflow)
    compiled = compile_corpus_suite(
        _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="second done")),
        target,
        "workflow-suite",
    )
    checkpoints = []

    async def lose_acknowledgement(case_id, result, public_data) -> None:
        del case_id, public_data
        checkpoints.append(result)
        raise RuntimeError("simulated lost result acknowledgement")

    with pytest.raises(RuntimeError, match="lost result acknowledgement"):
        asyncio.run(
            _run_compiled_corpus_suite(
                target,
                compiled,
                max_concurrency=1,
                native_run_id="workflow-recovery-run",
                trial_completed=lose_acknowledgement,
            )
        )
    assert len(provider.requests) == 4
    assert checkpoints[0].trajectory is None
    assert checkpoints[0].final_output == ""
    assert checkpoints[0].structured_output is None

    resumed = asyncio.run(
        _run_compiled_corpus_suite(
            target,
            compiled,
            max_concurrency=1,
            native_run_id="workflow-recovery-run",
        )
    )

    assert resumed.run.status == "passed"
    assert len(provider.requests) == 4


def test_workflow_eval_recovery_after_completion_before_projection_reuses_children() -> None:
    class SimulatedProcessLoss(BaseException):
        pass

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.text_delta(output),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
            for output in ("first done", "second done")
        ]
    )
    app = _register_app(provider=provider)
    projection_attempts = 0

    def projector(evidence):
        nonlocal projection_attempts
        projection_attempts += 1
        if projection_attempts == 1:
            raise SimulatedProcessLoss
        return WorkflowEvalResult(final_output=evidence.completion_event.payload["answer"])

    target = _target(app, _TwoChildWorkflow, projector=projector)
    compiled = compile_corpus_suite(
        _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="second done")),
        target,
        "workflow-suite",
    )
    with pytest.raises(SimulatedProcessLoss):
        asyncio.run(
            _run_compiled_corpus_suite(
                target,
                compiled,
                max_concurrency=1,
                native_run_id="workflow-projector-crash",
            )
        )
    assert len(provider.requests) == 2

    resumed = asyncio.run(
        _run_compiled_corpus_suite(
            target,
            compiled,
            max_concurrency=1,
            native_run_id="workflow-projector-crash",
        )
    )

    assert resumed.run.status == "passed"
    assert projection_attempts == 2
    assert len(provider.requests) == 2


def test_workflow_eval_missing_completion_fails_closed_with_stable_diagnostic() -> None:
    app = _register_app()
    target = _target(
        app,
        _MissingCompletionWorkflow,
        projector=lambda evidence: pytest.fail("projector must not run without completion"),
    )
    result = asyncio.run(
        run_corpus_suite(
            target,
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert result.run.status == "error"
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_COMPLETION_MISSING
    assert trial.output.evidence_state == "unavailable"


def test_workflow_eval_duplicate_completion_fails_closed_with_stable_diagnostic() -> None:
    app = _register_app()
    result = asyncio.run(
        run_corpus_suite(
            _target(app, _DuplicateCompletionWorkflow),
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_COMPLETION_CONFLICT
    assert trial.output.evidence_state == "unavailable"


def test_workflow_execution_failure_is_distinct_from_target_construction_failure() -> None:
    app = _register_app()
    result = asyncio.run(
        run_corpus_suite(
            _target(app, _FailingWorkflow),
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_EXECUTION_FAILED
    assert "private workflow failure" not in trial.message


def test_workflow_eval_rejects_attempt_superseded_during_projection() -> None:
    app = _register_app()
    workflow = _NoChildWorkflow(app)

    async def superseding_projector(evidence):
        async for _event in workflow.run(evidence.workflow_run_id):
            pass
        return WorkflowEvalResult(final_output="stale")

    result = asyncio.run(
        run_corpus_suite(
            _target(
                app,
                _NoChildWorkflow,
                factory=lambda invocation: WorkflowEvalExecution(app=app, workflow=workflow),
                projector=superseding_projector,
            ),
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_ATTEMPT_SUPERSEDED
    assert trial.output.evidence_state == "unavailable"


def test_workflow_eval_projector_failure_has_distinct_diagnostic() -> None:
    app = _register_app()

    def fail_projector(evidence):
        del evidence
        raise RuntimeError("private projector failure")

    result = asyncio.run(
        run_corpus_suite(
            _target(app, _NoChildWorkflow, projector=fail_projector),
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_PROJECTOR_FAILED
    assert "private projector failure" not in trial.message


def test_workflow_eval_rejects_untyped_projector_output() -> None:
    app = _register_app()
    result = asyncio.run(
        run_workflow_eval_suite(
            _target(
                app,
                _NoChildWorkflow,
                projector=lambda evidence: {"final_output": "not typed"},
            ),
            _suite(FinalOutputContains("done")),
        )
    )

    trial = result.cases[0].trials[0]
    assert trial.status is EvalStatus.ERROR
    assert trial.error == "Workflow result projector returned an invalid result."


def test_workflow_eval_requires_quiescence_before_publishing_output() -> None:
    app = _register_app()

    async def close() -> None:
        raise RuntimeError("private close detail")

    target = _target(
        app,
        _NoChildWorkflow,
        factory=lambda invocation: WorkflowEvalExecution(
            app=app,
            workflow=_NoChildWorkflow(app),
            close=close,
        ),
    )
    result = asyncio.run(
        run_corpus_suite(
            target,
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_QUIESCENCE_FAILED
    assert trial.output.evidence_state == "unavailable"
    assert "private close detail" not in trial.message


def _run_with_post_quiescence_profile_inspection(
    monkeypatch: pytest.MonkeyPatch,
    inspect_after_close: Callable[[str, int], str],
    *,
    close_timeout_seconds: float = WORKFLOW_EVAL_DEFAULT_CLOSE_TIMEOUT_SECONDS,
):
    """Run one corpus and one direct trial; inspection is patched after target close."""

    closed = False
    post_close_calls = 0
    trial_post_close_calls = 0

    async def close() -> None:
        nonlocal closed
        closed = True

    def new_execution(invocation) -> WorkflowEvalExecution:
        nonlocal closed, trial_post_close_calls
        del invocation
        closed = False
        trial_post_close_calls = 0
        runtime_app = _register_app()
        original_inspect = runtime_app.inspect_run_execution_profile
        initial_fingerprint: str | None = None

        async def inspect(request: RunRequest) -> str:
            nonlocal post_close_calls, trial_post_close_calls, initial_fingerprint
            if not closed:
                initial_fingerprint = await original_inspect(request)
                return initial_fingerprint
            # These trials inject revalidation outcomes into an unchanged workflow.
            # Keep real profile construction outside the controlled close deadline.
            assert initial_fingerprint is not None
            post_close_calls += 1
            trial_post_close_calls += 1
            return inspect_after_close(initial_fingerprint, trial_post_close_calls)

        monkeypatch.setattr(runtime_app, "inspect_run_execution_profile", inspect)
        return WorkflowEvalExecution(
            app=runtime_app,
            workflow=_NoChildWorkflow(runtime_app),
            close=close,
        )

    def build_target() -> WorkflowEvalTarget:
        return _target(
            _register_app(),
            _NoChildWorkflow,
            factory=new_execution,
            close_timeout_seconds=close_timeout_seconds,
        )

    published = (
        asyncio.run(
            run_corpus_suite(
                build_target(),
                _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
                "workflow-suite",
                max_concurrency=1,
            )
        )
        .run.cases[0]
        .trials[0]
    )
    published_calls = post_close_calls
    direct = (
        asyncio.run(run_workflow_eval_suite(build_target(), _suite(FinalOutputContains("done"))))
        .cases[0]
        .trials[0]
    )
    return published, direct, published_calls


def _unsettled() -> WorkspaceMutationSettlementError:
    return WorkspaceMutationSettlementError("Workspace mutation settlement could not be proven.")


def test_workflow_eval_revalidates_profile_after_workspace_mutation_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def settle_after_retries(fingerprint: str, attempt: int) -> str:
        if attempt < 3:
            raise _unsettled()
        return fingerprint

    published, direct, post_close_calls = _run_with_post_quiescence_profile_inspection(
        monkeypatch, settle_after_retries
    )

    assert post_close_calls == 3
    assert published.code is EvalTrialDiagnosticCode.PASSED
    assert published.output.evidence_state == "complete"
    assert direct.status is EvalStatus.PASSED
    assert direct.error is None


def test_workflow_eval_reports_unsettled_profile_revalidation_distinctly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never_settles(fingerprint: str, attempt: int) -> str:
        del fingerprint, attempt
        raise WorkspaceMutationSettlementError("private settlement detail")

    # Inspection retries until the close budget runs out, so the budget must outlast
    # closing itself: 200 ms could be spent before the first retry on a loaded runner.
    published, direct, post_close_calls = _run_with_post_quiescence_profile_inspection(
        monkeypatch, never_settles, close_timeout_seconds=1.0
    )

    assert post_close_calls > 1
    assert published.code is EvalTrialDiagnosticCode.WORKFLOW_QUIESCENCE_FAILED
    assert published.output.evidence_state == "unavailable"
    assert direct.status is EvalStatus.ERROR
    assert direct.error is not None
    assert "workspace mutation settlement was not proven" in direct.error
    assert "changed during quiescence" not in direct.error
    assert "private settlement detail" not in direct.error


def test_workflow_eval_does_not_retry_other_profile_revalidation_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fails(fingerprint: str, attempt: int) -> str:
        del fingerprint, attempt
        raise RuntimeError("private inspection failure")

    published, direct, post_close_calls = _run_with_post_quiescence_profile_inspection(
        monkeypatch, fails
    )

    assert post_close_calls == 1
    assert published.code is EvalTrialDiagnosticCode.WORKFLOW_TARGET_FAILED
    assert direct.error == (
        "Workflow target execution profile could not be revalidated (RuntimeError)."
    )


@pytest.mark.parametrize("unsettled_first", [False, True])
def test_workflow_eval_rejects_profile_changed_during_quiescence(
    monkeypatch: pytest.MonkeyPatch,
    unsettled_first: bool,
) -> None:
    def changed(fingerprint: str, attempt: int) -> str:
        del fingerprint
        if unsettled_first and attempt == 1:
            raise _unsettled()
        return "sha256:" + "f" * 64

    published, direct, _ = _run_with_post_quiescence_profile_inspection(monkeypatch, changed)

    assert published.code is EvalTrialDiagnosticCode.WORKFLOW_TARGET_FAILED
    assert published.output.evidence_state == "unavailable"
    assert direct.status is EvalStatus.ERROR
    assert direct.error == "Workflow target execution profile changed during quiescence."


def test_workflow_eval_rejects_evidence_that_changes_during_quiescence() -> None:
    class LateChildWorkflow(WorkflowBase):
        spec = WorkflowSpec(name="late-child-workflow-eval")

        def __init__(self, app: CayuApp) -> None:
            super().__init__(app)
            self.release = asyncio.Event()
            self.child_task: asyncio.Task | None = None

        async def run_late_child(self, context) -> None:
            await self.release.wait()
            await step(
                context,
                agent="first",
                step_id="late-child",
                prompt="late child",
            )

        async def run(self, session_id: str):
            context = self.context(session_id)
            yield await context.start()
            self.child_task = asyncio.create_task(self.run_late_child(context))
            yield await context.completed({"answer": "done"})

        async def close(self) -> None:
            self.release.set()
            assert self.child_task is not None
            await self.child_task

    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.text_delta("late child done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        ]
    )
    app = _register_app(provider=provider)
    workflow = LateChildWorkflow(app)
    target = _target(
        app,
        LateChildWorkflow,
        factory=lambda invocation: WorkflowEvalExecution(
            app=app,
            workflow=workflow,
            close=workflow.close,
        ),
    )

    result = asyncio.run(
        run_corpus_suite(
            target,
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert len(provider.requests) == 1
    assert result.run.status == "error"
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_COMPLETION_CONFLICT
    assert trial.output.evidence_state == "unavailable"


def _assert_single_anchored_output(trial) -> None:
    anchor = trial.workflow_attempt
    retained = trial.retained_workflow_output
    assert anchor is not None and retained is not None
    assert trial.workflow_output_retention == "retained"
    assert retained.anchor == anchor
    assert retained.output.final_output == trial.final_output
    assert retained.output.structured_output == trial.structured_output
    assert anchor.final_output_sha256 == workflow_eval_output_sha256(trial.final_output)


@pytest.mark.parametrize("close_failure", ["raises", "times_out"])
def test_quiescence_failure_after_output_keeps_one_consistent_output(close_failure) -> None:
    async def run() -> None:
        app = _register_app()

        async def close() -> None:
            if close_failure == "raises":
                raise RuntimeError("private close detail")
            await asyncio.Event().wait()

        target = _target(
            app,
            _NoChildWorkflow,
            factory=lambda invocation: WorkflowEvalExecution(
                app=app,
                workflow=_NoChildWorkflow(app),
                close=close,
            ),
        ).model_copy(update={"close_timeout_seconds": 0.05})
        run = await run_workflow_eval_suite(target, _suite(FinalOutputContains("done")))

        trial = run.cases[0].trials[0]
        assert trial.status is EvalStatus.ERROR
        assert trial.error == (
            "Workflow target quiescence failed "
            f"({'RuntimeError' if close_failure == 'raises' else 'TimeoutError'})."
        )
        assert trial.score is None and not trial.evidence_complete
        assert all(assertion.outcome == "error" for assertion in trial.assertions)
        assert trial.final_output == "done"
        assert trial.structured_output == {"answer": "done"}
        _assert_single_anchored_output(trial)
        _assert_single_anchored_output(
            EvalRun.model_validate_json(run.model_dump_json()).cases[0].trials[0]
        )

    asyncio.run(run())


def test_profile_revalidation_failure_after_output_keeps_one_consistent_output(
    monkeypatch,
) -> None:
    async def run() -> None:
        app = _register_app()
        closed = False

        async def close() -> None:
            nonlocal closed
            closed = True

        def factory(invocation) -> WorkflowEvalExecution:
            # Only the per-trial runtime app changes, so the suite-level check passes.
            runtime_app = _register_app()
            inspect_profile = runtime_app.inspect_run_execution_profile

            async def changed_profile(request):
                if closed:
                    raise RuntimeError("private profile detail")
                return await inspect_profile(request)

            monkeypatch.setattr(runtime_app, "inspect_run_execution_profile", changed_profile)
            return WorkflowEvalExecution(
                app=runtime_app, workflow=_NoChildWorkflow(runtime_app), close=close
            )

        target = _target(
            app,
            _NoChildWorkflow,
            factory=factory,
            instance_scope=WorkflowEvalInstanceScope.PER_TRIAL,
        )
        run = await run_workflow_eval_suite(target, _suite(FinalOutputContains("done")))

        trial = run.cases[0].trials[0]
        assert closed
        assert trial.status is EvalStatus.ERROR
        assert trial.error == (
            "Workflow target execution profile could not be revalidated (RuntimeError)."
        )
        assert trial.score is None
        assert trial.final_output == "done"
        _assert_single_anchored_output(trial)

    asyncio.run(run())


def test_scored_workflow_trial_output_matches_its_anchor() -> None:
    app = _register_app()
    run = asyncio.run(
        run_workflow_eval_suite(_target(app, _NoChildWorkflow), _suite(FinalOutputContains("done")))
    )

    trial = run.cases[0].trials[0]
    assert trial.status is EvalStatus.PASSED and trial.score == 1.0
    assert trial.final_output == "done"
    _assert_single_anchored_output(trial)


def test_unanchored_workflow_error_has_no_output() -> None:
    app = _register_app()
    run = asyncio.run(
        run_workflow_eval_suite(
            _target(app, _NoChildWorkflow, projector=lambda evidence: "not a result"),
            _suite(FinalOutputContains("done")),
        )
    )

    trial = run.cases[0].trials[0]
    assert trial.status is EvalStatus.ERROR
    assert trial.final_output == "" and trial.structured_output is None
    assert trial.workflow_attempt is None and trial.retained_workflow_output is None


def test_workflow_eval_rejects_factory_runtime_profile_mismatch() -> None:
    class VersionedScriptedProvider(ScriptedModelProvider):
        def __init__(self, events, *, behavior_version: str) -> None:
            super().__init__(events)
            self.behavior_version = behavior_version

        @property
        def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
            return ExecutionProfileBehaviorIdentity(
                name="tests:workflow-eval-runtime-provider",
                behavior_version=self.behavior_version,
                implementation_version="1",
            )

    class ProfiledWorkflow(WorkflowBase):
        spec = WorkflowSpec(name="profiled-workflow-eval")

        async def run(self, session_id: str):
            context = self.context(session_id)
            yield await context.start()
            child = await step(
                context,
                agent="first",
                step_id="profiled-child",
                prompt="run",
            )
            yield await context.completed({"answer": child.text})

    declared_provider = VersionedScriptedProvider([], behavior_version="declared-v1")
    runtime_provider = VersionedScriptedProvider(
        [
            [
                ModelStreamEvent.text_delta("runtime-v2"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        ],
        behavior_version="runtime-v2",
    )
    declared_app = _register_app(provider=declared_provider)
    runtime_app = _register_app(provider=runtime_provider)
    assert declared_app.describe().fingerprint == runtime_app.describe().fingerprint
    target = _target(
        declared_app,
        ProfiledWorkflow,
        factory=lambda invocation: WorkflowEvalExecution(
            app=runtime_app,
            workflow=ProfiledWorkflow(runtime_app),
        ),
        instance_scope=WorkflowEvalInstanceScope.PER_TRIAL,
    )

    result = asyncio.run(
        run_corpus_suite(
            target,
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="runtime-v2")),
            "workflow-suite",
            max_concurrency=1,
        )
    )

    trial = result.run.cases[0].trials[0]
    assert runtime_provider.requests == []
    assert result.run.status == "error"
    assert trial.code is EvalTrialDiagnosticCode.WORKFLOW_TARGET_FAILED
    assert trial.output.evidence_state == "unavailable"


def test_workflow_eval_timeout_closes_owned_execution_before_returning() -> None:
    async def run() -> None:
        app = _register_app()
        started = asyncio.Event()
        closed = asyncio.Event()

        async def close() -> None:
            closed.set()

        target = _target(
            app,
            _BlockingWorkflow,
            factory=lambda invocation: WorkflowEvalExecution(
                app=app,
                workflow=_BlockingWorkflow(app, started=started),
                close=close,
            ),
        )
        result = await run_workflow_eval_suite(
            target,
            _suite(FinalOutputContains("unreachable")),
            # Allow construction/journaling to finish; the workflow then blocks forever.
            case_timeout_seconds=0.1,
        )

        trial = result.cases[0].trials[0]
        assert started.is_set()
        assert closed.is_set()
        assert trial.status is EvalStatus.ERROR
        assert "timed out" in (trial.error or "")
        assert trial.final_output == ""

    asyncio.run(run())


def test_cancelling_workflow_eval_closes_owned_execution() -> None:
    async def run() -> None:
        app = _register_app()
        started = asyncio.Event()
        closed = asyncio.Event()

        async def close() -> None:
            closed.set()

        target = _target(
            app,
            _BlockingWorkflow,
            factory=lambda invocation: WorkflowEvalExecution(
                app=app,
                workflow=_BlockingWorkflow(app, started=started),
                close=close,
            ),
        )
        task = asyncio.create_task(
            run_workflow_eval_suite(
                target,
                _suite(FinalOutputContains("unreachable")),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()

    asyncio.run(run())


def test_cancelling_result_projection_closes_owned_execution_without_output() -> None:
    async def run() -> None:
        app = _register_app()
        projection_started = asyncio.Event()
        closed = asyncio.Event()

        async def projector(evidence):
            del evidence
            projection_started.set()
            await asyncio.Event().wait()
            return WorkflowEvalResult(final_output="unreachable")

        async def close() -> None:
            closed.set()

        target = _target(
            app,
            _NoChildWorkflow,
            factory=lambda invocation: WorkflowEvalExecution(
                app=app,
                workflow=_NoChildWorkflow(app),
                close=close,
            ),
            projector=projector,
        )
        task = asyncio.create_task(
            run_workflow_eval_suite(
                target,
                _suite(FinalOutputContains("unreachable")),
            )
        )
        await asyncio.wait_for(projection_started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("explicit_concurrency", [None, 2])
def test_per_trial_factory_isolates_concurrent_workflow_instances_and_closes_them(
    explicit_concurrency,
) -> None:
    config = CayuConfig(evals=EvalConfig(max_concurrency=2))
    seed_app = _register_app(config=config)
    invocations = []
    closed: list[str] = []
    apps: list[CayuApp] = []
    state = {
        "active": 0,
        "max_active": 0,
        "overlap": asyncio.Event(),
    }

    def factory(invocation):
        invocations.append(invocation)
        app = _register_app(config=config)
        apps.append(app)

        async def close() -> None:
            closed.append(invocation.workflow_run_id)

        return WorkflowEvalExecution(
            app=app,
            workflow=_OverlappingWorkflow(
                app,
                case_id=invocation.case_id,
                state=state,
            ),
            close=close,
        )

    target = _target(
        seed_app,
        _OverlappingWorkflow,
        factory=factory,
        instance_scope=WorkflowEvalInstanceScope.PER_TRIAL,
    )
    suite = EvalSuite(
        id="workflow-suite",
        cases=[
            EvalCase(
                id=case_id,
                request=RunRequest(
                    agent_name="first",
                    messages=[Message.text(MessageRole.USER, case_id)],
                ),
                assertions=[FinalOutputContains(case_id)],
            )
            for case_id in ("first-case", "second-case")
        ],
    )
    result = asyncio.run(
        run_workflow_eval_suite(
            target,
            suite,
            max_concurrency=explicit_concurrency,
            retain_trajectory=True,
        )
    )

    assert result.status is EvalStatus.PASSED
    assert [case.case_id for case in result.cases] == ["first-case", "second-case"]
    assert state["max_active"] == 2
    assert len({id(app.session_store) for app in apps}) == 2
    assert len({invocation.workflow_run_id for invocation in invocations}) == 2
    assert sorted(closed) == sorted(invocation.workflow_run_id for invocation in invocations)
    assert all(len(invocation.messages) == 1 for invocation in invocations)
    for case in result.cases:
        trial = case.trials[0]
        assert trial.final_output == case.case_id
        assert trial.trajectory is not None
        assert trial.trajectory.transcript == (Message.text(MessageRole.USER, case.case_id),)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("background", [False, True])
def test_per_trial_script_ownership_covers_nonoverlapping_background_dispatch(shared, background):
    done = asyncio.Event()
    providers = []
    shared_provider = ScriptedModelProvider(
        [
            [ModelStreamEvent.text_delta("second-case"), ModelStreamEvent.completed()],
            [ModelStreamEvent.text_delta("first-case"), ModelStreamEvent.completed()],
        ],
        background=background,
    )

    class ScriptWorkflow(WorkflowBase):
        spec = WorkflowSpec(name="script-isolation")

        async def run(self, session_id):
            ctx = self.context(session_id)
            yield await ctx.start()
            if self.case_id == "first-case":
                await asyncio.wait_for(done.wait(), 15)
            try:
                output = await step(ctx, agent="first", step_id="answer", prompt=self.case_id)
                yield await ctx.completed({"answer": output.text})
            finally:
                if self.case_id == "second-case":
                    done.set()

    def factory(invocation):
        provider = (
            shared_provider
            if shared
            else ScriptedModelProvider(
                [ModelStreamEvent.text_delta(invocation.case_id), ModelStreamEvent.completed()],
                background=background,
            )
        )
        providers.append(provider)
        app = _register_app(provider=provider)
        workflow = ScriptWorkflow(app)
        workflow.case_id = invocation.case_id
        return WorkflowEvalExecution(app=app, workflow=workflow)

    target = _target(
        _register_app(provider=ScriptedModelProvider([], background=background)),
        ScriptWorkflow,
        factory=factory,
        instance_scope=WorkflowEvalInstanceScope.PER_TRIAL,
    )
    suite = EvalSuite(
        id="isolation",
        cases=[
            EvalCase(
                id=key,
                request=RunRequest(agent_name="first", messages=[Message.text("user", key)]),
                assertions=[FinalOutputContains(key)],
            )
            for key in ("first-case", "second-case")
        ],
    )
    result = asyncio.run(run_workflow_eval_suite(target, suite, max_concurrency=2))
    if shared:
        assert all(case.status is not EvalStatus.PASSED for case in result.cases)
        assert shared_provider.requests == []
        assert shared_provider.background_operation_ids == ()
    else:
        assert result.status is EvalStatus.PASSED
        assert all(len(provider.requests) == 1 for provider in providers)


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("cancel_first", [False, True])
@pytest.mark.parametrize("pause_in_factory", [False, True])
def test_independent_sequential_workflows_reserve_providers_before_setup(
    background, shared, cancel_first, pause_in_factory
):
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        constructed = []
        shared_provider = ScriptedModelProvider(
            [
                [ModelStreamEvent.text_delta(key), ModelStreamEvent.completed()]
                for key in ("a", "b")
            ],
            background=background,
        )

        class ScriptWorkflow(WorkflowBase):
            spec = WorkflowSpec(name="independent-isolation")

            async def run(self, session_id):
                ctx = self.context(session_id)
                yield await ctx.start()
                if self.case_id == "a" and not pause_in_factory:
                    entered.set()
                    await release.wait()
                output = await step(ctx, agent="first", step_id="answer", prompt=self.case_id)
                yield await ctx.completed({"answer": output.text})

        async def factory(invocation):
            provider = (
                shared_provider
                if shared
                else ScriptedModelProvider(
                    [ModelStreamEvent.text_delta(invocation.case_id), ModelStreamEvent.completed()],
                    background=background,
                )
            )
            app = _register_app(provider=provider)
            workflow = ScriptWorkflow(app)
            workflow.case_id = invocation.case_id
            constructed.append(provider)
            if invocation.case_id == "a" and pause_in_factory:
                entered.set()
                await release.wait()
            return WorkflowEvalExecution(app=app, workflow=workflow)

        target = _target(
            _register_app(
                provider=shared_provider
                if shared
                else ScriptedModelProvider([], background=background)
            ),
            ScriptWorkflow,
            factory=factory,
            instance_scope=WorkflowEvalInstanceScope.SHARED
            if shared
            else WorkflowEvalInstanceScope.PER_TRIAL,
        )

        async def evaluate(key):
            return await run_workflow_eval_suite(
                target,
                EvalSuite(
                    id=key,
                    cases=[
                        EvalCase(
                            id=key,
                            request=RunRequest(
                                agent_name="first", messages=[Message.text("user", key)]
                            ),
                            assertions=[FinalOutputContains(key)],
                        )
                    ],
                ),
                max_concurrency=1,
            )

        first = asyncio.create_task(evaluate("a"))
        try:
            await asyncio.wait_for(entered.wait(), 15)
            if not shared and pause_in_factory:
                # Exporting a just-created provider must not let another target
                # consume it while its creating factory has not returned yet.
                foreign = _target(_register_app(provider=constructed[0]), ScriptWorkflow)
                with pytest.raises(ValueError, match="Concurrent eval invocations"):
                    await run_workflow_eval_suite(
                        foreign, _suite(FinalOutputContains("a")), max_concurrency=1
                    )
                assert constructed[0].requests == []
                assert constructed[0]._active_eval_invocation is not None
            if shared:
                with pytest.raises(ValueError, match="Concurrent eval invocations"):
                    await evaluate("b")
                assert shared_provider.requests == []
                assert shared_provider.background_operation_ids == ()
                assert shared_provider._active_eval_invocation is not None
            else:
                second = await evaluate("b")
                assert second.status is EvalStatus.PASSED
            if cancel_first:
                first.cancel()
                assert first.cancelling() == 1
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(first, 15)
                assert first.cancelled()
                release.set()
                assert (await evaluate("a")).status is EvalStatus.PASSED
            else:
                release.set()
                assert (await asyncio.wait_for(first, 15)).status is EvalStatus.PASSED
            if shared:
                assert shared_provider._active_eval_invocation is None
                assert (await evaluate("b")).status is EvalStatus.PASSED
                assert len(shared_provider.requests) == 2
                assert shared_provider._active_eval_invocation is None
        finally:
            release.set()
            if not first.done():
                first.cancel()
            await asyncio.gather(first, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("dispatch_in_factory", [False, True])
def test_async_factory_cannot_import_an_undeclared_shared_positional_provider(
    background, dispatch_in_factory
):
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        provider = ScriptedModelProvider(
            [
                [ModelStreamEvent.text_delta(key), ModelStreamEvent.completed()]
                for key in ("a", "b")
            ],
            background=background,
        )

        class ScriptWorkflow(WorkflowBase):
            spec = WorkflowSpec(name="opaque-factory-isolation")

            async def run(self, session_id):
                ctx = self.context(session_id)
                yield await ctx.start()
                output = await step(ctx, agent="first", step_id="answer", prompt="answer")
                yield await ctx.completed({"answer": output.text})

        async def factory(invocation):
            app = _register_app(provider=provider)
            if invocation.case_id == "a":
                entered.set()
                await release.wait()
            if dispatch_in_factory:
                # Even an actual runtime dispatch before handoff must traverse
                # the ownership check, including background-operation start.
                async for _ in app.run(
                    RunRequest(
                        agent_name="first", messages=[Message.text("user", invocation.case_id)]
                    )
                ):
                    pass
            return WorkflowEvalExecution(app=app, workflow=ScriptWorkflow(app))

        target = _target(
            _register_app(provider=ScriptedModelProvider([], background=background)),
            ScriptWorkflow,
            factory=factory,
            instance_scope=WorkflowEvalInstanceScope.PER_TRIAL,
        )

        async def evaluate(key):
            return await run_workflow_eval_suite(
                target,
                EvalSuite(
                    id=key,
                    cases=[
                        EvalCase(
                            id=key,
                            request=RunRequest(
                                agent_name="first", messages=[Message.text("user", key)]
                            ),
                        )
                    ],
                ),
                max_concurrency=1,
            )

        first = asyncio.create_task(evaluate("a"))
        try:
            await asyncio.wait_for(entered.wait(), 15)
            second = await evaluate("b")
            assert second.status is EvalStatus.ERROR
            assert second.cases[0].trials[0].final_output == ""
            assert "case-owned or predeclared" in second.cases[0].trials[0].error
            assert provider.requests == []
            release.set()
            result = await asyncio.wait_for(first, 15)
            assert result.status is EvalStatus.ERROR
            assert "case-owned or predeclared" in result.cases[0].trials[0].error
            assert provider.requests == []
            assert provider.background_operation_ids == ()
            assert provider._active_eval_invocation is None
        finally:
            release.set()
            if not first.done():
                first.cancel()
            await asyncio.gather(first, return_exceptions=True)

    asyncio.run(exercise())


def test_shared_workflow_target_rejects_concurrent_execution() -> None:
    app = _register_app()
    with pytest.raises(ValueError, match="shared workflow target"):
        asyncio.run(
            run_workflow_eval_suite(
                _target(app, _NoChildWorkflow),
                _suite(FinalOutputContains("done")),
                max_concurrency=2,
            )
        )


def test_workflow_trial_session_identity_is_recovery_stable() -> None:
    arguments = {
        "target_revision": _REVISION,
        "run_id": "run",
        "suite_id": "suite",
        "case_id": "case",
        "trial_number": 1,
    }
    first = workflow_eval_trial_session_id(**arguments)
    assert first == workflow_eval_trial_session_id(**arguments)
    assert first != workflow_eval_trial_session_id(
        target_revision=_REVISION,
        run_id="run",
        suite_id="suite",
        case_id="case",
        trial_number=2,
    )


def test_workflow_target_identity_binds_application_context_and_omits_callbacks() -> None:
    app = _register_app()
    first = _target(app, _NoChildWorkflow, application_context={"tenant": "first"})
    second = _target(app, _NoChildWorkflow, application_context={"tenant": "second"})

    assert first.identity().revision != second.identity().revision
    dumped = first.model_dump(mode="python")
    assert "workflow_factory" not in dumped
    assert "result_projector" not in dumped
    assert "application_context" not in dumped


def test_cli_and_server_registry_preserve_workflow_target_authority() -> None:
    from cayu.cli.evals import _coerce_plan
    from cayu.server.evals_registry import explicit_eval_target_registry

    app = _register_app()
    target = _target(app, _NoChildWorkflow)
    plan = _coerce_plan(target)
    registry = explicit_eval_target_registry(target)
    registration = registry.registration(target.key)

    assert plan.workflow_target is target
    assert registration is not None
    assert type(registration.target) is WorkflowEvalTarget
    execution_target = registration.execution_target()
    assert type(execution_target) is WorkflowEvalTarget
    assert execution_target.identity() == target.identity()


def test_cli_project_eval_target_runs_workflow_without_a_custom_command(
    tmp_path,
    monkeypatch,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.cayu]\n"
        f'factory = "{__name__}:build_cli_app"\n'
        f'eval_target = "{__name__}:build_cli_workflow_eval_plan"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    assert main(["eval", "run", "--stagger-seconds", "30", "--output", "workflow-run.json"]) == 0

    loaded = load_eval_run(tmp_path / "workflow-run.json")
    assert loaded.metadata["cayu_launch_scheduling"]["stagger_seconds"] == 30
    assert len(loaded.metadata["cayu_launch_scheduling"]["admissions"]) == 1
    assert loaded.status is EvalStatus.PASSED
    assert loaded.cases[0].trials[0].final_output == "done"


def test_durable_server_worker_executes_registered_workflow_target(tmp_path) -> None:
    from cayu.evals.store import EvalRunInvocation, EvalRunRequest, EvalRunStatus
    from cayu.server import EvalsConfig
    from cayu.server.evals_registry import (
        explicit_eval_target_registry,
        target_for_eval_invocation,
    )
    from cayu.server.evals_worker import EvalRunCoordinator
    from cayu.storage.evals_sqlite import SQLiteEvalStore

    async def run() -> None:
        session_store = SQLiteSessionStore(tmp_path / "workflow-sessions.sqlite")
        eval_store = SQLiteEvalStore(tmp_path / "workflow-evals.sqlite")
        app = _register_app(session_store=session_store)
        target = _target(app, _NoChildWorkflow)
        corpus = _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="done"))
        registry = explicit_eval_target_registry(target)
        invocation = EvalRunInvocation()
        effective_target = target_for_eval_invocation(target, invocation)
        prepared = await registry.prepare_execution_profile(
            target.key,
            effective_target=effective_target,
        )
        invocation = invocation.model_copy(
            update={
                "execution_profile": prepared.binding,
                "execution_profile_snapshot": prepared.snapshot,
            },
            deep=True,
        )
        request = EvalRunRequest(
            run_id="workflow-server-run",
            idempotency_key="sha256:" + "3" * 64,
            corpus_revision=corpus.revision,
            target_key=target.key,
            suite_id=corpus.suites[0].id,
            suite_revision=corpus.suites[0].revision,
            max_concurrency=1,
            invocation=invocation,
        )
        coordinator = EvalRunCoordinator(
            EvalsConfig(
                target=target,
                store=eval_store,
                poll_interval_seconds=0.01,
                lease_seconds=5,
            )
        )
        try:
            await eval_store.save_corpus(corpus, redact_json=target.app.redact_json)
            await eval_store.admit_run(request, redact_json=target.app.redact_json)
            coordinator.start()
            deadline = asyncio.get_running_loop().time() + 5
            while asyncio.get_running_loop().time() < deadline:
                record = await eval_store.load_run(request.run_id)
                assert record is not None
                if record.status in {
                    EvalRunStatus.COMPLETED,
                    EvalRunStatus.FAILED,
                    EvalRunStatus.CANCELLED,
                }:
                    break
                await asyncio.sleep(0.01)
            assert record.status is EvalRunStatus.COMPLETED
            result = await eval_store.load_result(request.run_id)
            assert result is not None
            assert result.target.workflow == target.identity()
            assert result.run.status == "passed"
        finally:
            await coordinator.stop()
            await eval_store.close()
            await session_store.close()

    asyncio.run(run())


def test_workflow_command_outcomes_reach_portable_reports() -> None:
    from cayu.evals.operation_outcomes import HttpOperationOutcomeV1

    class ReportedOutcomeTool(_EchoTool):
        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            return ToolResult(
                content="expected probe",
                structured={
                    "exit_code": 1,
                    "timed_out": False,
                    "cancelled": False,
                    "operation_outcome": HttpOperationOutcomeV1(status_code=403).model_dump(),
                },
            )

    app = CayuApp(enable_logging=False)
    app.register_provider(
        ScriptedModelProvider(
            [
                response
                for agent in ("first", "second")
                for response in (
                    [
                        ModelStreamEvent.tool_call(
                            id="reused-call", name="echo", arguments={"text": agent}
                        ),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ],
                    [
                        ModelStreamEvent.text_delta(f"{agent} done"),
                        ModelStreamEvent.completed({"finish_reason": "stop"}),
                    ],
                )
            ]
        ),
        default=True,
    )
    for agent in ("first", "second"):
        app.register_agent(
            AgentSpec(name=agent, model="scripted-model"), tools=[ReportedOutcomeTool()]
        )
    result = asyncio.run(
        run_corpus_suite(
            _target(app, _TwoChildWorkflow),
            _corpus(FinalOutputEqualsAssertionSpec(id="output", expected="second done")),
            "workflow-suite",
        )
    )
    loaded = corpus_execution_result_from_json(corpus_execution_result_to_json(result))
    trial = loaded.run.cases[0].trials[0]
    assert trial.score == 1.0
    assert trial.operation_outcomes is not None
    counts = trial.operation_outcomes.counts
    assert counts.invocation_completed == 2
    assert counts.invocation_failed == 0
    assert counts.command_nonzero_exit == 2
    assert counts.http_error == 2
    assert len({row.session_id for row in trial.operation_outcomes.evidence}) == 2
    assert "2 nonzero exit" in render_corpus_execution_html(loaded)


def test_evaluator_factory_and_workflow_share_expiry_including_setup(monkeypatch):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    import cayu.deadlines as deadlines

    state = SimpleNamespace(wall=datetime(2026, 9, 5, tzinfo=UTC), mono=100.0)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return state.wall

    monkeypatch.setattr(deadlines, "datetime", Clock)
    monkeypatch.setattr(deadlines, "time", SimpleNamespace(monotonic=lambda: state.mono))
    observations = []

    class DeadlineWorkflow(WorkflowBase):
        spec = WorkflowSpec(name="deadline-eval")

        async def run(self, session_id):
            ctx = self.context(session_id)
            yield await ctx.start()
            boundary = await ctx.execution_deadline()
            observations.append((boundary.expires_at, await ctx.remaining_seconds()))
            # Reserve finalization using the shared Runtime boundary.
            assert await ctx.remaining_seconds() < 30
            yield await ctx.completed({"answer": "verified cached answer"})

    async def run():
        app = _register_app()

        def factory(invocation):
            boundary = deadlines.current_execution_deadline()
            observations.append((boundary.expires_at, boundary.remaining_seconds()))
            state.wall += timedelta(seconds=40)
            state.mono += 40
            return WorkflowEvalExecution(app=app, workflow=DeadlineWorkflow(app))

        result = await run_workflow_eval_suite(
            _target(app, DeadlineWorkflow, factory=factory),
            _suite(FinalOutputContains("verified cached answer")),
            case_timeout_seconds=60,
        )
        assert result.cases[0].trials[0].status is EvalStatus.PASSED
        assert observations[0][0] == observations[1][0]
        assert observations[0][1] == 60
        assert observations[1][1] == 20

    asyncio.run(run())
