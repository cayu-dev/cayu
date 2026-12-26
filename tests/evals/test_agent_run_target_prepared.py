"""`agent_run_eval_target` with structured answers and requests prepared for each trial."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

import cayu.evals.agent_run_target as agent_run_target
from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    RunRequest,
    Tool,
    ToolContext,
    ToolResult,
    ToolSpec,
    workflows,
)
from cayu.budgets import RunLimits
from cayu.configuration import CayuConfig, RunDefaults
from cayu.context import ContextPolicy, ContextRequest, StructuredOutputSpec
from cayu.evals import (
    EvalAssertion,
    EvalAssertionResult,
    EvalCase,
    EvalOutcome,
    EvalRun,
    EvalStatus,
    EvalSuite,
    EvalTrialResult,
    ScriptedModelProvider,
    agent_run_eval_target,
    run_workflow_eval_suite,
    scripted_structured_output,
)
from cayu.evals.execution import WorkflowEvalTarget
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, Session, SessionQuery
from cayu.tools import AlwaysRequireApprovalToolPolicy, ToolCapabilityCeiling

AGENT = "analyst"
REVISION = "sha256:" + "a" * 64
VERDICT = StructuredOutputSpec(
    name="verdict",
    json_schema={
        "type": "object",
        "properties": {"kind": {"type": "string"}},
        "required": ["kind"],
        "additionalProperties": False,
    },
    max_retries=1,
)
ANY_ANSWER = StructuredOutputSpec(name="any", json_schema={}, max_retries=0)
TEXT = (
    ModelStreamEvent.text_delta("plain text"),
    ModelStreamEvent.completed({"finish_reason": "stop"}),
)
CALL_TOOL = (
    ModelStreamEvent.tool_call(name="lookup", arguments={}),
    ModelStreamEvent.completed(
        {"finish_reason": "tool_calls", "usage": {"input_tokens": 1, "output_tokens": 50}}
    ),
)


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=f"tests.prepared.{name}", behavior_version="1", implementation_version="1"
    )


CUT_OFF = (
    ModelStreamEvent.text_delta("cut o"),
    ModelStreamEvent.completed({"finish_reason": "length"}),
)
REFUSED_AND_COSTLY = (
    ModelStreamEvent.text_delta("plain text"),
    ModelStreamEvent.completed(
        {"finish_reason": "stop", "usage": {"input_tokens": 1, "output_tokens": 50}}
    ),
)


class _Lookup(Tool):
    def __init__(self) -> None:
        super().__init__(
            ToolSpec(
                name="lookup",
                description="Look it up.",
                input_schema={"type": "object"},
                max_terminal_payload_bytes=1024,
                execution_profile_identity=_identity("lookup"),
            )
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx, args
        return ToolResult(content="found")


class _Provider(ScriptedModelProvider):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("provider")


class _BreaksOnRepair(ContextPolicy):
    """Fails to build the model's context once the run holds a refused answer."""

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return _identity("breaks-on-repair")

    async def build(self, request: ContextRequest) -> list[Message]:
        if len(request.messages) > 1:
            raise RuntimeError("context policy broke")
        return list(request.messages)


def _store_that_loses_repairs() -> InMemorySessionStore:
    """A store that fails to keep the message that asks for a repair."""

    store = InMemorySessionStore()
    append = store.append_transcript_messages_and_transform_checkpoint

    async def fail_on_repair(session_id: str, messages: Any, *args: Any, **options: Any) -> Any:
        stored = await store.load_transcript(session_id)
        if messages[0].role == "user" and any(item.role == "assistant" for item in stored):
            raise RuntimeError("store broke")
        return await append(session_id, messages, *args, **options)

    # On the instance: the runtime refuses a subclass that overrides a store's lifecycle writes.
    store.append_transcript_messages_and_transform_checkpoint = fail_on_repair  # type: ignore[method-assign]
    return store


class _Apps:
    """Builds the trials' applications and keeps them, so a test can read their sessions."""

    def __init__(
        self,
        reply: Callable[[Any], Any] | None = None,
        *,
        approval: bool = False,
        config: CayuConfig | None = None,
        store: Callable[[], InMemorySessionStore] = InMemorySessionStore,
        context_policy: ContextPolicy | None = None,
    ) -> None:
        self.store = store
        self.context_policy = context_policy
        self.reply = reply or (lambda request: scripted_structured_output({"kind": "usage"}))
        self.approval = approval
        self.config = config
        self.built: list[CayuApp] = []
        self.prompts: list[str] = []

    def __call__(self) -> CayuApp:
        def respond(request: Any) -> Any:
            self.prompts.append(getattr(request.messages[-1].content[0], "text", ""))
            return self.reply(request)

        app = CayuApp(session_store=self.store(), enable_logging=False, config=self.config)
        app.register_provider(_Provider(response_factory=respond), default=True)
        app.register_agent(
            AgentSpec(name=AGENT, model="demo"),
            tools=[_Lookup()],
            context_policy=self.context_policy,
            tool_policy=AlwaysRequireApprovalToolPolicy(tools={"lookup"})
            if self.approval
            else None,
        )
        self.built.append(app)
        return app

    def agent_sessions(self) -> list[Session]:
        async def read() -> list[Session]:
            found = []
            for app in self.built[1:]:
                sessions = await app.session_store.list_sessions(SessionQuery())
                found += [session for session in sessions.sessions if session.agent_name == AGENT]
            return found

        return asyncio.run(read())


class _Check(EvalAssertion):
    """Passes whatever the run did, unless given a condition."""

    def __init__(self, condition: Callable[[Any], bool] = lambda context: True) -> None:
        self.condition = condition

    async def evaluate(self, context: Any) -> EvalAssertionResult:
        held = self.condition(context)
        return EvalAssertionResult(
            name=self.name,
            outcome=EvalOutcome.PASSED if held else EvalOutcome.FAILED,
            score=float(held),
        )


def _case(case_id: str = "one", check: EvalAssertion | None = None) -> EvalCase:
    return EvalCase(
        id=case_id,
        request=RunRequest(agent_name=AGENT, messages=[Message.text("user", f"case {case_id}")]),
        assertions=[check or _Check()],
    )


def _run(target: WorkflowEvalTarget, *cases: EvalCase, **options: Any) -> EvalRun:
    suite = EvalSuite(id="prepared", cases=list(cases) or [_case()])
    return asyncio.run(run_workflow_eval_suite(target, suite, **options))


def _trial(target: WorkflowEvalTarget, **options: Any) -> EvalTrialResult:
    return _run(target, **options).cases[0].trials[0]


def _target(apps: _Apps, **options: Any) -> WorkflowEvalTarget:
    if "build_request" in options:
        options.setdefault("implementation_revision", REVISION)
    return agent_run_eval_target(apps, key="prepared", agent_name=AGENT, **options)


def _request(text: str = "prepared", **options: Any) -> RunRequest:
    options.setdefault("agent_name", AGENT)
    return RunRequest(messages=[Message.text("user", text)], **options)


def test_a_scorer_reads_the_fields_of_the_structured_answer() -> None:
    check = _Check(lambda context: context.structured_output["kind"] == "usage")

    run = _run(_target(_Apps(), structured_output=VERDICT), _case(check=check))

    assert run.status is EvalStatus.PASSED
    trial = run.cases[0].trials[0]
    assert trial.structured_output == {"kind": "usage"}
    assert trial.final_output == ""


def test_an_answer_repaired_within_its_retries_counts() -> None:
    answers = iter([{"wrong": 1}, {"kind": "usage"}])
    apps = _Apps(lambda request: scripted_structured_output(next(answers)))

    trial = _trial(_target(apps, structured_output=VERDICT))

    assert trial.status is EvalStatus.PASSED
    assert trial.structured_output == {"kind": "usage"}


@pytest.mark.parametrize("awaitable", [False, True])
def test_a_function_prepares_each_trials_request(awaitable: bool) -> None:
    seen = []

    def build(invocation: Any) -> Any:
        seen.append((invocation.case_id, invocation.trial_number))
        request = _request(
            f"facts for {invocation.messages[0].content[0].text}",
            labels={"case": invocation.case_id},
            metadata={"trial": invocation.trial_number},
            structured_output=VERDICT,
        )

        async def later() -> RunRequest:
            await asyncio.sleep(0)
            return request

        return later() if awaitable else request

    apps = _Apps()
    run = _run(_target(apps, build_request=build), _case("one"), _case("two"), trials=2)

    assert run.status is EvalStatus.PASSED
    assert sorted(seen) == [("one", 1), ("one", 2), ("two", 1), ("two", 2)]
    assert sorted(apps.prompts) == ["facts for case one"] * 2 + ["facts for case two"] * 2
    sessions = apps.agent_sessions()
    assert sorted(session.labels["case"] for session in sessions) == ["one", "one", "two", "two"]
    assert sorted(session.metadata["trial"] for session in sessions) == [1, 1, 2, 2]


def test_trials_at_the_same_time_share_nothing_of_one_returned_request() -> None:
    shared = _request(labels={"case": "one"}, metadata={"nested": {"n": 1}})
    apps = _Apps(lambda request: TEXT)

    async def build(invocation: Any) -> RunRequest:
        await asyncio.sleep(0)
        return shared

    run = _run(_target(apps, build_request=build), trials=3, max_concurrency=3)

    assert run.status is EvalStatus.PASSED
    sessions = apps.agent_sessions()
    assert len({session.id for session in sessions}) == 3
    assert shared.session_id is None
    assert shared.labels == {"case": "one"}
    assert shared.metadata == {"nested": {"n": 1}}


def test_a_request_keeps_the_applications_run_defaults_it_does_not_override() -> None:
    config = CayuConfig(run=RunDefaults(limits=RunLimits(max_output_tokens=10)))
    apps = _Apps(lambda request: CALL_TOOL, config=config)

    trial = _trial(_target(apps, build_request=lambda invocation: _request()))
    assert trial.failure_evidence is not None
    assert trial.failure_evidence.exception_types == ("AgentRunLimitReached",)

    replies = iter([CALL_TOOL, TEXT])
    apps = _Apps(lambda request: next(replies), config=config)
    raised = _request(limits=RunLimits(max_output_tokens=1000))
    assert _trial(_target(apps, build_request=lambda _: raised)).status is EvalStatus.PASSED


def _provider_down(request: Any) -> Any:
    raise RuntimeError("provider down")


def _repair_fails() -> Callable[[Any], Any]:
    replies = iter([lambda: scripted_structured_output({"wrong": 1}), lambda: _provider_down(None)])
    return lambda request: next(replies)()


@pytest.mark.parametrize(
    ("reply", "spec", "options", "approval", "reason"),
    [
        pytest.param(
            lambda request: scripted_structured_output({"wrong": 1}),
            VERDICT,
            {},
            False,
            "StructuredAnswerInvalid",
            id="invalid-after-its-retries",
        ),
        pytest.param(
            lambda request: TEXT, VERDICT, {}, False, "StructuredAnswerInvalid", id="text-only"
        ),
        pytest.param(
            lambda request: scripted_structured_output({"wrong": 1}),
            VERDICT,
            {"max_steps": 1},
            False,
            "StructuredAnswerInvalid",
            id="no-step-left-to-repair",
        ),
        pytest.param(
            lambda request: scripted_structured_output(None),
            ANY_ANSWER,
            {},
            False,
            "StructuredAnswerMissing",
            id="null-answer",
        ),
        pytest.param(
            lambda request: scripted_structured_output(["usage"]),
            ANY_ANSWER,
            {},
            False,
            "StructuredAnswerNotAnObject",
            id="answer-is-a-list",
        ),
        pytest.param(
            lambda request: CALL_TOOL,
            VERDICT,
            {"limits": RunLimits(max_output_tokens=10)},
            False,
            "AgentRunLimitReached",
            id="token-limit",
        ),
        pytest.param(
            lambda request: CALL_TOOL,
            VERDICT,
            {"max_steps": 1},
            False,
            "AgentRunLimitReached",
            id="step-limit",
        ),
        pytest.param(
            lambda request: CALL_TOOL,
            VERDICT,
            {},
            True,
            "AgentRunWaitingForPerson",
            id="approval",
        ),
        pytest.param(
            lambda request: CUT_OFF,
            VERDICT,
            {},
            False,
            "StructuredAnswerInvalid",
            id="cut-off-by-the-output-limit",
        ),
        pytest.param(
            lambda request: REFUSED_AND_COSTLY,
            VERDICT,
            {"limits": RunLimits(max_output_tokens=10)},
            False,
            "AgentRunLimitReached",
            id="limit-before-the-repair",
        ),
        pytest.param(_provider_down, VERDICT, {}, False, "StepError", id="provider-failure"),
        pytest.param(None, VERDICT, {}, False, "StepError", id="provider-failure-while-repairing"),
    ],
)
def test_a_run_without_a_valid_answer_names_why_and_never_passes(
    reply: Any, spec: StructuredOutputSpec, options: dict, approval: bool, reason: str
) -> None:
    apps = _Apps(reply or _repair_fails(), approval=approval)
    target = _target(
        apps,
        structured_output=spec,
        build_request=lambda invocation: _request(**options),
    )

    trial = _trial(target)

    assert trial.status is EvalStatus.ERROR
    assert trial.execution_status == "failed"
    assert trial.score is None
    assert not trial.has_structured_output
    assert f'"exception_type":"{reason}"' in (trial.error or "")
    assert trial.failure_evidence is not None
    assert trial.failure_evidence.exception_types[0] == reason
    assert trial.failure_evidence.session_id == apps.agent_sessions()[0].id
    assert not trial.failure_evidence.secondary_failures
    assert [app.lifecycle_state for app in apps.built] == ["open", "closed"]


@pytest.mark.parametrize(
    "broken", [{"context_policy": _BreaksOnRepair()}, {"store": _store_that_loses_repairs}]
)
def test_a_failure_while_preparing_a_repair_is_not_blamed_on_the_answer(broken: dict) -> None:
    apps = _Apps(lambda request: TEXT, **broken)

    trial = _trial(_target(apps, structured_output=VERDICT))

    # The answer was refused once, and the run broke before the model could repair it.
    assert len(apps.prompts) == 1
    assert trial.failure_evidence is not None
    assert trial.failure_evidence.exception_types[0] == "StepError"


def test_a_run_that_completes_without_an_answer_never_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def step_without_a_spec(*args: Any, structured_output: Any, **options: Any) -> Any:
        return workflows.step(*args, **options)

    # The runtime completes a structured run only with a validated answer, so the child here
    # runs without the spec: it completes with plain text and records no answer.
    monkeypatch.setattr(agent_run_target, "step", step_without_a_spec)
    apps = _Apps(lambda request: TEXT)

    trial = _trial(_target(apps, structured_output=VERDICT))

    assert apps.agent_sessions()[0].status == "completed"
    assert trial.status is EvalStatus.ERROR
    assert trial.failure_evidence is not None
    assert trial.failure_evidence.exception_types == ("StructuredAnswerMissing",)


def test_specs_that_only_python_calls_equal_are_refused() -> None:
    def spec(value: Any) -> StructuredOutputSpec:
        return StructuredOutputSpec(json_schema={"properties": {"x": {"const": value}}})

    assert spec(True) == spec(1)
    request = _request(structured_output=spec(1))

    trial = _trial(_target(_Apps(), structured_output=spec(True), build_request=lambda _: request))

    assert "structured_output other than the target's" in (trial.error or "")


def test_the_short_form_reports_a_stopped_run_as_a_failed_step() -> None:
    trial = _trial(_target(_Apps(lambda request: CALL_TOOL, approval=True)))

    assert trial.failure_evidence is not None
    assert trial.failure_evidence.exception_types == ("StepError",)


@pytest.mark.parametrize(
    ("built", "message"),
    [
        (_request(agent_name="other"), "for another agent"),
        (_request(session_id="mine"), "session_id, which this target cannot pass"),
        (_request(causal_budget_id="mine", task_id="t"), "causal_budget_id, task_id, which"),
        (_request(tool_capability_ceiling=ToolCapabilityCeiling()), "tool_capability_ceiling"),
        (_request(title="Mine"), "title, which this target cannot pass"),
        (_request(structured_output=ANY_ANSWER), "structured_output other than the target's"),
        (None, "must return a RunRequest"),
        (_request().model_copy(update={"max_steps": 0}), "invalid request"),
    ],
)
def test_a_request_the_target_cannot_honor_is_refused(built: Any, message: str) -> None:
    apps = _Apps()

    trial = _trial(_target(apps, structured_output=VERDICT, build_request=lambda _: built))

    assert trial.status is EvalStatus.ERROR
    assert message in (trial.error or "")
    # Refused before the trial's application is built.
    assert len(apps.built) == 1


def test_the_same_structured_output_on_target_and_request_is_accepted() -> None:
    same = _request(structured_output=VERDICT.model_copy(deep=True))

    trial = _trial(_target(_Apps(), structured_output=VERDICT, build_request=lambda _: same))

    assert trial.status is EvalStatus.PASSED


def test_an_error_in_the_function_fails_its_trial_and_not_the_suite() -> None:
    def build(invocation: Any) -> RunRequest:
        if invocation.case_id == "one":
            raise KeyError("a private question")
        return _request(structured_output=VERDICT)

    run = _run(_target(_Apps(), build_request=build), _case("one"), _case("two"))

    failed, passed = (case.trials[0] for case in run.cases)
    assert failed.status is EvalStatus.ERROR
    assert failed.error == "build_request failed (KeyError)."
    assert passed.status is EvalStatus.PASSED


def test_what_changes_a_trial_changes_the_targets_identity() -> None:
    def revision(**options: Any) -> str:
        return _target(_Apps(), **options).identity().revision

    build = {"build_request": lambda invocation: _request()}
    revisions = [
        revision(),
        revision(structured_output=VERDICT),
        revision(structured_output=ANY_ANSWER),
        revision(implementation_revision=REVISION),
        revision(**build),
        revision(**build, implementation_revision="sha256:" + "b" * 64),
    ]

    assert len(set(revisions)) == len(revisions)
    assert revision(structured_output=VERDICT) == revisions[1]


def test_options_are_checked_before_an_application_is_built() -> None:
    apps = _Apps()

    with pytest.raises(ValueError, match="requires implementation_revision"):
        agent_run_eval_target(
            apps, key="prepared", agent_name=AGENT, build_request=lambda _: _request()
        )
    with pytest.raises(TypeError, match="must be callable"):
        _target(apps, build_request=_request())
    with pytest.raises(TypeError, match="StructuredOutputSpec"):
        _target(apps, structured_output={"type": "object"})

    assert apps.built == []
