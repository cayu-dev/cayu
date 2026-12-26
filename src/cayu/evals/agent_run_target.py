"""A workflow eval target that runs one registered agent once per trial."""

from __future__ import annotations

import hashlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from cayu.applications import CayuApp
from cayu.context.structured_output import StructuredOutputSpec, copy_structured_output_spec
from cayu.evals.execution import WorkflowEvalTarget
from cayu.evals.workflow_target import (
    WorkflowEvalExecution,
    WorkflowEvalFailure,
    WorkflowEvalFailureCode,
    WorkflowEvalInvocation,
    WorkflowEvalResult,
    WorkflowEvalTerminalEvidence,
)
from cayu.events import EventType
from cayu.failure_evidence import FailureEvidence
from cayu.messages import Message, detach_message
from cayu.runtime._execution_profile_continuation import _execution_profile_structured_output
from cayu.sessions import RunRequest
from cayu.sessions.outcomes import RunOutcome
from cayu.sessions.requests import copy_run_request
from cayu.workflows import (
    StepError,
    StepResult,
    StepRunOptions,
    WorkflowBase,
    WorkflowContext,
    WorkflowSpec,
    WorkflowSupersededError,
    step,
)

logger = logging.getLogger(__name__)

_SPEC = WorkflowSpec(name="cayu.agent-run-eval")
_STEP_ID = "agent"
# What this module does with a case. Change it when the workflow, the projection or what
# a trial starts from changes, so results from before and after are not compared as one.
_REVISION = "sha256:" + hashlib.sha256(b"cayu.agent-run-eval.v1").hexdigest()

# What a prepared request may set. The target settles the first three; the rest reach the
# agent's run through the workflow step.
_SETTLED_FIELDS = ("agent_name", "messages", "structured_output")
_STEP_FIELDS = (
    "execution_deadline",
    "target",
    "failover",
    "environment_name",
    "labels",
    "metadata",
    "max_steps",
    "limits",
    "budget_limits",
    "retry_policy",
    "thinking",
)
# How the runtime's error begins when it gives up on a refused answer. A run can also fail
# after a refusal for other reasons, such as a store or a context policy that broke while
# the repair was prepared, and then the answer is not what ended it.
_REFUSED_ANSWER_ERROR = "Structured output validation failed after "


# A trial's error names the exception's type and never quotes its message, so each way a run
# can end without an answer has a type of its own.
class StructuredAnswerInvalid(StepError):
    """The run's last answer did not match its structured output."""


class StructuredAnswerMissing(StepError):
    """The run completed and gave no structured answer."""


class StructuredAnswerNotAnObject(StepError):
    """The answer is valid but not a JSON object, which is all a workflow result holds."""


class AgentRunLimitReached(StepError):
    """A run or budget limit stopped the run before it answered."""


class AgentRunWaitingForPerson(StepError):
    """The run stopped for an approval or an answer from a person."""


class _AgentRun(WorkflowBase):
    spec = _SPEC

    def __init__(
        self,
        app: CayuApp,
        *,
        agent_name: str,
        messages: Sequence[Message],
        options: StepRunOptions | None,
        structured_output: StructuredOutputSpec | None,
    ) -> None:
        super().__init__(app)
        self._agent_name = agent_name
        self._messages = messages
        self._options = options
        self._structured_output = structured_output

    async def run(self, session_id: str):
        context = self.context(session_id)
        yield await context.start()
        try:
            result = await self._ask(context)
        except WorkflowSupersededError:
            # The newer attempt owns the sandbox the agent used.
            raise
        except BaseException as error:
            # completed() releases a sandbox the workflow owns; a run that ends before it must.
            await _release_environments(
                context, outcome="failed" if isinstance(error, Exception) else "interrupted"
            )
            raise
        completion: dict[str, Any] = {"answer": result.text}
        if self._structured_output is not None:
            completion["output"] = result.output
        yield await context.completed(completion)

    async def _ask(self, context: WorkflowContext) -> StepResult:
        try:
            result = await step(
                context,
                agent=self._agent_name,
                step_id=_STEP_ID,
                messages=[detach_message(message) for message in self._messages],
                structured_output=self._structured_output,
                run_options=self._options,
            )
        except StepError as error:
            if self._options is None and self._structured_output is None:
                raise
            failure = error
        else:
            if self._structured_output is None or type(result.output) is dict:
                return result
            missing = result.output is None
            kind = StructuredAnswerMissing if missing else StructuredAnswerNotAnObject
            raise kind(
                kind.__doc__ or "",
                step_id=_STEP_ID,
                session_id=result.session_id,
                evidence=FailureEvidence(classification="failure", session_id=result.session_id),
                workflow_attempt_id=context.attempt_id,
            )
        # Raised here, with no exception being handled, so the evidence shows one failure.
        raise await _named_failure(context, failure)


async def _named_failure(context: WorkflowContext, error: StepError) -> StepError:
    """The type that says why the run has no answer, or ``error`` when it failed otherwise."""

    if error.session_id is None:
        return error
    try:
        events = await context.app.session_store.load_events(error.session_id)
        outcome = RunOutcome.from_events(events, session_id=error.session_id)
    except Exception:
        # The agent's own failure is the one to report.
        return error
    kind: type[StepError] | None = None
    if outcome.limit_reached is not None:
        kind = AgentRunLimitReached
    elif outcome.interruption is not None:
        if outcome.interruption.kind in ("tool_approval", "user_input", "delegated_action"):
            kind = AgentRunWaitingForPerson
    elif (outcome.error or "").startswith(_REFUSED_ANSWER_ERROR):
        # A retry or a model call after the refusal is a repair, which then is what failed.
        last = next(
            (
                event.type
                for event in reversed(events)
                if event.type
                in (
                    EventType.MODEL_STARTED,
                    EventType.STRUCTURED_OUTPUT_RETRY,
                    EventType.STRUCTURED_OUTPUT_FAILED,
                )
            ),
            None,
        )
        if last == EventType.STRUCTURED_OUTPUT_FAILED:
            kind = StructuredAnswerInvalid
    if kind is None:
        return error
    return kind(
        error.message,
        step_id=error.step_id,
        session_id=error.session_id,
        evidence=error.evidence,
        workflow_attempt_id=error.workflow_attempt_id,
    )


def _step_options(request: RunRequest) -> StepRunOptions:
    # Only what the caller set: the rest keeps the application's run defaults.
    return StepRunOptions(
        **{
            name: getattr(request, name)
            for name in _STEP_FIELDS
            if name in request.model_fields_set
        }
    )


async def _release_environments(context: WorkflowContext, *, outcome: str) -> None:
    try:
        await context.release_environments(outcome=outcome)
    except Exception:
        # The agent's own failure is the one to report.
        logger.warning("Releasing an eval trial's shared environments failed.", exc_info=True)


def _project(evidence: WorkflowEvalTerminalEvidence) -> WorkflowEvalResult:
    payload = evidence.completion_event.payload
    return WorkflowEvalResult(
        final_output=payload["answer"], structured_output=payload.get("output")
    )


def _refused(message: str) -> WorkflowEvalFailure:
    return WorkflowEvalFailure(WorkflowEvalFailureCode.TARGET_FAILED, message)


async def _prepared_request(
    build_request: Callable[[WorkflowEvalInvocation], RunRequest | Awaitable[RunRequest]],
    invocation: WorkflowEvalInvocation,
    *,
    agent_name: str,
    structured_output: StructuredOutputSpec | None,
) -> tuple[RunRequest, StepRunOptions]:
    """One trial's own copy of what ``build_request`` returns, refused if it can't be honored."""

    try:
        built = build_request(invocation)
        if inspect.isawaitable(built):
            built = await built
    except Exception as exc:
        raise _refused(f"build_request failed ({type(exc).__name__}).") from exc
    if type(built) is not RunRequest:
        raise _refused("build_request must return a RunRequest.")
    try:
        request = copy_run_request(built)
        options = _step_options(request)
    except (TypeError, ValueError) as exc:
        raise _refused(
            f"build_request returned an invalid request ({type(exc).__name__})."
        ) from exc
    if request.agent_name != agent_name:
        raise _refused("build_request returned a request for another agent than the target's.")
    kept = (*_SETTLED_FIELDS, *_STEP_FIELDS)
    extra = [
        name
        for name, field in RunRequest.model_fields.items()
        if name not in kept
        and getattr(request, name) != field.get_default(call_default_factory=True)
    ]
    if extra:
        raise _refused(
            f"build_request set {', '.join(extra)}, which this target cannot pass to a trial's run."
        )
    if (
        structured_output is not None
        and request.structured_output is not None
        # As the target's identity sees them: Python alone takes a schema's true and 1 as equal.
        and _execution_profile_structured_output(request.structured_output)
        != _execution_profile_structured_output(structured_output)
    ):
        raise _refused("build_request returned a structured_output other than the target's.")
    return request, options


def agent_run_eval_target(
    build_app: Callable[[], CayuApp],
    *,
    key: str,
    agent_name: str,
    structured_output: StructuredOutputSpec | None = None,
    build_request: Callable[[WorkflowEvalInvocation], RunRequest | Awaitable[RunRequest]]
    | None = None,
    implementation_revision: str | None = None,
) -> WorkflowEvalTarget:
    """The workflow target for an eval whose cases each run one agent once.

    Use it for ``EvalPlan(workflow_target=...)`` when a host scorer decides the cases,
    which an evaluator can do only for a workflow target: the workflow's record says
    whether the agent finished apart from how the case's checks went. Each trial sends the
    case's messages to ``agent_name`` in a new application, and the agent's final text is
    the output the checks read. A run that fails, or stops to wait for a person, fails the
    trial's workflow, so an agent whose answer needs approval needs a workflow of its own.

    ``build_app`` is called once here, for the application whose manifest and execution
    profile identify the target, and once per trial. It must return a new application each
    time, equal in behavior and holding stores of its own. A trial's application is
    closed once the trial's evidence has been read; the first one stays the caller's.

    ``structured_output`` asks each run for that answer. The result then carries the
    validated answer, a JSON object, as its ``structured_output``, and the final text stays
    the output. A run that ends without a valid answer fails the trial's workflow, and the
    trial's error names why.

    ``build_request`` prepares a trial: it gets the case's id, messages and trial number,
    never its assertions, and returns the ``RunRequest`` to run, or an awaitable of it. The
    request replaces the case's messages and may set limits, labels, metadata and the other
    options a workflow step takes, and ``structured_output`` when the target sets none or
    the same one. The trial is refused when the request names another agent, or sets what
    the target decides (a session, parent, task or budget id) or a step cannot carry (such
    as a tool ceiling). An exception it raises fails that trial only. Return the same
    request for the same invocation: a worker that takes over a trial calls it again.

    ``implementation_revision`` is a ``sha256:`` revision of the eval's own code, from
    ``source_files_revision``. It is part of the target's identity, and required with
    ``build_request``, whose changes the application's manifest cannot show.
    """

    structured_output = copy_structured_output_spec(structured_output)
    if build_request is not None:
        if not callable(build_request):
            raise TypeError("build_request must be callable.")
        if implementation_revision is None:
            raise ValueError(
                "build_request requires implementation_revision, so that results from before "
                "and after a change to it are not compared as one."
            )
    reference = build_app()

    def start(
        messages: Sequence[Message],
        options: StepRunOptions | None,
        spec: StructuredOutputSpec | None,
    ) -> WorkflowEvalExecution:
        app = build_app()

        async def release() -> None:
            await app.aclose()

        return WorkflowEvalExecution(
            app=app,
            workflow=_AgentRun(
                app,
                agent_name=agent_name,
                messages=messages,
                options=options,
                structured_output=spec,
            ),
            release=release,
        )

    async def prepare(invocation: WorkflowEvalInvocation) -> WorkflowEvalExecution:
        assert build_request is not None
        # Before the application is built, so a refused request leaves none to close.
        request, options = await _prepared_request(
            build_request,
            invocation,
            agent_name=agent_name,
            structured_output=structured_output,
        )
        return start(request.messages, options, structured_output or request.structured_output)

    def execute(
        invocation: WorkflowEvalInvocation,
    ) -> WorkflowEvalExecution | Awaitable[WorkflowEvalExecution]:
        if build_request is None:
            return start(invocation.messages, None, structured_output)
        return prepare(invocation)

    context: dict[str, Any] = {"agent_name": agent_name}
    if build_request is not None:
        context["build_request"] = True
    if structured_output is not None:
        context["structured_output"] = _execution_profile_structured_output(structured_output)

    return WorkflowEvalTarget(
        key=key,
        app=reference,
        request_base=RunRequest(agent_name=agent_name, messages=[]),
        application_release_id=reference.describe().fingerprint,
        workflow_spec=_SPEC,
        implementation_revision=(
            _REVISION if implementation_revision is None else implementation_revision
        ),
        result_projector_revision=_REVISION,
        execution_scope_revision=_REVISION,
        # Part of the target's identity, so two agents' results are never compared as one's.
        application_context=context,
        workflow_factory=execute,
        result_projector=_project,
    )


__all__ = ["agent_run_eval_target"]
