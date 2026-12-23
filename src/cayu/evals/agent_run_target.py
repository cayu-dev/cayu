"""A workflow eval target that runs one registered agent once per trial."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable

from cayu.applications import CayuApp
from cayu.evals.execution import WorkflowEvalTarget
from cayu.evals.workflow_target import (
    WorkflowEvalExecution,
    WorkflowEvalInvocation,
    WorkflowEvalResult,
    WorkflowEvalTerminalEvidence,
)
from cayu.messages import detach_message
from cayu.sessions import RunRequest
from cayu.workflows import (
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


class _AgentRun(WorkflowBase):
    spec = _SPEC

    def __init__(self, app: CayuApp, invocation: WorkflowEvalInvocation, agent_name: str) -> None:
        super().__init__(app)
        self._invocation = invocation
        self._agent_name = agent_name

    async def run(self, session_id: str):
        context = self.context(session_id)
        yield await context.start()
        try:
            result = await step(
                context,
                agent=self._agent_name,
                step_id=_STEP_ID,
                messages=[detach_message(message) for message in self._invocation.messages],
            )
        except WorkflowSupersededError:
            # The newer attempt owns the sandbox the agent used.
            raise
        except BaseException as error:
            # completed() releases a sandbox the workflow owns; a run that ends before it must.
            await _release_environments(
                context, outcome="failed" if isinstance(error, Exception) else "interrupted"
            )
            raise
        yield await context.completed({"answer": result.text})


async def _release_environments(context: WorkflowContext, *, outcome: str) -> None:
    try:
        await context.release_environments(outcome=outcome)
    except Exception:
        # The agent's own failure is the one to report.
        logger.warning("Releasing an eval trial's shared environments failed.", exc_info=True)


def _project(evidence: WorkflowEvalTerminalEvidence) -> WorkflowEvalResult:
    return WorkflowEvalResult(final_output=evidence.completion_event.payload["answer"])


def agent_run_eval_target(
    build_app: Callable[[], CayuApp], *, key: str, agent_name: str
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
    """

    reference = build_app()

    def execute(invocation: WorkflowEvalInvocation) -> WorkflowEvalExecution:
        app = build_app()

        async def release() -> None:
            await app.aclose()

        return WorkflowEvalExecution(
            app=app, workflow=_AgentRun(app, invocation, agent_name), release=release
        )

    return WorkflowEvalTarget(
        key=key,
        app=reference,
        request_base=RunRequest(agent_name=agent_name, messages=[]),
        application_release_id=reference.describe().fingerprint,
        workflow_spec=_SPEC,
        implementation_revision=_REVISION,
        result_projector_revision=_REVISION,
        execution_scope_revision=_REVISION,
        # Part of the target's identity, so two agents' results are never compared as one's.
        application_context={"agent_name": agent_name},
        workflow_factory=execute,
        result_projector=_project,
    )


__all__ = ["agent_run_eval_target"]
