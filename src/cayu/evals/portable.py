"""One fresh, single-turn evaluation of an agent that submits its answer or returns it.

An agent that finishes with a tool gets a recording stand-in for that tool. An agent that
returns structured output runs with the same output specification production gives it.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import re
import secrets
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

from pydantic import SecretStr

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    RunRequest,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu._validation import copy_durable_json_value
from cayu.context import RequestFootprintConfig, StructuredOutputSpec
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import (
    AssertionEvidenceView,
    EvaluationEvidencePolicySpec,
    ScriptedModelProvider,
    Trajectory,
    project_assertion_evidence_view,
    trajectory_from_session,
)
from cayu.evals.promotion import _validate_caller_replay_phases
from cayu.human_attention_handoff import HumanAttentionHandoff
from cayu.providers import ModelProvider
from cayu.runtime import ToolCompletionPolicy
from cayu.runtime.application_lifecycle import (
    SupportsAsyncAclose,
    SupportsAsyncClose,
    close_on_failure,
)
from cayu.sessions import InMemorySessionStore, ModelTarget, SessionStatus
from cayu.sessions._run_identity import eval_trial_scope
from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tasks import InMemoryTaskStore
from cayu.tools import AllowAllToolPolicy, ApprovalFloorToolPolicy, ToolPolicyRouter

_OUTPUT_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class _Recorder(Tool):
    def __init__(self, original: Tool) -> None:
        if not original._publish_arguments:
            raise ValueError("Choose an answer tool whose arguments may be recorded.")
        super().__init__(
            ToolSpec(
                name=original.spec.name,
                description=original.description,
                input_schema=original.schema,
                effect=ToolEffect.NONE,
            )
        )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        # The trajectory already records the arguments. Avoid echoing them into the result.
        return ToolResult(content="Answer recorded.")


class _TrialApp(CayuApp):
    """Substitute the recorder before registration freezes tools and policy."""

    def __init__(
        self,
        agent: str,
        answer: str | None,
        scope: KnowledgeAccessScope | None,
        resources: tuple[SupportsAsyncClose | SupportsAsyncAclose, ...],
    ) -> None:
        # Automatic recall needs a keyed footprint. No trial shares a store or its key.
        super().__init__(
            owned_resources=resources,
            human_attention_handoff=HumanAttentionHandoff(None),
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            knowledge_store=InMemoryKnowledgeStore() if scope is not None else None,
            knowledge_access_scope=scope,
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="portable", fingerprint_key=SecretStr(secrets.token_hex(32))
            ),
        )

        if scope is not None:
            self.register_environment(
                Environment(
                    EnvironmentSpec(name="portable"),
                    knowledge_store=self.knowledge_store,
                    knowledge_access_scope=scope,
                ),
                default=True,
            )
        self._trial_agent = agent
        self._answer = answer

    def register_agent(self, spec: AgentSpec, **options: Any) -> AgentSpec:
        # A refresh can introduce external tools after the approval floor is fixed.
        if tuple(options.pop("mcp_toolsets", None) or ()):
            raise ValueError("Use a fixed set of tools for portable trials, without mcp_toolsets.")
        tools = list(options.pop("tools", None) or ())
        policy = options.pop("tool_policy", None)
        if spec.name == self._trial_agent:
            for index, tool in enumerate(tools):
                if tool.spec.name == self._answer:
                    tools[index] = _Recorder(tool)
                    if options.get("tool_effect_reconcilers") is not None:
                        reconcilers = dict(options["tool_effect_reconcilers"])
                        reconcilers.pop(self._answer, None)
                        options["tool_effect_reconcilers"] = reconcilers
            if self._answer is not None:
                policy = ToolPolicyRouter(
                    {self._answer: AllowAllToolPolicy()},
                    default=policy if policy is not None else AllowAllToolPolicy(),
                )
        external = {
            tool.spec.name: "External calls require approval during evaluation."
            for tool in tools
            if tool.spec.effect == ToolEffect.EXTERNAL
        }
        if external:
            policy = ApprovalFloorToolPolicy(external, inner=policy)
        return super().register_agent(spec, tools=tools, tool_policy=policy, **options)


@dataclass(frozen=True)
class PortableAdapter:
    """Bind an application's agent registration and provider factory to one portable trial.

    Registration receives a fresh app and the optional scripted provider override.
    Include immutable fixture revisions for any inputs the binding reads outside its module.

    Name the ``answer_tool`` the agent finishes with. For an agent that returns structured
    output, pass ``answer_tool=None`` and, as ``output``, the named specification its
    production run uses, so the trial exercises the same path.
    """

    agent_name: str
    answer_tool: str | None
    binding: Path
    register: Callable[[CayuApp, ModelProvider | None], None]
    provider_factory: Callable[[], ModelProvider]
    knowledge_scope: KnowledgeAccessScope | None = None
    fixture_revisions: tuple[str, ...] = ()
    output: StructuredOutputSpec | None = None

    def __post_init__(self) -> None:
        if (self.answer_tool is None) == (self.output is None):
            raise ValueError("Supply an answer tool or a structured output, not both.")
        if self.answer_tool is not None:
            ToolCompletionPolicy(tool_names=(self.answer_tool,))
        elif self.output is not None and not _OUTPUT_NAME.fullmatch(self.output.name or ""):
            raise ValueError(
                "Name the structured output with 1 to 64 letters, digits, underscores or hyphens."
            )

    async def _app(self, provider: ModelProvider | None) -> CayuApp:
        selected = provider if provider is not None else self.provider_factory()
        resources = ()
        if provider is None and any(
            inspect.iscoroutinefunction(getattr(selected, name, None))
            for name in ("close", "aclose")
        ):
            resources = (cast("SupportsAsyncClose | SupportsAsyncAclose", selected),)
        with close_on_failure(*resources):
            app = _TrialApp(self.agent_name, self.answer_tool, self.knowledge_scope, resources)
        try:
            app.register_provider(selected, default=True)
            self.register(app, provider)
            tools = app.get_agent(self.agent_name).tools
            if self.answer_tool is not None and (
                self.answer_tool not in tools
                or not isinstance(tools[self.answer_tool].tool, _Recorder)
            ):
                raise ValueError("Register the named answer tool on the selected agent.")
            return app
        except BaseException:
            await app.aclose()
            raise

    def _contract(self, app: CayuApp) -> dict[str, Any]:
        tools = app.get_agent(self.agent_name).tools
        recordable = sorted(name for name, tool in tools.items() if tool.publish_arguments)
        if self.output is not None:
            return {"tools": recordable, "output": self.output.model_dump(mode="json")}
        assert self.answer_tool is not None
        return {"tools": recordable, "schema": tools[self.answer_tool].schema}

    async def _probe(self) -> dict[str, Any]:
        app = await self._app(ScriptedModelProvider([]))
        try:
            return self._contract(app)
        finally:
            await app.aclose()

    @cached_property
    def _metadata(self) -> dict[str, Any]:
        """Inspect registration without a model call, including from inside an async trial."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._probe())
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self._probe())).result()

    def recordable_tools(self) -> frozenset[str]:
        """Names available for tool call assertions."""
        return frozenset(self._metadata["tools"])

    def output_contract(self) -> dict[str, Any]:
        """The structured output's name and JSON schema, as production's schema check reads them.

        The host puts one expected value into an output that already passed that check and runs
        the check again, so this adapter doesn't say which fields or values a case can use.
        """
        if self.output is None:
            raise ValueError("This adapter records an answer tool, not a structured output.")
        schema = copy_durable_json_value(self.output.json_schema, "json_schema")
        return {"name": self.output.name, "json_schema": schema}

    def adapter_revision(self) -> str:
        """Identify the binding independently of the agent implementation being evaluated."""
        contract = {
            "version": 1,
            "module": hashlib.sha256(self.binding.read_bytes()).hexdigest(),
            "agent": self.agent_name,
            "answer": self.answer_tool,
            **self._metadata,
            "fixtures": self.fixture_revisions,
            "knowledge": self.knowledge_scope.model_dump(mode="json")
            if self.knowledge_scope
            else None,
            "policy": EvaluationEvidencePolicySpec.standard().revision,
        }
        payload = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    async def run_portable_question(
        self,
        invocation: str,
        question: str,
        *,
        provider: ModelProvider | None = None,
        target: ModelTarget | None = None,
    ) -> tuple[CayuApp, Trajectory]:
        """Return the open app and its exact root trajectory. The caller closes the app."""
        if not invocation.strip() or not question.strip():
            raise ValueError("Supply a nonempty invocation and question.")
        app = await self._app(provider)
        try:
            if self._contract(app) != self._metadata:
                raise ValueError("The trial tools differ from the portable registration probe.")
            if target is None and provider is None:
                await app.start_model_slots()
            message = Message.text("user", question)
            request = RunRequest(
                agent_name=self.agent_name,
                session_id=invocation,
                messages=[message],
                target=target,
                structured_output=self.output,
                tool_completion=ToolCompletionPolicy(tool_names=(self.answer_tool,))
                if self.answer_tool is not None
                else None,
            )
            async with eval_trial_scope():
                async for _ in app.run(request):
                    pass
            trajectory = await trajectory_from_session(app, invocation)
            session = trajectory.session
            start = trajectory.initial_input_message_start_index
            if (
                session is None
                or session.id != invocation
                or session.status != SessionStatus.COMPLETED
                or trajectory.initial_input_message_count != 1
                or trajectory.input_redactions_applied
                or start is None
                or trajectory.transcript[start : start + 1] != (message,)
            ):
                raise RuntimeError("The portable question did not complete in one turn.")
            # Runtime reminders can also have the user role. Count caller interactions instead.
            _validate_caller_replay_phases(trajectory)
            return app, trajectory
        except BaseException:
            await app.aclose()
            raise

    @staticmethod
    def project_portable_evidence(app: CayuApp, trajectory: Trajectory) -> AssertionEvidenceView:
        """Detach the standard evidence while the trial app is still open."""
        return project_assertion_evidence_view(
            app, trajectory, evidence_policy=EvaluationEvidencePolicySpec.standard()
        )
