"""The four readers of a provider's error event, each asked how often it sent the request."""

from __future__ import annotations

import asyncio

from tests.core.test_compaction_provider_rejection import AssistantProvider, _run
from tests.core.test_provider_completion_verifiers import (
    CountingProvider,
    Judge,
    _answer,
    _completion,
    _contract,
    _execution,
    _proposal,
    _target,
)
from tests.core.test_provider_completion_verifiers import _app as _verifying_app

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.context.base import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelRequest
from cayu.providers.base import ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tools.base import Tool, ToolResult, ToolSpec
from cayu.tools.inference import AuxiliaryInferencePolicy, InferenceLimits
from cayu.verification.provider_completion_verifiers import (
    ProviderCompletionVerifierDispatchError,
)

_SWITCHES = {"connection": "retry_on_connection_error", "timeout": "retry_on_timeout"}


def switched(kind: str, enabled: bool) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=2,
        # Read as unknown, the failure would be repeated where it is switched off, and
        # not where it is on.
        max_unknown_attempts=1 if enabled else 2,
        initial_delay_s=0.0,
        jitter_s=0.0,
        **{_SWITCHES[kind]: enabled},
    )


async def _model_step(event, policy) -> int:
    provider = CountingProvider([event], _completion("done"))
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    async for _ in app.run(
        RunRequest(
            agent_name="assistant", retry_policy=policy, messages=[Message.text("user", "Go.")]
        )
    ):
        pass
    return provider.calls


async def _auxiliary(event, policy) -> int:
    limits = InferenceLimits(max_input_tokens=10, max_output_tokens=10, timeout_seconds=30)

    class Summarize(Tool):
        spec = ToolSpec(
            name="summarize",
            description="Ask the model.",
            input_schema={"type": "object", "properties": {}},
            auxiliary_inference=AuxiliaryInferencePolicy(limits=limits, purposes=("tool.summary",)),
        )

        async def run(self, ctx, args):
            try:
                await ctx.inference.invoke(
                    ModelRequest(model="fake-model", messages=[Message.text("user", "Sum up.")]),
                    purpose="tool.summary",
                    limits=limits,
                )
            except Exception:
                return ToolResult(content="No answer.", is_error=True)
            return ToolResult(content="Done.")

    class Provider(ScriptedModelProvider):
        nested = 0

        async def stream(self, request):
            if request.options.get("fake", {}).get("max_output_tokens") == 10:
                self.nested += 1
                for item in [event] if self.nested == 1 else _completion("summary"):
                    yield item
                return
            async for item in super().stream(request):
                yield item

    provider = Provider(
        [
            [
                ModelStreamEvent.tool_call(name="summarize", arguments={}, id="call"),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
            _completion("done"),
        ],
        name="fake",
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[Summarize()])
    async for _ in app.run(
        RunRequest(
            agent_name="assistant", retry_policy=policy, messages=[Message.text("user", "Go.")]
        )
    ):
        pass
    return provider.nested


async def _verifier(event, policy) -> int:
    store = InMemoryTaskStore()
    proposal_id = await _proposal(store, _contract("kinds"), "kinds")
    provider = CountingProvider([event], _completion(_answer()))
    app = _verifying_app(store, provider, Judge(_target(retry_policy=policy)))
    try:
        await app.verify_completion_proposal(_execution(proposal_id))
    except ProviderCompletionVerifierDispatchError:
        assert provider.calls == 1
    return provider.calls


async def _compaction(event, policy) -> int:
    provider = CountingProvider([event], _completion("summary"))
    app = CayuApp(enable_logging=False)
    app.register_provider(AssistantProvider(), default=True)
    app.register_provider(provider)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        context_policy=CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(provider=provider, model="summary-model", retry_policy=policy),
            max_user_turns=1,
            compact_after_messages=2,
        ),
    )
    await asyncio.to_thread(_run, app, "compaction")
    return provider.calls


READERS = [_model_step, _auxiliary, _verifier, _compaction]
