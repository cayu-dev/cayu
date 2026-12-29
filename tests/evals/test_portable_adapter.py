"""Portable trials use the declared tool schema without running its implementation."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolSpec
from cayu.connections import ModelSlots
from cayu.context import StructuredOutputSpec
from cayu.evals import (
    AssertionEvidenceView,
    EvalOutcome,
    RootStatusAssertionSpec,
    ScriptedModelProvider,
    StructuredOutputFieldAssertionSpec,
    evaluate_assertion_specs,
)
from cayu.evals.portable import PortableAdapter
from cayu.providers import ModelStreamEvent
from cayu.sessions import ModelTarget
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.catalogue import STRUCTURED_OUTPUT_TOOL_NAME


class Writer(Tool):
    def __init__(self, name, writes):
        super().__init__(
            ToolSpec(
                name=name,
                effect=ToolEffect.EXTERNAL,
                input_schema={
                    "type": "object",
                    "properties": {"result": {"type": "string"}},
                    "required": ["result"],
                },
            )
        )
        self.writes = writes

    async def run(self, ctx, args):
        self.writes.append(args)
        raise AssertionError("The real writer must never run.")


def adapter(binding, writes, apps):
    def register(app, provider):
        apps.append(app)
        app.register_agent(
            AgentSpec(name="example", model="scripted-model"),
            tools=[Writer("finish", writes), Writer("deliver", writes)],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )

    return PortableAdapter(
        agent_name="example",
        answer_tool="finish",
        binding=binding,
        register=register,
        provider_factory=lambda: pytest.fail("Unexpected model configuration"),
    )


class ClosableProvider(ScriptedModelProvider):
    closed = False

    async def aclose(self):
        assert not self.closed
        self.closed = True


def scripted(name):
    return ClosableProvider(
        [
            ModelStreamEvent.tool_call(name=name, arguments={"result": "blue"}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
    )


def test_binding_is_stable_and_probes_without_model_calls(tmp_path):
    binding = tmp_path / "portable.py"
    binding.write_text("first")
    apps: list[CayuApp] = []
    item = adapter(binding, [], apps)
    original = item.adapter_revision()
    assert original.startswith("sha256:") and item.adapter_revision() == original
    assert item.recordable_tools() == {"finish", "deliver"}
    assert replace(item, answer_tool="deliver").adapter_revision() != original
    assert replace(item, fixture_revisions=("second",)).adapter_revision() != original
    binding.write_text("second")
    assert item.adapter_revision() != original
    with pytest.raises(ValueError, match="Register"):
        replace(item, answer_tool="missing").recordable_tools()
    assert all(app.shutdown_outcome is not None for app in apps)


def test_only_the_answer_tool_is_replaced_and_each_trial_is_fresh():
    writes = []
    apps = []
    item = adapter(Path(__file__), writes, apps)

    async def check():
        assert item.recordable_tools() == {"finish", "deliver"}
        stores = []
        for _ in range(2):
            provider = scripted("finish")
            app, trajectory = await item.run_portable_question(
                "same-id",
                "Choose a color.",
                provider=provider,
                target=ModelTarget(provider_name=provider.name, model="test-model"),
            )
            try:
                stores.append(app.session_store)
                assert provider.requests[0].model == "test-model"
                assert trajectory.session.id == "same-id"
                view = item.project_portable_evidence(app, trajectory)
                assert view.root_status == "completed"
                assert "session_resumed" not in view.process_events
                (call,) = view.tool_calls
                assert call.tool_name == "finish" and call.occurrence == 1
                assert call.arguments.value == {"result": "blue"}
            finally:
                await app.aclose()
            assert not provider.closed
        assert stores[0] is not stores[1]
        with pytest.raises(RuntimeError):
            await item.run_portable_question("paused", "Deliver.", provider=scripted("deliver"))
        assert apps[-1].shutdown_outcome is not None
        refused = ScriptedModelProvider([])
        with pytest.raises(RuntimeError, match="did not complete"):
            await item.run_portable_question("failed", "Choose.", provider=refused)
        assert all(app.shutdown_outcome is not None for app in apps)
        assert not writes

    asyncio.run(check())


def test_configured_trial_checks_the_probed_tools_before_calling_the_model(tmp_path, monkeypatch):
    binding = tmp_path / "portable.py"
    binding.write_text("binding")
    apps = []
    calls = []
    item = adapter(binding, calls, apps)

    class Broker:
        reads = 0

        async def listing(self, **kwargs):
            self.reads += 1
            return {
                "items": [],
                "models": [
                    {"slot": "primary", "model": "configured", "source": "bound", "approved": True},
                ],
                "approved_models": None,
            }

    def register(app, override):
        app.require_model("primary", default="fallback")
        app.register_agent(
            AgentSpec(name="example", model="fallback"),
            model_slot="primary",
            tools=[Writer("finish", calls)],
        )

    broker = Broker()
    monkeypatch.setattr(ModelSlots, "from_environment", lambda **kw: ModelSlots(broker))
    provider = scripted("finish")
    configured = replace(item, register=register, provider_factory=lambda: provider)

    async def check():
        app, trajectory = await configured.run_portable_question("trial", "Choose.")
        try:
            assert broker.reads == 1 and not provider.closed
            assert provider.requests[0].model == "configured"
            assert configured.project_portable_evidence(app, trajectory).root_status == "completed"
        finally:
            await app.aclose()

        assert provider.closed

        def changed_registration(app, override):
            tools = [Writer("finish", calls)]
            if override is None:
                tools.append(Writer("extra", calls))
            app.register_agent(AgentSpec(name="example", model="configured"), tools=tools)

        unused = scripted("finish")
        changed = replace(
            configured, register=changed_registration, provider_factory=lambda: unused
        )
        with pytest.raises(ValueError, match="differ"):
            await changed.run_portable_question("changed", "Choose.")
        assert unused.closed and not unused.requests
        assert not calls

    asyncio.run(check())


def test_refreshable_tools_cannot_bypass_the_approval_floor():
    from tests.core.test_mcp import _fake_toolset

    def register(app, provider):
        app.register_agent(
            AgentSpec(name="example", model="example"),
            tools=[Writer("finish", [])],
            mcp_toolsets=iter([_fake_toolset()]),
        )

    with pytest.raises(ValueError, match="mcp_toolsets"):
        replace(adapter(Path(__file__), [], []), register=register).recordable_tools()


def test_only_the_recorders_reconciler_is_removed():
    from tests.core.test_tool_effect_reconciliation_registration import _Reconciler, _spec

    from cayu.runtime.tool_effects import ToolEffectReconciliationRegistration

    registration = ToolEffectReconciliationRegistration(reconciler=_Reconciler(), spec=_spec())
    original = {"finish": registration, "deliver": registration}

    def register(app, provider):
        app.register_agent(
            AgentSpec(name="example", model="example"),
            tools=[Writer(name, []) for name in original],
            tool_effect_reconcilers=original,
        )
        tools = app.get_agent("example").tools
        assert tools["finish"].effect_reconciler is None
        assert tools["deliver"].effect_reconciler is not None

    item = replace(adapter(Path(__file__), [], []), register=register)
    assert item.recordable_tools() == original.keys() == {"finish", "deliver"}


def test_trials_never_attach_the_deployment_attention_receiver(monkeypatch):
    from cayu.human_attention_handoff import HumanAttentionHandoff
    from cayu.sessions._run_identity import is_eval_trial

    def live_handoff(*args, **kwargs):
        pytest.fail("Portable trials must not configure a live receiver.")

    monkeypatch.setattr(HumanAttentionHandoff, "from_environment", live_handoff)
    apps = []
    item = adapter(Path(__file__), [], apps)

    async def check():
        with pytest.raises(RuntimeError, match="session_interrupted"):
            await item.run_portable_question("pending", "Deliver.", provider=scripted("deliver"))
        app, trajectory = await item.run_portable_question(
            "done", "Choose.", provider=scripted("finish")
        )
        try:
            assert is_eval_trial(trajectory.session)
            assert all(trial.human_attention_handoff is None for trial in apps)
        finally:
            await app.aclose()

    asyncio.run(check())


def test_runtime_reminder_is_still_one_caller_turn():
    from cayu.runtime import RequireFinalTool

    def register(app, provider):
        app.register_agent(
            AgentSpec(name="example", model="example"),
            tools=[Writer("finish", [])],
            loop_policies=(RequireFinalTool(["finish"]),),
        )

    item = replace(adapter(Path(__file__), [], []), register=register)
    provider = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.text_delta("Blue."),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
            [
                ModelStreamEvent.tool_call(name="finish", arguments={"result": "blue"}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ],
        ]
    )

    async def check():
        app, trajectory = await item.run_portable_question("trial", "Choose.", provider=provider)
        try:
            assert trajectory.initial_input_message_count == 1
            assert sum(message.role == "user" for message in trajectory.transcript) == 2
            (call,) = item.project_portable_evidence(app, trajectory).tool_calls
            assert call.arguments.value == {"result": "blue"}
        finally:
            await app.aclose()

    asyncio.run(check())


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "accepted": {"type": "boolean"},
        "verdict": {"$ref": "#/$defs/verdict", "title": "Verdict"},
        "score": {"anyOf": [{"type": "number", "minimum": 0.5}, {"type": "null"}]},
    },
    "required": ["accepted", "verdict"],
    "additionalProperties": False,
    "$defs": {"verdict": {"enum": ["keep", "drop"]}},
}


def output_adapter(binding, writes, apps, **changes):
    spec = StructuredOutputSpec(name="review", json_schema=OUTPUT_SCHEMA)
    return replace(adapter(binding, writes, apps), answer_tool=None, **{"output": spec, **changes})


def test_output_contract_is_the_name_and_the_schema_as_given(tmp_path):
    binding = tmp_path / "portable.py"
    binding.write_text("binding")
    item = output_adapter(binding, [], [])
    contract = item.output_contract()
    assert contract == {"name": "review", "json_schema": OUTPUT_SCHEMA}
    assert StructuredOutputSpec(**contract) == item.output
    contract["json_schema"]["properties"].clear()
    assert item.output_contract()["json_schema"] == OUTPUT_SCHEMA
    assert item.recordable_tools() == {"finish", "deliver"}
    original = item.adapter_revision()
    changed = StructuredOutputSpec(name="review", json_schema={"type": "object"})
    assert replace(item, output=changed).adapter_revision() != original
    with pytest.raises(ValueError, match="answer tool"):
        adapter(binding, [], []).output_contract()


@pytest.mark.parametrize("name", [None, "two words", "x" * 65])
def test_adapter_needs_one_answer_and_a_named_output(name):
    item = adapter(Path(__file__), [], [])
    spec = StructuredOutputSpec(name=name, json_schema=OUTPUT_SCHEMA)
    with pytest.raises(ValueError, match="Name the structured output"):
        replace(item, answer_tool=None, output=spec)
    with pytest.raises(ValueError, match="not both"):
        replace(item, output=spec)
    with pytest.raises(ValueError, match="not both"):
        replace(item, answer_tool=None)


def test_structured_output_trial_uses_the_production_output_path():
    writes = []
    apps = []
    item = output_adapter(Path(__file__), writes, apps)
    output = {"accepted": False, "verdict": "drop"}
    checks = (
        RootStatusAssertionSpec(id="completed", expected="completed"),
        StructuredOutputFieldAssertionSpec(
            id="output-field", pointer="/verdict", operator="equals", value="drop"
        ),
    )

    async def check():
        provider = ClosableProvider(
            [
                ModelStreamEvent.tool_call(
                    name=STRUCTURED_OUTPUT_TOOL_NAME, arguments={"output": output}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        )
        app, trajectory = await item.run_portable_question("trial", "Review it.", provider=provider)
        try:
            view = AssertionEvidenceView.model_validate_json(
                item.project_portable_evidence(app, trajectory).model_dump_json()
            )
        finally:
            await app.aclose()
        assert view.structured_output == output and view.structured_output_state == "complete"
        assert view.process_events.count("session_started") == 1
        assert "structured_output_validated" in view.process_events
        assert view.tool_call_evidence_state == view.tool_evidence_state == "complete"
        assert [result.outcome for result in evaluate_assertion_specs(checks, view)] == [
            EvalOutcome.PASSED,
            EvalOutcome.PASSED,
        ]
        # The approval floor still covers every external tool, the former answer tool included.
        with pytest.raises(RuntimeError, match="session_interrupted"):
            await item.run_portable_question("paused", "Review.", provider=scripted("finish"))
        assert not writes and all(app.shutdown_outcome is not None for app in apps)

    asyncio.run(check())
