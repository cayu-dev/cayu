"""A final model step cut off by its output token limit fails the run by default."""

from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime.loop_policies import (
    BeforeStopAction,
    BeforeStopContext,
    BeforeStopDecision,
    LoopPolicy,
)
from cayu.runtime.model_steps import ModelOutputLimitReached
from cayu.sessions import RunFailureCode
from cayu.sessions.outcomes import RunOutcome, failure_code_of, run_to_completion


def _cut(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "length"}),
    ]


def _run(steps: list[list[ModelStreamEvent]], *policies: LoopPolicy) -> RunOutcome:
    async def scenario() -> RunOutcome:
        app = CayuApp(loop_policies=policies)
        app.register_provider(ScriptedModelProvider(events=steps), default=True)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        return await run_to_completion(
            app,
            RunRequest(
                agent_name="assistant", session_id="s1", messages=[Message.text("user", "hi")]
            ),
        )

    return asyncio.run(scenario())


class _Accept(LoopPolicy):
    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        if context.classification.type == "length":
            return BeforeStopDecision.accept_truncated()
        return BeforeStopDecision.complete()


class _PlainComplete(LoopPolicy):
    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        return BeforeStopDecision.complete("nothing to add")


class _ContinueOnLength(LoopPolicy):
    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        if context.classification.type == "length":
            return BeforeStopDecision.continue_with(
                Message.text("user", "Continue exactly where you stopped.")
            )
        return BeforeStopDecision.complete()


def test_a_cut_off_answer_fails_with_the_output_limit_code() -> None:
    outcome = _run([_cut("half an ans")])

    assert outcome.status is SessionStatus.FAILED
    assert not outcome.ok
    assert outcome.failure_code == RunFailureCode.MODEL_OUTPUT_LIMIT
    assert outcome.finish_reason == "length"
    assert outcome.final_text == "half an ans"
    assert outcome.error is not None
    assert "output token limit" in outcome.error
    failed = [event for event in outcome.events if event.type == "session.failed"]
    assert failed[-1].payload["failure_code"] == "model_output_limit"
    assert failed[-1].payload["error_type"] == "ModelOutputLimitReached"


def test_a_normal_stop_reports_its_finish_reason() -> None:
    outcome = _run(
        [
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        ]
    )

    assert outcome.ok
    assert outcome.finish_reason == "stop"


def test_a_policy_can_accept_a_truncated_answer() -> None:
    outcome = _run([_cut("half")], _Accept())

    assert outcome.ok
    assert outcome.finish_reason == "length"
    assert outcome.final_text == "half"
    selected = [e for e in outcome.events if e.type == "custom.loop.before_stop.selected"]
    assert selected[-1].payload["action"] == "complete"


def test_a_plain_complete_decision_does_not_accept_a_truncated_answer() -> None:
    outcome = _run([_cut("half")], _PlainComplete())

    assert outcome.failure_code == RunFailureCode.MODEL_OUTPUT_LIMIT


def test_a_policy_can_continue_a_cut_off_answer() -> None:
    outcome = _run(
        [
            _cut("first half, "),
            [
                ModelStreamEvent.text_delta("second half"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ],
        ],
        _ContinueOnLength(),
    )

    assert outcome.ok
    assert outcome.finish_reason == "stop"
    assert outcome.final_text == "second half"


def test_accepting_an_output_limit_is_only_valid_on_complete() -> None:
    with pytest.raises(ValueError, match="accept an output limit"):
        BeforeStopDecision(action=BeforeStopAction.FAIL, reason="x", accept_output_limit=True)


def test_the_output_limit_code_is_found_in_causes() -> None:
    try:
        try:
            raise ModelOutputLimitReached("cut")
        except ModelOutputLimitReached as error:
            raise RuntimeError("step failed") from error
    except RuntimeError as wrapped:
        assert failure_code_of(wrapped) is RunFailureCode.MODEL_OUTPUT_LIMIT


def test_finish_reason_survives_a_model_call_that_never_completes() -> None:
    outcome = RunOutcome.from_events(
        [
            Event(type=EventType.MODEL_STARTED, session_id="s1", payload={}),
            Event(
                type=EventType.MODEL_COMPLETED,
                session_id="s1",
                payload={"completion": {"finish_reason": "tool_calls"}},
            ),
            Event(type=EventType.MODEL_STARTED, session_id="s1", payload={}),
        ]
    )

    assert outcome.finish_reason == "tool_calls"
