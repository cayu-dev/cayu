"""`agent_run_eval_target` runs one agent once per trial, in an application of its own."""

from __future__ import annotations

import asyncio

import pytest

from cayu import CayuApp, Message
from cayu.agents import AgentSpec
from cayu.evals import (
    EvalCase,
    EvalStatus,
    EvalSuite,
    FinalOutputMatches,
    ScriptedModelProvider,
    SessionCompleted,
    agent_run_eval_target,
    run_workflow_eval_suite,
)
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, RunRequest
from cayu.workflows import WorkflowContext


class _Echo(ScriptedModelProvider):
    def __init__(self, seen: list[str], *, fail: bool) -> None:
        def reply(request):
            text = request.messages[-1].content[0].text
            seen.append(text)
            if fail:
                raise RuntimeError("provider down")
            return [
                ModelStreamEvent.text_delta(f"echo {text}"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]

        super().__init__(response_factory=reply)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests.echo", behavior_version="1", implementation_version="1"
        )


def _factory(apps: list[CayuApp], seen: list[str], *, fail: bool = False):
    def build() -> CayuApp:
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(_Echo(seen, fail=fail), default=True)
        app.register_agent(AgentSpec(name="assistant", model="demo"))
        apps.append(app)
        return app

    return build


def _suite() -> EvalSuite:
    return EvalSuite(
        id="echo",
        cases=[
            EvalCase(
                id=text,
                request=RunRequest(agent_name="assistant", messages=[Message.text("user", text)]),
                assertions=[SessionCompleted(), FinalOutputMatches(f"echo {text}")],
            )
            for text in ("one", "two")
        ],
    )


def test_each_trial_asks_the_agent_once_in_a_new_application() -> None:
    apps: list[CayuApp] = []
    seen: list[str] = []
    target = agent_run_eval_target(_factory(apps, seen), key="echo", agent_name="assistant")

    run = asyncio.run(run_workflow_eval_suite(target, _suite(), trials=2, max_concurrency=2))

    assert run.status is EvalStatus.PASSED
    assert sorted(seen) == ["one", "one", "two", "two"]
    # The target's own application and one for each of the four trials.
    assert len({id(app) for app in apps}) == 5
    # Each trial's application is closed once it is scored; the target's stays the caller's.
    assert [app.lifecycle_state for app in apps] == ["open", *["closed"] * 4]


def test_an_agent_that_fails_fails_the_trial_without_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    apps: list[CayuApp] = []
    released: list[str] = []

    async def release_environments(self, *, outcome: str = "completed") -> None:
        released.append(outcome)

    monkeypatch.setattr(WorkflowContext, "release_environments", release_environments)
    target = agent_run_eval_target(
        _factory(apps, [], fail=True), key="echo", agent_name="assistant"
    )

    run = asyncio.run(run_workflow_eval_suite(target, _suite()))

    assert run.status is not EvalStatus.PASSED
    assert all(not trial.final_output for case in run.cases for trial in case.trials)
    # What the failed runs held is let go: the workflow's sandbox and each application.
    assert released == ["failed", "failed"]
    assert [app.lifecycle_state for app in apps] == ["open", "closed", "closed"]


def test_the_target_identity_is_the_same_in_every_build() -> None:
    first, second = (
        agent_run_eval_target(_factory([], []), key="echo", agent_name="assistant")
        for _ in range(2)
    )

    assert first.identity() == second.identity()
    assert first.application_release_id == second.application_release_id


def test_targets_for_two_agents_of_one_application_differ() -> None:
    def build() -> CayuApp:
        app = _factory([], [])()
        app.register_agent(AgentSpec(name="reviewer", model="demo"))
        return app

    first, second = (
        agent_run_eval_target(build, key="echo", agent_name=name)
        for name in ("assistant", "reviewer")
    )

    assert first.identity().revision != second.identity().revision


def test_a_target_needs_an_agent_name() -> None:
    with pytest.raises(ValueError):
        agent_run_eval_target(_factory([], []), key="echo", agent_name="")


def test_the_short_forms_identity_names_only_its_agent() -> None:
    target = agent_run_eval_target(_factory([], []), key="echo", agent_name="assistant")

    # The other options add to this, so saved results of the short form stay comparable.
    assert target.application_context == {"agent_name": "assistant"}
