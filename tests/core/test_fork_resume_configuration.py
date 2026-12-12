"""A fork resumes with the loop settings its source was admitted with."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_session_fork_overlays import (
    FAKE_PRICES,
    HOST_AGENT,
    SUBJECT,
    PostJournal,
    ScriptedProvider,
    _calls,
    _completed,
    _controller_server,
    _drain,
    _host_app,
    _http,
    _overlay,
)

from cayu import Message, ResumeRequest, RunRequest
from cayu.budgets import BudgetLimit
from cayu.budgets.run_limits import RunLimits
from cayu.context.structured_output import StructuredOutputSpec
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime.execution_profiles import ExecutionProfileRunSettingsMismatch
from cayu.runtime.tool_completion import ToolCompletionPolicy
from cayu.sessions import ForkSessionRequest
from cayu.sessions.records import SessionStatus
from cayu.tools import ToolEffect
from cayu.tools.catalogue import STRUCTURED_OUTPUT_TOOL_NAME

__all__ = ["conformance_postgres_dsn", "session_store_case"]

_ANSWER = StructuredOutputSpec(
    name="answer",
    json_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
)
# Each is a loop setting a caller may set on one run and an ordinary resume
# inherits from the session's own record.
SOURCE_SETTINGS: dict[str, dict[str, Any]] = {
    "max_steps": {"max_steps": 4},
    "limits": {"limits": RunLimits(max_tool_calls=3)},
    "retry_policy": {"retry_policy": RetryPolicy(max_attempts=2)},
    "structured_output": {"structured_output": _ANSWER},
}


def _turns(setting: str, count: int) -> list[list]:
    # A structured run ends when the model calls the result tool.
    if setting == "structured_output":
        return [
            _calls(STRUCTURED_OUTPUT_TOOL_NAME, {"output": {"text": f"turn {n}"}}, f"call-{n}")
            for n in range(count)
        ]
    return [_completed(f"turn {n}") for n in range(count)]


def _in_store(case, scenario):
    async def run():
        store = await _open_store(case)
        try:
            return await scenario(store)
        finally:
            await _close_store(store)

    return asyncio.run(run())


def _go(session_id: str) -> ResumeRequest:
    return ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")])


async def _source(app, settings: dict[str, Any]) -> None:
    await _drain(
        app.run(
            RunRequest(
                session_id="trunk",
                agent_name=HOST_AGENT,
                messages=[Message.text("user", "Close September.")],
                **settings,
            )
        )
    )


def _controller_fork(session_id: str, source: str = "trunk") -> ForkSessionRequest:
    return ForkSessionRequest(
        source_session_id=source, session_id=session_id, overlay=_overlay(tools=())
    )


@pytest.mark.parametrize("setting", sorted(SOURCE_SETTINGS))
def test_a_controller_fork_resumes_over_http_with_its_sources_loop_settings(
    session_store_case, setting: str
) -> None:
    async def scenario(store):
        provider = ScriptedProvider(_turns(setting, 6))
        app, _journal = _host_app(store, provider)
        await _source(app, SOURCE_SETTINGS[setting])
        await _drain(app.fork_controller_access(SUBJECT).fork(_controller_fork("compass-child")))
        response = await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/resume",
            # Like a controller, send only the fields it sets.
            json=_go("compass-child").model_dump(mode="json", exclude_unset=True),
        )
        child = await store.load("compass-child")
        # The source itself still resumes with what it was started with.
        await _drain(app.resume(_go("trunk")))
        return response, child, await store.load("trunk")

    response, child, source = _in_store(session_store_case, scenario)
    assert response.status_code == 200, response.text
    assert child is not None and child.status is SessionStatus.COMPLETED
    assert source is not None and source.status is SessionStatus.COMPLETED


@pytest.mark.parametrize("setting", sorted(SOURCE_SETTINGS))
def test_a_host_fork_resumes_with_its_sources_loop_settings(
    session_store_case, setting: str
) -> None:
    async def scenario(store):
        provider = ScriptedProvider(_turns(setting, 4))
        app, _journal = _host_app(store, provider, enroll=False)
        await _source(app, SOURCE_SETTINGS[setting])
        await _drain(
            app.fork_session(ForkSessionRequest(source_session_id="trunk", session_id="branch"))
        )
        await _drain(app.resume(_go("branch")))
        return await store.load("branch")

    branch = _in_store(session_store_case, scenario)
    assert branch is not None and branch.status is SessionStatus.COMPLETED


def test_forks_of_forks_and_replayed_forks_keep_the_sources_settings(session_store_case) -> None:
    async def scenario(store):
        provider = ScriptedProvider(_turns("max_steps", 6))
        app, _journal = _host_app(store, provider)
        await _source(app, {"max_steps": 4})
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_controller_fork("compass-child")))
        # The same request again replays the existing fork.
        replayed = await _drain(controller.fork(_controller_fork("compass-child")))
        await _drain(controller.fork(_controller_fork("compass-grandchild", "compass-child")))
        for source, name in (("trunk", "branch"), ("branch", "twig")):
            await _drain(
                app.fork_session(ForkSessionRequest(source_session_id=source, session_id=name))
            )
        server = _controller_server(app)
        responses = [
            await _http(
                server,
                "POST",
                "/fork-controller/resume",
                json=_go(name).model_dump(mode="json", exclude_unset=True),
            )
            for name in ("compass-child", "compass-grandchild")
        ]
        await _drain(app.resume(_go("twig")))
        return replayed, responses, await store.load("twig")

    replayed, responses, twig = _in_store(session_store_case, scenario)
    assert len(replayed) == 1
    assert [response.status_code for response in responses] == [200, 200]
    assert twig is not None and twig.status is SessionStatus.COMPLETED


def test_a_fork_that_copies_no_checkpoint_still_keeps_the_sources_settings(
    session_store_case,
) -> None:
    async def scenario(store):
        provider = ScriptedProvider(_turns("max_steps", 2))
        app, _journal = _host_app(store, provider, enroll=False)
        await _source(app, {"max_steps": 4})
        await _drain(
            app.fork_session(
                ForkSessionRequest(
                    source_session_id="trunk",
                    session_id="from-cursor",
                    transcript_cursor=1,
                    copy_checkpoint=False,
                )
            )
        )
        await _drain(app.resume(_go("from-cursor")))
        return await store.load("from-cursor")

    child = _in_store(session_store_case, scenario)
    assert child is not None and child.status is SessionStatus.COMPLETED


def test_a_current_child_fork_keeps_its_own_default_settings(session_store_case) -> None:
    """A fork whose profile took the defaults is not given its source's settings."""

    from tests.core.test_session_fork_overlays import (
        _controller_toolset,
        _fork_request,
        fork_budget_limit,
    )

    async def scenario(store):
        toolset, _controller = _controller_toolset()
        provider = ScriptedProvider(_turns("max_steps", 3))
        app, _journal = _host_app(
            store, provider, toolset=toolset, budget_limit=fork_budget_limit()
        )
        await _source(app, {"max_steps": 4})
        # The overlay serves a tool, so the fork runs a new body and profile.
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork_request("variant")))
        response = await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/resume",
            json=_go("variant").model_dump(mode="json", exclude_unset=True),
        )
        return response, await store.load("variant")

    response, variant = _in_store(session_store_case, scenario)
    assert response.status_code == 200, response.text
    assert variant is not None and variant.status is SessionStatus.COMPLETED


async def _fork_as_before_the_fix(monkeypatch, stream) -> None:
    """Create a fork the way earlier releases did, with no settings of its own."""

    from cayu.runtime import _resume_configuration

    with monkeypatch.context() as patch:
        patch.setattr(_resume_configuration, "fork_invocation_configuration", lambda *a, **k: None)
        await _drain(stream)


def test_a_fork_made_before_the_fix_resumes_with_its_sources_settings(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        provider = ScriptedProvider(_turns("max_steps", 4))
        app, _journal = _host_app(store, provider)
        await _source(app, {"max_steps": 4, "limits": RunLimits(max_tool_calls=3)})
        controller = app.fork_controller_access(SUBJECT)
        await _fork_as_before_the_fix(monkeypatch, controller.fork(_controller_fork("old-child")))
        await _fork_as_before_the_fix(
            monkeypatch, controller.fork(_controller_fork("old-grandchild", "old-child"))
        )
        server = _controller_server(app)
        responses = [
            await _http(
                server,
                "POST",
                "/fork-controller/resume",
                json=_go(name).model_dump(mode="json", exclude_unset=True),
            )
            # The grandchild resumes first, while the child still has no record.
            for name in ("old-grandchild", "old-child")
        ]
        return responses

    responses = _in_store(session_store_case, scenario)
    assert [response.status_code for response in responses] == [200, 200], responses[0].text


def test_a_fork_whose_settings_are_unknown_is_refused_with_a_code(
    session_store_case, monkeypatch
) -> None:
    async def scenario(store):
        provider = ScriptedProvider(_turns("max_steps", 3))
        app, _journal = _host_app(store, provider)
        await _source(app, {"max_steps": 4})
        controller = app.fork_controller_access(SUBJECT)
        await _drain(controller.fork(_controller_fork("compass-child")))
        await _fork_as_before_the_fix(monkeypatch, controller.fork(_controller_fork("old-child")))
        await store.delete_session("trunk")
        server = _controller_server(app)
        orphan = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json=_go("old-child").model_dump(mode="json", exclude_unset=True),
        )
        # Every field sent, defaults included, is the controller's own setting.
        every_field = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json=_go("compass-child").model_dump(mode="json"),
        )
        try:
            await _drain(app.resume(_go("old-child")))
        except ExecutionProfileRunSettingsMismatch as exc:
            refused = exc
        else:
            refused = None
        return provider, orphan, every_field, refused

    provider, orphan, every_field, refused = _in_store(session_store_case, scenario)
    for response in (orphan, every_field):
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "run_settings_mismatch"
        assert detail["changed_component_classes"] == ["finalization"]
        assert "initial_invocation" in detail["message"]
        # Nothing names a session, the source or a setting's value.
        for private in ("trunk", "child", "max_steps", "1000"):
            assert private not in response.text
    assert refused is not None and refused.boundary == "resume"
    assert len(provider.requests) == 1


def test_a_fork_resumed_without_its_sources_thinking_names_both_causes(
    session_store_case,
) -> None:
    from cayu.context.thinking import ThinkingConfig

    async def scenario(store):
        provider = ScriptedProvider(_turns("max_steps", 2))
        app, _journal = _host_app(store, provider)
        await _source(app, {"thinking": ThinkingConfig(effort="medium")})
        await _drain(app.fork_controller_access(SUBJECT).fork(_controller_fork("compass-child")))
        return await _http(
            _controller_server(app),
            "POST",
            "/fork-controller/resume",
            json=_go("compass-child").model_dump(mode="json", exclude_unset=True),
        )

    response = _in_store(session_store_case, scenario)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    # Request thinking shares its class with the host's provider options, so the
    # answer can't tell them apart and names both.
    assert detail["code"] == "execution_profile_mismatch"
    assert detail["changed_component_classes"] == ["provider_request_policy"]
    assert "thinking" in detail["message"]


class _Lookup(PostJournal):
    spec = PostJournal.spec.model_copy(update={"name": "lookup", "effect": ToolEffect.IDEMPOTENT})


@pytest.mark.parametrize("setting", ["budget_limits", "tool_completion", "orphaned_fork"])
def test_a_turn_the_fork_cannot_resume_runs_only_when_the_host_dispatches_it(
    session_store_case, monkeypatch, setting: str
) -> None:
    """A fork's first invocation sets its own run settings, but only the host can run it."""

    from cayu.tasks import DispatchRequest, DispatchStatus, InMemoryTaskStore, TaskStoreDispatcher

    settings: dict[str, Any] = {
        "budget_limits": {"budget_limits": (BudgetLimit.usd("50", pricing=FAKE_PRICES),)},
        "tool_completion": {"tool_completion": ToolCompletionPolicy(tool_names=("lookup",))},
        "orphaned_fork": {"max_steps": 4},
    }[setting]

    async def scenario(store):
        provider = ScriptedProvider(_turns(setting, 3))
        tasks = InMemoryTaskStore()
        dispatcher = TaskStoreDispatcher(tasks)
        app, _journal = _host_app(
            store,
            provider,
            extra_tools=(_Lookup(),),
            task_store=tasks,
            dispatcher=dispatcher,
        )
        await _source(app, settings)
        controller = app.fork_controller_access(SUBJECT)
        server = _controller_server(app)
        if setting == "orphaned_fork":
            # A fork made before forks recorded settings, whose source is gone.
            await _fork_as_before_the_fix(
                monkeypatch, controller.fork(_controller_fork("compass-child"))
            )
            await store.delete_session("trunk")
        else:
            await _drain(controller.fork(_controller_fork("compass-child")))
        refused = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json=_go("compass-child").model_dump(mode="json", exclude_unset=True),
        )
        turn = _go("compass-turn")
        forked = await _http(
            server,
            "POST",
            "/fork-controller/fork",
            json=ForkSessionRequest(
                source_session_id="compass-child",
                session_id="compass-turn",
                overlay=_overlay(tools=()),
                expected_source=await controller.snapshot_source("compass-child"),
                initial_invocation=turn,
                initial_dispatch_id="compass-turn-dispatch",
            ).model_dump(mode="json", exclude_unset=True),
        )
        calls_before = len(provider.requests)
        # The controller has no dispatch route: the turn waits for the host.
        controller_resume = await _http(
            server,
            "POST",
            "/fork-controller/resume",
            json=_go("compass-turn").model_dump(mode="json", exclude_unset=True),
        )
        ran_without_host = len(provider.requests) - calls_before
        await app.dispatch(
            DispatchRequest(
                session_id="compass-turn",
                dispatch_id="compass-turn-dispatch",
                messages=turn.messages,
            )
        )
        completed = await dispatcher.process_next(app, worker_id="host-worker")
        return (
            refused,
            forked,
            (controller_resume, ran_without_host),
            completed,
            await store.load("compass-turn"),
        )

    refused, forked, controller_only, completed, turn = _in_store(session_store_case, scenario)
    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["code"] == "run_settings_mismatch"
    message = refused.json()["detail"]["message"]
    assert "initial_invocation" in message and "host dispatches" in message
    assert forked.status_code == 200, forked.text
    # A controller alone can't run the reserved turn: its resume is refused and
    # no model step runs until the host dispatches it.
    controller_resume, ran_without_host = controller_only
    assert controller_resume.status_code == 409, controller_resume.text
    assert ran_without_host == 0
    assert completed is not None and completed.status is DispatchStatus.COMPLETED
    assert turn is not None and turn.status is SessionStatus.COMPLETED
