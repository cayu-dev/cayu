"""Continuity of the host's standing deployment approval across worker changes."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unittest.mock import patch

import pytest
from tests.core.test_runtime_tool_exposure import _tool_names
from tests.core.test_standing_approval import _Host
from tests.core.test_standing_deployment import _SCOPE, _approved, _Provider

from cayu.standing import (
    StandingInputError,
    StandingScope,
    register_standing_agent,
    register_standing_deployment,
)
from cayu.tools.exposure import ToolCapabilityCeiling

_SCOPE_KEY = StandingScope(*_SCOPE)


async def _register(host, app, revision, additions=(), *, strict=False):
    approved = await _approved(app, host.registry, revision, additions)
    register_standing_deployment(app, "plain", scope=_SCOPE_KEY, deployment=approved)
    return register_standing_agent(
        app,
        "plain",
        scope=_SCOPE_KEY,
        defer_seconds=1,
        task_type_name="inbox",
        deployment="strict" if strict else None,
    )


def _simulate_older_record(host):
    (key,) = [k for k, v in host.registry.records.items() if "latest" in json.loads(v)]
    record = json.loads(host.registry.records[key])
    del record["excluded"]
    host.registry.records[key] = json.dumps(record)


@pytest.mark.parametrize("older_creation", [False, True])
def test_restoring_reviewed_tools_keeps_the_original_exclusion(older_creation):
    async def scenario():
        host = _Host()
        async with host.app(["read", "hidden", "old"], _Provider()) as app:
            agent = await _register(host, app, "start")
            sid = agent.session_id("thread")
            run = app._run_private

            def restrict(request, **kwargs):
                ceiling = ToolCapabilityCeiling(tool_names=("read", "old"))
                return run(
                    request.model_copy(update={"tool_capability_ceiling": ceiling}), **kwargs
                )

            with patch.object(app, "_run_private", restrict):
                await host.deliver(app, agent, "start")
        if older_creation:
            _simulate_older_record(host)
        for event in ("remove", "unchanged"):
            async with host.app(["read"], _Provider()) as app:
                await host.deliver(app, await _register(host, app, event), event)
                record = host.enrollments()[sid]
                assert record["excluded"] == ["hidden"] and "prior" not in record
                assert record["catalogue"] == record["ceiling"] == ["read"]

        provider = _Provider("old")
        async with host.app(["read", "hidden", "old", "new"], provider) as app:
            agent = await _register(host, app, "restore", ("hidden", "old", "new"))
            await host.deliver(app, agent, "restore")
            session = await host.sessions.load(sid)
            assert session is not None
            assert session.tool_capability_ceiling.tool_names == ("read", "old", "new")
            assert _tool_names(provider.requests[0]) == ["read", "old", "new"]
            assert "ran old" in str(provider.requests[1].messages)
            assert host.enrollments()[sid]["excluded"] == ["hidden"]

    asyncio.run(scenario())


@pytest.mark.parametrize("gap", ["strict", "older_record", "different_proof"])
def test_compatible_turn_cannot_repair_incomplete_enrollment(gap):
    async def scenario():
        host = _Host()
        for event in ("start", "middle"):
            async with host.app(["read"], _Provider()) as app:
                agent = await _register(
                    host, app, event, strict=gap == "strict" and event == "middle"
                )
                await host.deliver(app, agent, event)
        sid = agent.session_id("thread")
        if gap == "older_record":
            _simulate_older_record(host)
        elif gap == "different_proof":
            (key,) = [k for k, v in host.registry.records.items() if "latest" in json.loads(v)]
            record = host.enrollments()[sid]
            record["latest"]["completion_event_id"] = "other"
            host.registry.records[key] = json.dumps(record)
        before = host.registry.records.copy()
        assert host.enrollments()[sid]["latest"]["released_run_epoch"] == (
            2 if gap == "strict" else 4
        )
        async with host.app(["read"], _Provider()) as app:
            await host.deliver(app, await _register(host, app, "compatible"), "compatible")
            session = await host.sessions.load(sid)
            assert session and session.run_epoch == 6
            assert host.registry.records == before
        provider = _Provider("new")
        async with host.app(["read", "new"], provider) as app:
            agent = await _register(host, app, "change", ("new",))
            task = await agent.enqueue(app, thread_key="thread", event_id="change", text="go")
            claimed = await host.tasks.claim_task("worker", query=agent.query)
            assert claimed and claimed.id == task.id
            with pytest.raises(PermissionError, match="continuous prior enrollment"):
                await agent.handler(app, claimed, "worker")
            assert not provider.requests and host.registry.records == before
            assert await host.sessions.load(sid) == session
            assert not any(
                "managed-delivery:" in s.step for s in await host.steps.list_steps(task.id)
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("strict_first", [False, True])
def test_explicit_and_strict_handlers_are_independent(strict_first):
    async def scenario():
        host = _Host()
        async with host.app(["read"], _Provider(turns=3)) as app:
            approved = await _approved(app, host.registry, "one")

            def register(name, setting):
                return register_standing_agent(
                    app,
                    "plain",
                    scope=_SCOPE_KEY,
                    defer_seconds=1,
                    task_type_name=name,
                    deployment=setting,
                )

            choices = [("strict", "strict"), ("explicit", approved)]
            if not strict_first:
                choices.reverse()
            for name, setting in [*choices, ("native", None)]:
                agent = register(name, setting)
                await host.deliver(app, agent, name, thread=name)
                assert (agent.session_id(name) in host.enrollments()) == (name == "explicit")
            with pytest.raises(StandingInputError, match="Conflicting"):
                register("other", replace(approved, revision="different"))
            with pytest.raises(StandingInputError, match="before"):
                register_standing_deployment(app, "plain", scope=_SCOPE_KEY, deployment=approved)

    asyncio.run(scenario())
