"""A decided call's planned runs: made once after a crash, and shown as far as they are kept."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from tests.core.session_store_conformance.support import (
    _new_postgres_store,
    _open_store,
    _public_authority_alias_codec,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_finish_tool_approval import NOW, SAVED, SESSION, _Host, durable
from tests.core.test_foreground_subagent_recovery import _identity, _Provider
from tests.core.test_planned_tool_runs import Planner, _asks_in_places
from tests.core.test_tool_runs import Decide, Probe, Wrap

from cayu import AgentSpec, CayuApp, EventType
from cayu.approvals import ToolApprovalFinishRefusal, ToolArgumentReview
from cayu.approvals.review import (
    HumanReviewContext,
    HumanReviewDisclosure,
    HumanReviewField,
    HumanReviewPolicy,
)
from cayu.environments import Environment, EnvironmentSpec
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.sessions import SessionStatus
from cayu.storage import SQLiteSessionStore
from cayu.tools import PlannedToolRun, ToolContext, ToolPlace, ToolResult
from cayu.workspaces import LocalWorkspace

__all__ = ["conformance_postgres_dsn", "session_store_case"]

CONTEXT = HumanReviewContext(recipient="operator", purpose="approvals")
KEY = b"test-fixture-only-binding-key-32-bytes"
PLAN = tuple(
    PlannedToolRun("probe", {"argv": ["make", name]}, "copy", key=name) for name in ("test", "lint")
)
CHANGED = (PLAN[0], PlannedToolRun("probe", {"argv": ["make", "install"]}, "copy", key="lint"))


async def _make_all(wrap: Wrap, ctx: ToolContext) -> ToolResult:
    for run in wrap.plan:
        arguments = dict(run.arguments)
        wrap.seen.append(await ctx.tools.run("probe", arguments, at=wrap.place, key=run.key))
    return ToolResult(content="ok")


class _Planning(_Host):
    """One process whose agent holds a tool with a plan; ``made`` has each run it made."""

    def __init__(self, store: Any, root: Path, plan: Any = PLAN, *, review: Any = None) -> None:
        self.store, self.now, self.dead, self.paid = store, NOW, False, []
        self.made: list[str] = []

        async def note(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
            self.made.append(args["argv"][-1])
            return ToolResult(content="made")

        for name in ("home", "place"):
            (root / name).mkdir(exist_ok=True)
        tool = Planner(plan, _make_all, Probe(note))
        tool.place = ToolPlace("copy", LocalWorkspace(root / "place"), LocalRunner(root / "place"))
        self.done = [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
        ask = ModelStreamEvent.tool_call(id="c0", name="candidate", arguments={"part": "private"})
        self.provider = _Provider([[ask, ModelStreamEvent.completed()], self.done])
        self.app = CayuApp(
            session_store=store,
            enable_logging=False,
            clock=lambda: self.now,
            human_review_policy=review,
        )
        self.app.register_provider(self.provider, default=True)
        self.app.register_environment(
            Environment(
                EnvironmentSpec(name="local", execution_profile_identity=_identity("local")),
                workspace=LocalWorkspace(root / "home"),
                runner=LocalRunner(root / "home"),
            ),
            default=True,
        )
        self.app.register_agent(
            AgentSpec(name="payer", model="test"),
            tools=[tool],
            tool_policy=Decide(_asks_in_places),
        )


async def _died_at(case: Any, point: Any) -> Any:
    host = _Planning(await _open_store(case), case[1])
    await host.ask()
    request = await host.request()
    await host.resolve_and_die(request, point)
    assert host.made == []
    return request


def _restarted(case: Any, plan: Any = PLAN, **options: Any) -> _Planning:
    kind, folder, dsn = case
    codec = _public_authority_alias_codec()
    store = (
        SQLiteSessionStore(folder / "sessions.sqlite", public_authority_alias_codec=codec)
        if kind == "sqlite"
        else _new_postgres_store(dsn, public_authority_alias_codec=codec)
    )
    host = _Planning(store, folder, plan, **options)
    host.provider._responses = [host.done]
    return host


@durable
@pytest.mark.parametrize("point", SAVED)
def test_a_crash_after_the_decision_makes_each_approved_run_once(session_store_case, point) -> None:
    async def scenario() -> None:
        request = await _died_at(session_store_case, point)
        host = _restarted(session_store_case)
        await host.recover()
        await host.finish(request)
        assert host.made == ["test", "lint"]
        [ended] = await host.events(EventType.TOOL_CALL_COMPLETED)
        assert "approved_runs_not_made" not in ended.payload
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        # Asked again, it only reads.
        assert await host.finish(request) == [] and host.made == ["test", "lint"]
        await host.app.aclose()

    asyncio.run(scenario())


@durable
@pytest.mark.parametrize("point", SAVED)
def test_a_plan_that_changed_over_the_crash_is_refused(session_store_case, point) -> None:
    async def scenario() -> None:
        request = await _died_at(session_store_case, point)
        host = _restarted(session_store_case, CHANGED)
        await host.recover()
        await host.finish(request)
        assert host.made == []
        [refused] = await host.events(EventType.TOOL_CALL_BLOCKED)
        assert "Make the call again" in refused.payload["reason"]
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_call_that_had_started_makes_no_run_again(session_store_case) -> None:
    async def scenario() -> None:
        # The tool may have done more than its planned runs, so a person has to look.
        request = await _died_at(session_store_case, EventType.TOOL_CALL_STARTED)
        host = _restarted(session_store_case)
        await host.recover()
        assert await host.refusal(request) is ToolApprovalFinishRefusal.ALREADY_STARTED
        assert host.made == []
        await host.app.aclose()

    asyncio.run(scenario())


class _Reads(HumanReviewPolicy):
    """A policy of an application's own, which answers ``status`` and keeps what it was given."""

    version = "1"
    binding_key = KEY

    def __init__(self, status: Any) -> None:
        self.status = status
        self.sources: list[Any] = []

    def authorize(self, context: Any, **given: Any) -> bool:
        return True

    def project(self, context: Any, source: Any) -> HumanReviewDisclosure:
        self.sources.append(source)
        shown = (HumanReviewField(label="Call", text="shown"),)
        return HumanReviewDisclosure(
            status=self.status, fields=shown if self.status == "permitted" else ()
        )


def _decided_view(root: Path, review: Any) -> Any:
    async def scenario() -> Any:
        case = ("sqlite", root, None)
        host = _Planning(await _open_store(case), root)
        await host.ask()
        request = await host.request()
        async for _ in host.app.resolve_tool_approval(request):
            pass
        await host.app.aclose()
        reader = _restarted(case, review=review)
        view = await reader.app.inspect_decided_approval(
            SESSION, approval_id=request.approval_id, context=CONTEXT
        )
        await reader.app.aclose()
        return view

    return asyncio.run(scenario())


@pytest.mark.parametrize("listed", [("candidate",), ("candidate", "probe"), ("other",)])
def test_the_decided_view_names_the_approved_runs_without_arguments(tmp_path, listed) -> None:
    fields = {"candidate": ("part",), "probe": ("argv",), "other": ("part",)}
    view = _decided_view(
        tmp_path, ToolArgumentReview({name: fields[name] for name in listed}, binding_key=KEY)
    )
    assert (view.status, view.decision) == ("permitted", "approved")
    [call] = view.calls
    assert [(run.tool_name, run.place) for run in call.planned_runs] == [("probe", "copy")] * 2
    planned = [field for field in view.fields if "runs probe in copy" in field.label]
    assert {field.text for field in planned} == {"Its arguments are not kept after the decision."}
    assert len(planned) == 2 and "make" not in str(view.model_dump())
    assert ("private" in str(view.model_dump())) is ("candidate" in listed)


@pytest.mark.parametrize("status", ["permitted", "redacted", "unavailable"])
def test_a_policy_that_withholds_the_call_withholds_its_plan(tmp_path, status) -> None:
    review = _Reads(status)
    view = _decided_view(tmp_path, review)
    assert view.status == status
    [call] = view.calls
    # The policy itself is told of the runs, and that nothing has their arguments.
    [source] = review.sources
    assert len(source.calls[0].planned_runs) == 2 and not source.planned_arguments_by_call
    assert len(call.planned_runs) == (2 if status == "permitted" else 0)
    assert status == "permitted" or "probe" not in str(view.model_dump())
