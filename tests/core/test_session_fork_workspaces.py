"""A fork can run on an isolated branch of its source's workspace."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.environments import Environment, EnvironmentSpec, ForkWorkspacePolicy
from cayu.environments.bindings import DeterministicWorkspaceBinding
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime._session_request_boundary import prepare_fork_session_request_with_identity
from cayu.runtime.session_closure import SessionClosureChildPolicy
from cayu.sessions import (
    ForkSessionRequest,
    ForkWorkspaceIsolation,
    ForkWorkspaceRefusalReason,
    ForkWorkspaceRefused,
    ForkWorkspaceUnavailable,
    InMemorySessionStore,
    ResumeRequest,
)
from cayu.sessions.event_queries import EventQuery
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import ToolEffect
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces import LocalWorkspace, WorkspaceBranchLifecycleStatus, WorkspaceBranchLimits


class _Write(Tool):
    spec = ToolSpec(
        name="write",
        effect=ToolEffect.IDEMPOTENT,
        parallel_safe=False,
        workspace_mutation=True,
        input_schema={"type": "object", "properties": {"value": {"type": "string"}}},
    )

    async def run(self, ctx, args):
        await ctx.workspace.write_bytes("out.txt", args["value"].encode())
        return ToolResult(content="written")


def _writes(*values: str) -> list[list[ModelStreamEvent]]:
    turns: list[list[ModelStreamEvent]] = [
        [ModelStreamEvent.text_delta("source"), ModelStreamEvent.completed()]
    ]
    for index, value in enumerate(values):
        turns.append(
            [
                ModelStreamEvent.tool_call(
                    id=f"w{index}", name="write", arguments={"value": value}
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        )
        turns.append([ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()])
    return turns


async def _app(
    store, root: Path, *values: str, workspace=None, tool_policy=None, policy=None
) -> CayuApp:
    (root / "seed.txt").write_text("seed")
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(ScriptedModelProvider(_writes(*values)), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local", fork_workspace_policy=policy),
            workspace=workspace or LocalWorkspace(root, workspace_id="workspace"),
            binding=DeterministicWorkspaceBinding(),
        ),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model"), tools=[_Write()], tool_policy=tool_policy
    )
    await _collect(
        app.run(
            RunRequest(
                session_id="source", agent_name="worker", messages=[Message.text("user", "go")]
            )
        )
    )
    return app


async def _collect(stream):
    return [event async for event in stream]


def _fork(child: str, **isolation) -> ForkSessionRequest:
    return ForkSessionRequest(
        source_session_id="source",
        session_id=child,
        workspace=ForkWorkspaceIsolation(**isolation),
    )


async def _resume(app: CayuApp, child: str):
    return await _collect(
        app.resume(ResumeRequest(session_id=child, messages=[Message.text("user", "write")]))
    )


def _active(workspace: LocalWorkspace) -> int:
    statuses = workspace.branch_lifecycle_summary().statuses
    return statuses.count(WorkspaceBranchLifecycleStatus.ACTIVE)


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
def test_isolated_forks_write_only_their_own_branch(tmp_path, store_kind) -> None:
    async def scenario() -> None:
        store = (
            InMemorySessionStore()
            if store_kind == "memory"
            else SQLiteSessionStore(tmp_path / "forks.sqlite")
        )
        root = tmp_path / "workspace"
        root.mkdir()
        app = await _app(store, root, "first", "second")
        registry = app._session_fork.fork_workspaces

        forked = await _collect(app.fork_session(_fork("child-a")))
        await _collect(app.fork_session(_fork("child-b")))

        lineage = forked[0].payload["workspace_lineage"]
        entry = registry.get("child-a")
        assert entry is not None and entry.source_session_id == "source"
        assert lineage == {
            "status": "derived",
            "source_workspace_revision": entry.baseline_revision,
            "detail_code": "isolated_workspace_branch",
        }
        records = await store.query_events(EventQuery(session_id="child-a", limit=10))
        stored = records[0].event.payload
        assert stored["workspace_lineage"] == lineage
        assert stored["workspace_branch_id"] == entry.branch_id

        assert any(e.type is EventType.SESSION_COMPLETED for e in await _resume(app, "child-a"))
        assert any(e.type is EventType.SESSION_COMPLETED for e in await _resume(app, "child-b"))

        assert sorted(path.name for path in root.iterdir()) == ["seed.txt"]
        for child, value in (("child-a", b"first"), ("child-b", b"second")):
            branch = registry.get(child).branch  # type: ignore[union-attr]
            assert (await branch.read_bytes("out.txt")).content == value
            assert (await branch.read_bytes("seed.txt")).content == b"seed"
        close = getattr(store, "close", None)
        if close is not None:
            await close()

    asyncio.run(scenario())


def test_fork_without_workspace_keeps_its_request_identity() -> None:
    plain = ForkSessionRequest(source_session_id="source", session_id="child")
    isolated = plain.model_copy(update={"workspace": ForkWorkspaceIsolation()})

    def digest(request: ForkSessionRequest) -> str:
        return prepare_fork_session_request_with_identity(
            request, redactor=SecretRedactor(), public_authority_alias_codec=None
        ).request_sha256

    assert "workspace" not in plain.model_dump(mode="json")
    assert digest(plain) == digest(
        ForkSessionRequest(source_session_id="source", session_id="child")
    )
    assert digest(isolated) != digest(plain)


def test_retried_isolated_fork_returns_the_same_child_and_branch(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path)
        workspace = app._environment_registry.get("local").environment.workspace  # type: ignore[union-attr]

        first, concurrent = await asyncio.gather(
            _collect(app.fork_session(_fork("child"))), _collect(app.fork_session(_fork("child")))
        )
        assert [event.id for event in concurrent] == [event.id for event in first]
        branch_id = app._session_fork.fork_workspaces.get("child").branch_id  # type: ignore[union-attr]
        again = await _collect(app.fork_session(_fork("child")))

        assert [event.id for event in again] == [event.id for event in first]
        assert again[0].payload["workspace_lineage"] == first[0].payload["workspace_lineage"]
        assert app._session_fork.fork_workspaces.get("child").branch_id == branch_id  # type: ignore[union-attr]
        assert _active(workspace) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "case",
    [
        "no_workspace",
        "branching_unsupported",
        "baseline_unobservable",
        "resource_exhausted",
        "fork_limit_reached",
    ],
)
def test_isolated_fork_refusals_leave_no_child_and_no_branch(tmp_path, case) -> None:
    async def scenario() -> None:
        store = InMemorySessionStore()
        workspace = LocalWorkspace(
            tmp_path,
            workspace_id="workspace",
            excluded_directory_names=["cache"] if case == "branching_unsupported" else (),
        )
        if case == "no_workspace":
            app = CayuApp(session_store=store, enable_logging=False)
            app.register_provider(ScriptedModelProvider(_writes()), default=True)
            app.register_agent(AgentSpec(name="worker", model="scripted-model"))
            await _collect(
                app.run(
                    RunRequest(
                        session_id="source",
                        agent_name="worker",
                        messages=[Message.text("user", "go")],
                    )
                )
            )
        else:
            # The application, not the fork request, sets the branch bounds.
            policy = {
                "baseline_unobservable": ForkWorkspacePolicy(
                    limits=WorkspaceBranchLimits(max_paths=1)
                ),
                "resource_exhausted": ForkWorkspacePolicy(
                    limits=WorkspaceBranchLimits(max_active_branches=1)
                ),
                "fork_limit_reached": ForkWorkspacePolicy(max_live_forks_per_source=1),
            }.get(case)
            app = await _app(store, tmp_path, workspace=workspace, policy=policy)
        expected = ForkWorkspaceRefusalReason(
            "branch_resource_exhausted" if case == "resource_exhausted" else case
        )
        if case == "baseline_unobservable":
            (tmp_path / "other.txt").write_text("other")
        if case in {"resource_exhausted", "fork_limit_reached"}:
            await _collect(app.fork_session(_fork("first")))
        active_before = _active(workspace)

        with pytest.raises(ForkWorkspaceRefused) as refused:
            await _collect(app.fork_session(_fork("child")))

        assert refused.value.reason is expected
        assert await store.load("child") is None
        assert app._session_fork.fork_workspaces.get("child") is None
        assert _active(workspace) == active_before

    asyncio.run(scenario())


@pytest.mark.parametrize("loss", ["other_process", "ended"])
def test_isolated_fork_fails_closed_without_its_branch(tmp_path, loss) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "lost")
        await _collect(app.fork_session(_fork("child")))
        registry = app._session_fork.fork_workspaces
        if loss == "other_process":
            registry.remove("child")
        else:
            await registry.get("child").branch.rollback()  # type: ignore[union-attr]

        with pytest.raises(ForkWorkspaceUnavailable):
            await _resume(app, "child")
        # Any other binding of the child refuses the shared workspace too.
        child = await app.session_store.load("child")
        shared = app._environment_registry.get("local")
        assert child is not None and shared is not None
        assert isinstance(
            app._environment_lifecycle.fork_workspaces.bind(child, shared),
            ForkWorkspaceUnavailable,
        )

        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]

    asyncio.run(scenario())


def test_deleting_an_isolated_fork_rolls_its_branch_back(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path)
        workspace = app._environment_registry.get("local").environment.workspace  # type: ignore[union-attr]
        await _collect(app.fork_session(_fork("child")))
        assert _active(workspace) == 1

        await app.delete_session("child")

        assert app._session_fork.fork_workspaces.get("child") is None
        assert _active(workspace) == 0

    asyncio.run(scenario())


def test_descendants_of_an_isolated_fork_use_its_branch_or_fail_closed(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "grandchild")
        await _collect(app.fork_session(_fork("child")))
        await _collect(
            app.fork_session(ForkSessionRequest(source_session_id="child", session_id="grandchild"))
        )
        grandchild = await app.session_store.load("grandchild")
        shared = app._environment_registry.get("local")
        assert grandchild is not None and shared is not None
        # Bound elsewhere, the descendant would get the shared workspace: refused.
        assert isinstance(
            app._environment_lifecycle.fork_workspaces.bind(grandchild, shared),
            ForkWorkspaceUnavailable,
        )

        assert any(e.type is EventType.SESSION_COMPLETED for e in await _resume(app, "grandchild"))
        branch = app._session_fork.fork_workspaces.get("child").branch  # type: ignore[union-attr]
        assert (await branch.read_bytes("out.txt")).content == b"grandchild"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]

        app._session_fork.fork_workspaces.remove("child")
        with pytest.raises(ForkWorkspaceUnavailable):
            await _resume(app, "grandchild")

    asyncio.run(scenario())


def test_resume_scope_is_not_held_between_events_or_across_tasks(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "unused")
        source_workspace = app._environment_registry.get("local").environment.workspace  # type: ignore[union-attr]
        await _collect(app.fork_session(_fork("child")))
        stream = app.resume(
            ResumeRequest(session_id="child", messages=[Message.text("user", "write")])
        )

        await anext(stream)
        # Another session resolving the same environment between events.
        resolved = app._environment_registry.get("local")
        assert resolved is not None and resolved.environment.workspace is source_workspace

        # Abandoned midway and closed from a different task.
        await asyncio.create_task(stream.aclose())
        resolved = app._environment_registry.get("local")
        assert resolved is not None and resolved.environment.workspace is source_workspace

    asyncio.run(scenario())


def test_an_isolated_fork_of_an_isolated_fork_is_refused(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path)
        await _collect(app.fork_session(_fork("child")))

        with pytest.raises(ForkWorkspaceRefused) as refused:
            await _collect(
                app.fork_session(
                    ForkSessionRequest(
                        source_session_id="child",
                        session_id="grandchild",
                        workspace=ForkWorkspaceIsolation(),
                    )
                )
            )

        assert refused.value.reason is ForkWorkspaceRefusalReason.SOURCE_ON_BRANCH
        assert await app.session_store.load("grandchild") is None

    asyncio.run(scenario())


def test_an_approved_call_of_an_isolated_fork_writes_its_branch(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(
            InMemorySessionStore(),
            tmp_path,
            "approved",
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
        await _collect(app.fork_session(_fork("child")))
        paused = await _resume(app, "child")
        requested = next(e for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED)

        request = ToolApprovalRequest(
            session_id="child",
            approval_id=requested.payload["approval_id"],
            tool_round_id=requested.payload["tool_round_id"],
            tool_call_id=requested.payload["tool_call_id"],
            decision=ToolApprovalDecision.APPROVE,
        )
        resolved = await _collect(app.resolve_tool_approval(request))

        assert any(e.type is EventType.SESSION_COMPLETED for e in resolved)
        branch = app._session_fork.fork_workspaces.get("child").branch  # type: ignore[union-attr]
        assert (await branch.read_bytes("out.txt")).content == b"approved"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]
        # A retry after a restart, with no branch held, replays the settled resolution.
        app._session_fork.fork_workspaces.remove("child")
        await _collect(app.resolve_tool_approval(request))

    asyncio.run(scenario())


def test_a_descendant_stays_fenced_after_its_isolated_fork_is_detached(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "leak")
        await _collect(app.fork_session(_fork("child")))
        await _collect(
            app.fork_session(ForkSessionRequest(source_session_id="child", session_id="grandchild"))
        )

        await app.delete_session("child", child_policy=SessionClosureChildPolicy.DETACH)

        grandchild = await app.session_store.load("grandchild")
        assert grandchild is not None and grandchild.parent_session_id is None
        with pytest.raises(ForkWorkspaceUnavailable):
            await _resume(app, "grandchild")
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]

    asyncio.run(scenario())


def test_a_fork_request_cannot_choose_branch_limits() -> None:
    with pytest.raises(ValidationError):
        ForkSessionRequest.model_validate(
            {
                "source_session_id": "source",
                "workspace": {"mode": "isolated_branch", "limits": {"max_active_branches": 256}},
            }
        )


def test_a_discarded_fork_frees_its_place_under_the_per_source_cap(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(
            InMemorySessionStore(),
            tmp_path,
            policy=ForkWorkspacePolicy(max_live_forks_per_source=1),
        )
        await _collect(app.fork_session(_fork("first")))
        await app._session_fork.fork_workspaces.discard("first")

        await _collect(app.fork_session(_fork("second")))

        assert app._session_fork.fork_workspaces.get("second") is not None

    asyncio.run(scenario())
