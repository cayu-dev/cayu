"""A fork can run on an isolated branch of its source's workspace."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.core.test_session_execution_presence import _stores

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
    _application_fork_workspaces,
)
from cayu._application_fork_workspaces import discard_unused_fork_branches
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.context.base import CheckpointCompactionContextPolicy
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
    SessionStatus,
)
from cayu.sessions.bulk_deletion import delete_sessions
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.queries import SessionQuery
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
    store,
    root: Path,
    *values: str,
    workspace=None,
    tool_policy=None,
    policy=None,
    context_policy=None,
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
        AgentSpec(name="worker", model="scripted-model"),
        tools=[_Write()],
        tool_policy=tool_policy,
        context_policy=context_policy,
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


def test_a_descendant_keeps_the_branch_of_the_deleted_fork_it_was_detached_from(tmp_path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(InMemorySessionStore(), tmp_path, "one", "leak", workspace=workspace)
        await _collect(app.fork_session(_fork("child")))
        await _collect(
            app.fork_session(ForkSessionRequest(source_session_id="child", session_id="grandchild"))
        )

        await app.delete_session("child", child_policy=SessionClosureChildPolicy.DETACH)

        grandchild = await app.session_store.load("grandchild")
        assert grandchild is not None and grandchild.parent_session_id is None
        await _resume(app, "grandchild")
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]
        # It is still named after the fork, and ends when somebody discards it.
        [held] = await app.list_fork_workspace_branches()
        assert held.session_id == "child" and held.active
        await app.discard_fork_workspace("child")
        assert _active(workspace) == 0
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


async def _stopped_fork(app: CayuApp, *below: str) -> None:
    """An isolated fork, ``child``, and forks of it, none of which has finished.

    Each goes on one step at a time: the call that writes, then the answer.
    """

    stopped = RunRequest(
        session_id="stopped",
        agent_name="worker",
        messages=[Message.text("user", "go")],
        max_steps=1,
    )
    await _collect(app.run(stopped))
    for source, fork in (("stopped", "child"), *(("child", name) for name in below)):
        isolation = {"workspace": ForkWorkspaceIsolation()} if fork == "child" else {}
        await _collect(
            app.fork_session(
                ForkSessionRequest(source_session_id=source, session_id=fork, **isolation)
            )
        )
        session = await app.session_store.load(fork)
        assert session is not None and session.status is SessionStatus.INTERRUPTED


def test_a_closed_forks_branch_stays_while_a_fork_of_it_can_go_on(tmp_path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(
            InMemorySessionStore(), tmp_path, "source", "one", "two", workspace=workspace
        )
        await _stopped_fork(app, "first", "second")
        await _resume(app, "first")  # The answer after the source's own write.
        await _resume(app, "first")
        assert any(e.type is EventType.SESSION_COMPLETED for e in await _resume(app, "first"))
        await app.close_session("child", reason="No longer needed.")
        await app.close_session("second", reason="No longer needed.")

        # The first one has finished, and can go on with what is there already.
        branch = app._session_fork.fork_workspaces.get("child").branch  # type: ignore[union-attr]
        assert (await branch.read_bytes("out.txt")).content == b"one"
        await _resume(app, "first")
        assert (await branch.read_bytes("out.txt")).content == b"two"
        assert (tmp_path / "out.txt").read_bytes() == b"source"
        assert _active(workspace) == 1

        await app.delete_session("first", finished_only=False)
        assert _active(workspace) == 0

    asyncio.run(scenario())


def test_a_fork_that_runs_keeps_the_branch_of_the_closed_one(tmp_path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(InMemorySessionStore(), tmp_path, "source", "one", workspace=workspace)
        await _stopped_fork(app, "below")
        await _resume(app, "below")
        running = app.resume(
            ResumeRequest(session_id="below", messages=[Message.text("user", "write")])
        )
        async for event in running:
            if event.type is EventType.MODEL_STARTED:
                break
        await app.close_session("child", reason="No longer needed.")
        assert _active(workspace) == 1
        await _collect(running)
        branch = app._session_fork.fork_workspaces.get("child").branch  # type: ignore[union-attr]
        assert (await branch.read_bytes("out.txt")).content == b"one"

    asyncio.run(scenario())


def test_the_last_fork_on_a_closed_forks_branch_gives_it_back(tmp_path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(InMemorySessionStore(), tmp_path, "source", workspace=workspace)
        await _stopped_fork(app, "below", "other")
        # The isolated fork itself is still open, so its branch stays whatever ends below it.
        await app.close_session("other", reason="No longer needed.")
        assert _active(workspace) == 1
        await app.close_session("child", reason="No longer needed.")
        assert _active(workspace) == 1
        await app.close_session("below", reason="No longer needed.")
        assert _active(workspace) == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("late", ["runs", "has run", "not begun", "not begun, at the last moment"])
def test_a_fork_made_while_the_branch_is_given_back(tmp_path, monkeypatch, late) -> None:
    """It keeps the branch, or finds it gone before it has done anything."""

    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(InMemorySessionStore(), tmp_path, "source", "one", workspace=workspace)
        await _stopped_fork(app, "last")
        await _resume(app, "last")  # The answer after the source's own write.
        await app.close_session("child", reason="No longer needed.")
        read, reads, streams = _application_fork_workspaces._needed, [], []
        made_after = 2 if late.endswith("moment") else 1

        async def read_before_the_fork(app, entry):
            needed = await read(app, entry)
            reads.append(needed)
            if len(reads) == made_after:
                await _collect(
                    app.fork_session(
                        ForkSessionRequest(source_session_id="child", session_id="late")
                    )
                )
                if late == "has run":
                    await _resume(app, "late")
                elif late == "runs":
                    message = Message.text("user", "write")
                    streams.append(app.resume(ResumeRequest(session_id="late", messages=[message])))
                    async for event in streams[0]:
                        if event.type is EventType.MODEL_STARTED:
                            break
            return needed

        # Its deletion gives back the branch, and reads who can still go on with it.
        await app.session_store.delete_session("last")
        monkeypatch.setattr(_application_fork_workspaces, "_needed", read_before_the_fork)
        await discard_unused_fork_branches(app)
        monkeypatch.undo()

        if late.endswith("moment"):
            assert len(reads) == 2 and _active(workspace) == 0
            with pytest.raises(ForkWorkspaceUnavailable):
                await _resume(app, "late")
        else:
            assert _active(workspace) == 1
            if late == "runs":
                await _collect(streams[0])
            elif late == "not begun":
                await _resume(app, "late")
            entry = app._session_fork.fork_workspaces.get("child")
            assert (await entry.branch.read_bytes("out.txt")).content == b"one"  # type: ignore[union-attr]
        # Whatever happened, it never worked on the shared files.
        assert (tmp_path / "out.txt").read_bytes() == b"source"

    asyncio.run(scenario())


def test_a_successor_keeps_the_branch_of_the_fork_it_follows(tmp_path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(
            InMemorySessionStore(),
            tmp_path,
            "source",
            workspace=workspace,
            context_policy=CheckpointCompactionContextPolicy(),
        )
        await _stopped_fork(app)
        await app.roll_over_session("child", successor_session_id="next", seed="Go on.")
        await app.close_session("stopped", reason="No longer needed.")
        assert _active(workspace) == 1
        await app.close_session("next", reason="No longer needed.")
        assert _active(workspace) == 0

    asyncio.run(scenario())


def test_a_close_in_another_process_leaves_the_branch_to_the_one_that_holds_it(tmp_path) -> None:
    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        store = InMemorySessionStore()
        app = await _app(store, tmp_path, "source", workspace=workspace)
        await _stopped_fork(app, "below")
        other = CayuApp(session_store=store, enable_logging=False)
        other.register_agent(AgentSpec(name="worker", model="scripted-model"), tools=[_Write()])
        await other.close_session("child", reason="No longer needed.")
        assert _active(workspace) == 1
        await app.close_session("below", reason="No longer needed.")
        assert _active(workspace) == 0

    asyncio.run(scenario())


async def _delete(app: CayuApp, session_id: str, policy=SessionClosureChildPolicy.DETACH) -> None:
    await app.delete_session(session_id, child_policy=policy, finished_only=False)


async def _delete_another(app: CayuApp) -> None:
    await app.close_session("child", reason="No longer needed.")
    # In a bulk deletion, which can take it in a set.
    deleted = await delete_sessions(app, SessionQuery(labels={"job": "another"}))
    assert deleted.deleted == ("another",)


async def _delete_what_has_children(app: CayuApp) -> None:
    await app.close_session("child", reason="No longer needed.")
    with pytest.raises(ValueError):
        await _delete(app, "child", SessionClosureChildPolicy.REJECT)
    await app.close_session("stopped", reason="No longer needed.")


async def _detach_from_all(app: CayuApp) -> None:
    await _delete(app, "child")
    await _delete(app, "middle")


async def _detach_from_a_closed_one(app: CayuApp) -> None:
    await app.close_session("child", reason="No longer needed.")
    await _delete(app, "middle")


async def _detach_and_sweep(app: CayuApp) -> None:
    await _detach_from_a_closed_one(app)
    await app.recover_abandoned_sessions(inactive_for_seconds=0)
    await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
    await app.close_session("stopped", reason="No longer needed.")


async def _follow_the_detached_one(app: CayuApp) -> None:
    await _detach_from_all(app)
    await app.roll_over_session("last", successor_session_id="next", seed="Go on.")
    await _delete(app, "last")


async def _follow_the_fork(app: CayuApp) -> None:
    await app.roll_over_session("child", successor_session_id="other", seed="Go on.")
    await _delete(app, "other")
    await _delete(app, "middle")


@pytest.mark.parametrize(
    ("backend", "ends"),
    [
        *(("memory", ends) for ends in (_delete_another, _delete_what_has_children)),
        *(("memory", ends) for ends in (_detach_from_a_closed_one, _detach_and_sweep)),
        *(("memory", ends) for ends in (_follow_the_fork, _follow_the_detached_one)),
        *((backend, _detach_from_all) for backend in ("memory", "sqlite", "postgres")),
    ],
)
def test_a_branch_stays_for_whoever_carries_its_mark(
    tmp_path, backend, ends, request, sqlite_resources
) -> None:
    """Whatever ends around it, the last fork finds what it wrote."""

    async def scenario(store) -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(
            store,
            tmp_path,
            "source",
            "one",
            "two",
            workspace=workspace,
            context_policy=CheckpointCompactionContextPolicy(),
        )
        await _stopped_fork(app, "middle")
        await _resume(app, "middle")  # The answer after the source's own write. It completes.
        assert (await store.load("middle")).status is SessionStatus.COMPLETED
        await _collect(
            app.fork_session(ForkSessionRequest(source_session_id="middle", session_id="last"))
        )
        await _resume(app, "last")
        another = RunRequest(
            session_id="another",
            agent_name="worker",
            messages=[Message.text("user", "go")],
            labels={"job": "another"},
        )
        await _collect(app.run(another))  # It takes the answer after that write.

        await ends(app)
        last = "last" if ends is not _follow_the_detached_one else "next"
        branch = app._session_fork.fork_workspaces.get("child").branch  # type: ignore[union-attr]
        assert (await branch.read_bytes("out.txt")).content == b"one"
        await _resume(app, last)
        assert (await branch.read_bytes("out.txt")).content == b"two"
        assert (tmp_path / "out.txt").read_bytes() == b"source"

        for session_id in ("child", "middle", last, "stopped", "another", "source"):
            if await store.load(session_id) is not None:
                assert _active(workspace) == (session_id in {"child", "middle", last})
                await _delete(app, session_id)
        assert _active(workspace) == 0

    async def run() -> None:
        async with _stores(backend, request, sqlite_resources) as (store, _):
            await scenario(store)

    asyncio.run(run())


@pytest.mark.parametrize("detached", [False, True])
def test_a_finished_session_below_a_fork_that_is_no_fork_itself(tmp_path, detached) -> None:
    """It belongs to the fork, and is done with it. Detached, it can be continued by itself."""

    async def scenario() -> None:
        workspace = LocalWorkspace(tmp_path, workspace_id="workspace")
        app = await _app(InMemorySessionStore(), tmp_path, "source", "one", workspace=workspace)
        await _stopped_fork(app)
        below = RunRequest(
            session_id="below",
            parent_session_id="child",
            agent_name="worker",
            messages=[Message.text("user", "go")],
        )
        scope = await app._session_fork.fork_workspaces.scope(
            await app.session_store.load("child"), environments=app._environment_registry
        )
        assert scope is not None
        with scope():  # As a subagent's run is, inside the step that starts it.
            await _collect(app.run(below))
        assert (await app.session_store.load("below")).status is SessionStatus.COMPLETED  # type: ignore[union-attr]
        if detached:
            await _delete(app, "child")
        else:
            await app.close_session("child", reason="No longer needed.")
        assert _active(workspace) == detached
        if detached:
            await _resume(app, "below")
            assert (tmp_path / "out.txt").read_bytes() == b"source"
            await _delete(app, "below")
            assert _active(workspace) == 0

    asyncio.run(scenario())
