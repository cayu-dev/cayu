"""Listing, reading, publishing and discarding an isolated fork's workspace branch."""

from __future__ import annotations

import asyncio
import gc
import json

import pytest
from fastapi.testclient import TestClient
from tests.core.test_session_fork_workspaces import _active, _app, _collect, _fork, _resume

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
)
from cayu.cli import main
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments.bindings import DeterministicWorkspaceBinding
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.server.auth import BasicAuth
from cayu.sessions import (
    ForkSessionRequest,
    ForkWorkspacePublicationStatus,
    ForkWorkspaceUnavailable,
    InMemorySessionStore,
)
from cayu.sessions.records import SessionStatus
from cayu.tools.base import ToolEffect
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentExecutionMode, SubagentSpec, SubagentTool
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces import LocalWorkspace, WorkspaceBranchClosedError


async def _until_bound(app, stream) -> None:
    """Read events until the run has bound its environment, so it holds a branch use."""

    while not app._session_fork.fork_workspaces._bound:
        await anext(stream)


def test_changes_read_shows_the_forks_writes_and_a_stable_digest(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "written")
        await _collect(app.fork_session(_fork("child")))
        await _resume(app, "child")

        [listed] = await app.list_fork_workspace_branches()
        assert (listed.session_id, listed.source_session_id, listed.active) == (
            "child",
            "source",
            True,
        )
        changes = await app.read_fork_workspace_changes("child")
        assert [(c.operation, c.path) for c in changes.changes] == [("created", "out.txt")]
        assert changes.changes[0].after_sha256 is not None
        again = await app.read_fork_workspace_changes("child")
        assert again.change_set_digest == changes.change_set_digest
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]

        with pytest.raises(KeyError):
            await app.read_fork_workspace_changes("source")
        await app._session_fork.fork_workspaces.get("child").branch.rollback()  # type: ignore[union-attr]
        with pytest.raises(WorkspaceBranchClosedError):
            await app.read_fork_workspace_changes("child")

    asyncio.run(scenario())


def test_cli_reads_from_the_server_holding_the_branch(tmp_path, capsys, monkeypatch) -> None:
    app = asyncio.run(_app(InMemorySessionStore(), tmp_path, "served"))
    server = create_server(
        app, config=ServerConfig.protected(BasicAuth(username="operator", password="s3cret-pass"))
    )
    monkeypatch.setenv("CAYU_API_AUTHORIZATION", "Basic b3BlcmF0b3I6czNjcmV0LXBhc3M=")
    target = ["--server-url", "http://127.0.0.1/", "--json"]
    auth = ("operator", "s3cret-pass")
    with TestClient(server, base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        portal = client.portal
        assert portal is not None
        portal.call(lambda: _collect(app.fork_session(_fork("child"))))
        portal.call(lambda: _resume(app, "child"))

        def run(*argv: str) -> tuple[int, dict]:
            code = main(["session", "workspace", *argv, *target])
            return code, json.loads(capsys.readouterr().out)

        code, listing = run("list")
        assert code == 0 and [row["session_id"] for row in listing["branches"]] == ["child"]
        code, changes = run("changes", "child")
        assert code == 0 and changes["changes"][0]["path"] == "out.txt"
        code, missing = run("changes", "unknown")
        assert code == 1 and "No workspace branch" in missing["error"]["message"]
        assert (
            main(["session", "workspace", "changes", "child", "--server-url", "http://127.0.0.1/"])
            == 0
        )
        assert "out.txt" in capsys.readouterr().out
        monkeypatch.setattr(app, "_secret_redactor", SecretRedactor(["out.txt"]))
        redacted = client.get("/api/sessions/child/fork-workspace", auth=auth).json()
        assert redacted["changes"][0]["path"] == "[REDACTED_SECRET]"
        assert redacted["change_set_digest"] == changes["change_set_digest"]
        assert client.get("/api/sessions/unknown/fork-workspace", auth=auth).status_code == 404
        code, stale = run("publish", "child", "--digest", "sha256:" + "1" * 64)
        assert (code, stale["status"]) == (1, "stale_change_set")
        code, published = run("publish", "child", "--digest", changes["change_set_digest"])
        assert (code, published["status"]) == (0, "committed")
        assert (tmp_path / "out.txt").read_text() == "served"
        code, gone = run("discard", "child")
        assert code == 1 and "No workspace branch" in gone["error"]["message"]


def test_publish_applies_only_the_named_unconflicted_change_set(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "kept")
        await _collect(app.fork_session(_fork("child")))
        await _resume(app, "child")
        [listed] = await app.list_fork_workspace_branches()
        assert (listed.session_id, listed.source_session_id, listed.active) == (
            "child",
            "source",
            True,
        )

        changes = await app.read_fork_workspace_changes("child")
        assert [(c.operation, c.path) for c in changes.changes] == [("created", "out.txt")]

        stale = await app.publish_fork_workspace("child", change_set_digest="sha256:" + "0" * 64)
        assert stale.status is ForkWorkspacePublicationStatus.STALE_CHANGE_SET
        (tmp_path / "out.txt").write_text("theirs")
        digest = changes.change_set_digest
        conflicted = await app.publish_fork_workspace("child", change_set_digest=digest)
        assert conflicted.status is ForkWorkspacePublicationStatus.CONFLICTED
        assert conflicted.conflict_paths == ("out.txt",)
        assert (tmp_path / "out.txt").read_text() == "theirs"
        assert app._session_fork.fork_workspaces.get("child") is not None

        (tmp_path / "out.txt").unlink()
        published = await app.publish_fork_workspace("child", change_set_digest=digest)
        assert published.status is ForkWorkspacePublicationStatus.COMMITTED
        assert (tmp_path / "out.txt").read_text() == "kept"
        assert await app.list_fork_workspace_branches() == ()
        with pytest.raises(ForkWorkspaceUnavailable):
            await _resume(app, "child")

    asyncio.run(scenario())


def test_discard_leaves_the_source_and_frees_the_slot(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "dropped")
        workspace = app._environment_registry.get("local").environment.workspace  # type: ignore[union-attr]
        await _collect(app.fork_session(_fork("child")))
        await _resume(app, "child")

        discarded = await app.discard_fork_workspace("child")

        assert discarded.active is False and _active(workspace) == 0
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]
        with pytest.raises(KeyError):
            await app.read_fork_workspace_changes("child")
        with pytest.raises(ForkWorkspaceUnavailable):
            await _resume(app, "child")

    asyncio.run(scenario())


@pytest.mark.parametrize("running", ["child", "grandchild"])
def test_publish_and_discard_wait_for_every_run_on_the_branch(tmp_path, running) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "pending")
        await _collect(app.fork_session(_fork("child")))
        await _collect(
            app.fork_session(ForkSessionRequest(source_session_id="child", session_id="grandchild"))
        )
        changes = await app.read_fork_workspace_changes("child")
        stream = app.resume(
            ResumeRequest(session_id=running, messages=[Message.text("user", "go")])
        )
        await _until_bound(app, stream)
        assert (await app.session_store.load(running)).status is SessionStatus.RUNNING  # type: ignore[union-attr]

        with pytest.raises(RuntimeError, match="running on its branch"):
            await app.publish_fork_workspace("child", change_set_digest=changes.change_set_digest)
        with pytest.raises(RuntimeError, match="running on its branch"):
            await app.discard_fork_workspace("child")
        assert app._session_fork.fork_workspaces.get("child").active  # type: ignore[union-attr]
        await stream.aclose()

    asyncio.run(scenario())


def test_cli_tables_escape_control_characters_in_fork_paths(tmp_path, capsys, monkeypatch) -> None:
    hostile = "\x1b]0;title\x07\x1b[2Jout.txt"
    app = asyncio.run(_app(InMemorySessionStore(), tmp_path))
    server = create_server(
        app, config=ServerConfig.protected(BasicAuth(username="operator", password="s3cret-pass"))
    )
    monkeypatch.setenv("CAYU_API_AUTHORIZATION", "Basic b3BlcmF0b3I6czNjcmV0LXBhc3M=")
    with TestClient(server, base_url="http://127.0.0.1") as client:
        monkeypatch.setattr(client, "close", lambda: None)
        monkeypatch.setattr("cayu.cli._cloud_agent_api.httpx.Client", lambda **_: client)
        portal = client.portal
        assert portal is not None
        portal.call(lambda: _collect(app.fork_session(_fork("child"))))
        branch = app._session_fork.fork_workspaces.get("child").branch  # type: ignore[union-attr]
        portal.call(branch.write_bytes, hostile, b"fork")
        (tmp_path / hostile).write_text("source")
        target = ["--server-url", "http://127.0.0.1/"]

        assert main(["session", "workspace", "changes", "child", *target, "--json"]) == 0
        digest = json.loads(capsys.readouterr().out)["change_set_digest"]
        assert main(["session", "workspace", "changes", "child", *target]) == 0
        assert main(["session", "workspace", "publish", "child", "--digest", digest, *target]) == 1
        printed = capsys.readouterr().out
        assert "conflict:" in printed and "\x1b" not in printed and "\x07" not in printed


@pytest.mark.parametrize("operation", ["publish", "discard"])
def test_a_run_starting_while_the_branch_closes_is_refused(tmp_path, operation) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "late")
        await _collect(app.fork_session(_fork("child")))
        digest = (await app.read_fork_workspace_changes("child")).change_set_digest
        registry = app._session_fork.fork_workspaces
        entered, finish = asyncio.Event(), asyncio.Event()
        branch = registry.get("child").branch  # type: ignore[union-attr]
        held = branch.publish if operation == "publish" else branch.rollback

        async def slow(*args):
            entered.set()
            await finish.wait()
            return await held(*args)

        setattr(branch, operation if operation == "publish" else "rollback", slow)
        closing = asyncio.create_task(
            app.publish_fork_workspace("child", change_set_digest=digest)
            if operation == "publish"
            else app.discard_fork_workspace("child")
        )
        await entered.wait()

        with pytest.raises(ForkWorkspaceUnavailable):
            await _resume(app, "child")
        finish.set()
        await closing
        assert registry.get("child") is None

    asyncio.run(scenario())


def test_a_use_ends_however_the_stream_ends(tmp_path) -> None:
    async def scenario() -> None:
        app = await _app(InMemorySessionStore(), tmp_path, "first", "second")
        await _collect(app.fork_session(_fork("child")))
        await _collect(app.fork_session(_fork("other")))
        registry = app._session_fork.fork_workspaces

        def resume(session_id: str = "child"):
            return app.resume(
                ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")])
            )

        never_iterated = resume()
        assert registry._bound == {}
        await never_iterated.aclose()

        abandoned = resume()
        await _until_bound(app, abandoned)
        assert registry._bound == {"child": "child"}
        del abandoned
        gc.collect()
        # The loop's async-generator finalizer closes it in a task of its own.
        for _ in range(500):
            if not registry._bound:
                break
            await asyncio.sleep(0.01)
        assert registry._bound == {}

        closed_elsewhere = resume("other")
        await _until_bound(app, closed_elsewhere)
        assert registry._bound == {"other": "other"}
        await asyncio.create_task(closed_elsewhere.aclose())
        assert registry._bound == {}

        digest = (await app.read_fork_workspace_changes("child")).change_set_digest
        published = await app.publish_fork_workspace("child", change_set_digest=digest)
        assert published.status is ForkWorkspacePublicationStatus.COMMITTED

    asyncio.run(scenario())


def test_a_background_subagent_on_the_branch_holds_it_open(tmp_path) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    class _Block(Tool):
        spec = ToolSpec(
            name="block",
            effect=ToolEffect.IDEMPOTENT,
            parallel_safe=False,
            workspace_mutation=True,
            input_schema={"type": "object"},
        )

        async def run(self, ctx, args):
            started.set()
            await release.wait()
            await ctx.workspace.write_bytes("helper.txt", b"helper")
            return ToolResult(content="written")

    async def scenario() -> None:
        (tmp_path / "seed.txt").write_text("seed")
        app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [
                    [ModelStreamEvent.text_delta("source"), ModelStreamEvent.completed()],
                    [
                        ModelStreamEvent.tool_call(
                            id="s1", name="subagent", arguments={"agent": "helper", "task": "go"}
                        ),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ],
                    [ModelStreamEvent.text_delta("lead done"), ModelStreamEvent.completed()],
                ]
            ),
            default=True,
        )
        app.register_provider(
            ScriptedModelProvider(
                [
                    [
                        ModelStreamEvent.tool_call(id="b1", name="block", arguments={}),
                        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                    ],
                    [ModelStreamEvent.text_delta("helper done"), ModelStreamEvent.completed()],
                ],
                name="helper-provider",
            )
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                workspace=LocalWorkspace(tmp_path, workspace_id="workspace"),
                binding=DeterministicWorkspaceBinding(),
            ),
            default=True,
        )
        background = SubagentSpec(agent_name="helper", mode=SubagentExecutionMode.BACKGROUND)
        app.register_agent(
            AgentSpec(name="lead", model="scripted-model"),
            tools=[SubagentTool(app, agents={"helper": background})],
        )
        app.register_agent(
            AgentSpec(name="helper", model="scripted-model", provider_name="helper-provider"),
            tools=[_Block()],
        )
        await _collect(
            app.run(
                RunRequest(
                    session_id="source", agent_name="lead", messages=[Message.text("user", "go")]
                )
            )
        )
        await _collect(app.fork_session(_fork("child")))
        registry = app._session_fork.fork_workspaces

        await _resume(app, "child")
        await asyncio.wait_for(started.wait(), 10)
        assert set(registry._bound.values()) == {"child"}
        digest = (await app.read_fork_workspace_changes("child")).change_set_digest
        with pytest.raises(RuntimeError, match="running on its branch"):
            await app.publish_fork_workspace("child", change_set_digest=digest)
        with pytest.raises(RuntimeError, match="running on its branch"):
            await app.discard_fork_workspace("child")

        release.set()
        for _ in range(500):
            if not registry._bound:
                break
            await asyncio.sleep(0.01)
        assert registry._bound == {}
        branch = registry.get("child").branch  # type: ignore[union-attr]
        assert (await branch.read_bytes("helper.txt")).content == b"helper"
        assert sorted(path.name for path in tmp_path.iterdir()) == ["seed.txt"]
        await app.discard_fork_workspace("child")

    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["completed", "failed", "interrupted"])
def test_the_bind_use_ends_with_the_run(tmp_path, outcome) -> None:
    async def scenario() -> None:
        values = () if outcome == "failed" else ("written",)  # no scripted turn left: fails
        policy = AlwaysRequireApprovalToolPolicy() if outcome == "interrupted" else None
        app = await _app(InMemorySessionStore(), tmp_path, *values, tool_policy=policy)
        await _collect(app.fork_session(_fork("child")))

        events = await _resume(app, "child")

        terminal = {
            "completed": EventType.SESSION_COMPLETED,
            "failed": EventType.SESSION_FAILED,
            "interrupted": EventType.SESSION_INTERRUPTED,
        }[outcome]
        assert any(event.type is terminal for event in events)
        assert app._session_fork.fork_workspaces._bound == {}
        await app.discard_fork_workspace("child")

    asyncio.run(scenario())
