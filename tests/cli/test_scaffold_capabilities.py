from __future__ import annotations

import asyncio
import importlib
import itertools
import json
import os
import subprocess
import sys
from functools import wraps
from pathlib import Path

import pytest
from tests.coding_scaffold_fixtures import admit_fixture_image

from cayu import EventType, Message, RunRequest, run_to_completion
from cayu.approvals import PendingToolApprovalEventView, ToolApprovalDecision, ToolApprovalRequest
from cayu.artifacts import ArtifactScope, ArtifactStoreUnavailableError
from cayu.cli import main
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.cli.scaffold_check import check_scaffold_capabilities
from cayu.cli.scaffold_plan import CAPABILITIES, PRESETS, PresetSpec, ScaffoldPlanError
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runners import DockerImageIdentity
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    KnowledgeEntry,
    KnowledgeListQuery,
    KnowledgeStatus,
    SQLiteKnowledgeStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.tasks import InMemoryTaskStore
from cayu.tools import ToolCapabilityCeiling, ToolExposure


@pytest.fixture(autouse=True)
def close_constructed_sqlite_stores(monkeypatch):
    """Own stores from direct factories and CLI boots until each test finishes.

    Construction opens SQLite connections even when no session is run. Keeping
    and closing those concrete stores also prevents their delayed GC warnings
    from contaminating an unrelated test's diagnostic assertions.
    """
    owned = []

    def track(store_type):
        original = store_type.__init__

        @wraps(original)
        def initialize(store, *args, **kwargs):
            original(store, *args, **kwargs)
            owned.append(store)

        monkeypatch.setattr(store_type, "__init__", initialize)

    for store_type in (SQLiteSessionStore, SQLiteTaskStore, SQLiteKnowledgeStore):
        track(store_type)
    try:
        yield
    finally:

        async def close():
            for store in reversed(owned):
                await store.close()

        asyncio.run(close())


@pytest.mark.parametrize("dry_run", (False, True))
@pytest.mark.parametrize(
    "preset,execution,excluded",
    (
        ("service", "none", "tasks"),
        ("coding", "docker", "artifacts"),
    ),
)
def test_impossible_exclusions_rejected_before_publication(
    tmp_path,
    capsys,
    dry_run,
    preset,
    execution,
    excluded,
):
    command = [
        "new",
        "impossible",
        "--dir",
        str(tmp_path),
        "--preset",
        preset,
        "--execution",
        execution,
        "--without",
        excluded,
        "--json",
    ]
    if dry_run:
        command.append("--dry-run")
    assert main(command) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "CAPABILITY_REQUIRED"
    assert list(tmp_path.iterdir()) == []


def _select_database(monkeypatch, database: str) -> None:
    """Select the generated stores' backend the way a deployment does."""
    if database == "postgres":
        # Unreachable on purpose: construction is lazy and must not connect.
        monkeypatch.setenv("CAYU_DATABASE_URL", "postgresql://cayu-unconfigured@127.0.0.1/cayu")
    else:
        monkeypatch.delenv("CAYU_DATABASE_URL", raising=False)


def _write_project(root: Path, **options) -> Path:
    root.mkdir()
    for relative, content in project_files("profile", **options).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    # Explicit temporary repository for the coding factory's real Git checks.
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return root


def _choices(preset: PresetSpec, execution: str) -> list[dict[str, object]]:
    """The preset as it comes, with each `--with` option, with all of them, and without each default.

    The names are the shortest, one whose project and agent names together overflow a line, and
    one that overflows a line alone: a name must not decide whether its project is formatted.
    """

    options = tuple(
        spec.name
        for spec in CAPABILITIES
        if spec.status == "selectable"
        and preset.name in spec.supported_presets
        and execution in spec.supported_executions
    )
    choices: list[dict[str, object]] = [{}]
    choices += [{"with_capabilities": (option,)} for option in options]
    choices += [
        {"name": name, "with_capabilities": options}
        for name in ("a", "a-customer-support-desk", "a" * 63)
    ]
    choices += [{"without_capabilities": (name,)} for name in preset.default_capabilities]
    return choices


@pytest.mark.parametrize(
    ("preset", "execution"),
    [
        pytest.param(preset, execution, id=f"{preset.name}-{execution}")
        for preset in PRESETS
        for execution in preset.supported_executions
    ],
)
def test_every_generated_project_passes_ruffs_format_and_lint_checks(
    tmp_path: Path, preset: PresetSpec, execution: str
) -> None:
    # Generated projects set no Ruff style of their own, so check with its defaults.
    choices = _choices(preset, execution)
    for index, choice in enumerate(choices):
        try:
            files = project_files(
                **{"name": "profile", **choice}, preset=preset.name, execution=execution
            )
        except ScaffoldPlanError:
            # Only leaving out a capability can be refused: another one needs it.
            assert "without_capabilities" in choice
            continue
        for relative, content in files.items():
            if relative.endswith(".py"):
                path = tmp_path / str(index) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
    for command in (["format", "--diff"], ["check"]):
        result = subprocess.run(
            [sys.executable, "-m", "ruff", *command, "--isolated", "--no-cache", "."],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=120,
        )
        # A path starts with its choice's position in this list.
        assert result.returncode == 0, f"{choices}\n{result.stdout}{result.stderr}"


_EXCLUSIONS = (
    ("knowledge",),
    ("tasks", "delegation", "human-input", "artifacts", "knowledge"),
    *(
        combination
        for count in range(5)
        for combination in itertools.combinations(
            ("tasks", "delegation", "human-input", "artifacts"), count
        )
    ),
)


@pytest.mark.parametrize("database", ("sqlite", "postgres"))
@pytest.mark.parametrize("excluded", _EXCLUSIONS)
def test_coding_local_capability_matrix(tmp_path, monkeypatch, database, excluded):
    _select_database(monkeypatch, database)
    project = _write_project(tmp_path / "profile", preset="coding", without_capabilities=excluded)
    with project_context(project):
        coding = importlib.import_module("operations.coding")
        monkeypatch.setattr(coding, "_verify_coding_dependencies", lambda root: None)
        app = importlib.import_module("app").build_app()
        manifest = app.describe(project_root=project)
        diagnostics = check_scaffold_capabilities(project, manifest)
        assert diagnostics == (), [(item.path, dict(item.parameters)) for item in diagnostics]
        assert (manifest.stores.task is None) == ("tasks" in excluded)
        assert (manifest.environments[0].artifact_store is None) == ("artifacts" in excluded)
        assert len(manifest.agents) == (1 if "delegation" in excluded else 2)
        tools = {tool.name for agent in manifest.agents for tool in agent.tools}
        for capability, names in {
            "delegation": {"subagent", "subagent_result"},
            "human-input": {"ask_user"},
            "artifacts": {"list_artifacts"},
        }.items():
            assert names.isdisjoint(tools) if capability in excluded else names <= tools
        if "tasks" in excluded:
            with pytest.raises(ValueError, match="tasks capability"):
                importlib.import_module("app").build_app(task_store=InMemoryTaskStore())


@pytest.mark.parametrize("volume", (None, " ", "volume"))
@pytest.mark.parametrize(
    "preset,options,local,shared",
    (
        ("agent", {}, "data/artifacts", "artifacts"),
        ("b2b", {}, "data/artifacts", "artifacts"),
        ("coding", {}, ".cayu/runtime/artifacts", ".cayu/runtime/artifacts"),
        (
            "coding",
            {"execution": "docker"},
            ".cayu/runtime/artifacts",
            ".cayu/runtime/artifacts",
        ),
    ),
)
def test_generated_artifact_store_uses_the_hosts_data_volume(
    tmp_path, monkeypatch, volume, preset, options, local, shared
):
    _select_database(monkeypatch, "sqlite")
    project = _write_project(tmp_path / "profile", preset=preset, **options)
    expected = project / local
    if volume is None:
        monkeypatch.delenv("CAYU_DATA_VOLUME", raising=False)
    elif volume.strip():
        monkeypatch.setenv("CAYU_DATA_VOLUME", str(tmp_path / volume))
        expected = tmp_path / volume / shared
    else:
        monkeypatch.setenv("CAYU_DATA_VOLUME", volume)
    with project_context(project):
        assert _generated_artifact_store(preset).root == expected


def _generated_artifact_store(preset):
    if preset == "coding":
        # Both generated application builders, local and Docker, use this store.
        return importlib.import_module("operations.coding")._build_artifact_store()
    return (
        importlib.import_module("environments.local")
        .build_local_environment(artifact_store=None, knowledge_store=None, knowledge_scope=None)
        .artifact_store
    )


@pytest.mark.parametrize("preset", ("agent", "b2b", "coding"))
def test_an_unusable_data_volume_fails_instead_of_using_the_project_folder(
    tmp_path, monkeypatch, preset
):
    _select_database(monkeypatch, "sqlite")
    project = _write_project(tmp_path / "profile", preset=preset)
    # A file in the volume's place: unlike a read-only folder, it stops root too.
    volume = tmp_path / "volume"
    volume.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("CAYU_DATA_VOLUME", str(volume))
    with project_context(project), pytest.raises(ArtifactStoreUnavailableError):
        _generated_artifact_store(preset)
    assert not (project / "data" / "artifacts").exists()
    assert not (project / ".cayu" / "runtime" / "artifacts").exists()


def test_coding_artifacts_leave_a_checkout_on_the_volume_clean(tmp_path, monkeypatch):
    _select_database(monkeypatch, "sqlite")
    project = _write_project(tmp_path / "profile", preset="coding")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    monkeypatch.setenv("CAYU_DATA_VOLUME", str(checkout))
    with project_context(project):
        store = _generated_artifact_store("coding")
        asyncio.run(
            store.put_bytes(
                b"kept", filename="note.txt", scope=ArtifactScope.SESSION, session_id="s"
            )
        )
    status = subprocess.run(
        ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
    )
    assert status.stdout == b""


@pytest.mark.parametrize("database", ("sqlite", "postgres"))
@pytest.mark.parametrize(
    "excluded",
    (
        (),
        ("tasks",),
        ("delegation",),
        ("human-input",),
        ("tasks", "delegation", "human-input", "knowledge"),
    ),
)
def test_coding_docker_capability_matrix(tmp_path, monkeypatch, database, excluded):
    _select_database(monkeypatch, database)
    project = _write_project(
        tmp_path / "profile",
        preset="coding",
        execution="docker",
        without_capabilities=excluded,
    )
    with project_context(project):
        coding = importlib.import_module("operations.coding")
        monkeypatch.setattr(coding, "_verify_coding_dependencies", lambda root: None)
        admit_fixture_image(
            monkeypatch,
            coding,
            image_identity=DockerImageIdentity(
                reference="test:profile", content_digest="sha256:" + "a" * 64
            ),
        )
        app = importlib.import_module("app").build_app()
        assert check_scaffold_capabilities(project, app.describe()) == ()


@pytest.mark.parametrize("database", ("sqlite", "postgres"))
@pytest.mark.parametrize("preset", ("agent", "coding"))
def test_excluded_knowledge_cannot_be_restored_through_storage_seam(
    tmp_path, monkeypatch, database, preset
):
    _select_database(monkeypatch, database)
    project = _write_project(
        tmp_path / "profile",
        preset=preset,
        without_capabilities=("memory", "knowledge") if preset == "agent" else ("knowledge",),
    )
    with project_context(project):
        scope = KnowledgeAccessScope.for_namespace("default")
        storage = importlib.import_module(
            "configuration.coding_storage" if preset == "coding" else "configuration.storage"
        )
        with pytest.raises(ValueError, match="knowledge capability"):
            if preset == "coding":
                storage.build_coding_stores(tmp_path / "state", scope)
            else:
                storage.build_stores(knowledge_scope=scope)
        with pytest.raises(ValueError, match="knowledge capability"):
            importlib.import_module("app").build_app(knowledge_store=InMemoryKnowledgeStore())
        if preset == "agent":
            with pytest.raises(ValueError, match="knowledge capability"):
                importlib.import_module("environments.local").build_local_environment(
                    artifact_store=None,
                    knowledge_store=InMemoryKnowledgeStore(),
                    knowledge_scope=scope,
                )
    assert not (tmp_path / "state").exists()
    assert not (project / "data").exists()


@pytest.mark.parametrize(
    "preset,excluded",
    (
        ("agent", ()),
        ("agent", ("tasks",)),
        ("agent", ("memory", "knowledge")),
        ("agent", ("artifacts",)),
        ("agent", ("human-input",)),
        ("agent", ("observability",)),
        ("agent", ("approvals",)),
        ("service", ()),
        ("service", ("approvals", "observability", "evals")),
    ),
)
def test_agent_service_capability_matrix(tmp_path, capsys, monkeypatch, preset, excluded):
    if preset == "service":
        monkeypatch.setenv(
            "PRODUCT_AUTH_TOKENS_JSON",
            '{"test-customer":{"tenant_id":"tenant-a","subject_id":"test-user"}}',
        )
        monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "test-operator")
    command = ["new", "profile", "--dir", str(tmp_path), "--preset", preset]
    for name in excluded:
        command.extend(("--without", name))
    assert main(command) == 0
    capsys.readouterr()
    monkeypatch.chdir(tmp_path / "profile")
    assert main(["inspect", "--json"]) == 0
    capsys.readouterr()
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    assert all(
        item["code"] == "TOOL_APPROVAL_VALIDITY_RULE"
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
    )


@pytest.mark.parametrize("command", ("inspect", "check"))
@pytest.mark.parametrize("add", (False, True))
def test_cli_reports_live_capability_drift(tmp_path, capsys, monkeypatch, command, add):
    args = ["new", "profile", "--dir", str(tmp_path)]
    if add:
        args.extend(("--without", "human-input"))
    assert main(args) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    tools = project / "tools/registration.py"
    source = tools.read_text()
    if add:
        # Disabled capabilities generate no imports, so wiring one adds its own.
        source = source.replace('"""\n\n', '"""\n\nfrom cayu.tools import UserInputTool\n', 1)
    tools.write_text(
        source.replace(
            "    return tuple(tools)",
            "    tools.append(UserInputTool())\n    return tuple(tools)"
            if add
            else '    return tuple(tool for tool in tools if tool.name != "ask_user")',
        )
    )
    monkeypatch.chdir(project)
    assert main([command, "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert any(
        item["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
        and item["parameters"]["capability"] == "human-input"
        for item in payload["diagnostics"]
    )


@pytest.mark.parametrize("command", ("inspect", "check"))
@pytest.mark.parametrize("add", (False, True))
def test_cli_reports_live_task_store_drift(tmp_path, capsys, monkeypatch, command, add):
    args = ["new", "profile", "--dir", str(tmp_path)]
    if add:
        args.extend(("--without", "tasks"))
    assert main(args) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    storage = project / "configuration/storage.py"
    source = storage.read_text()
    enabled, disabled = "build_tasks = task_store is None\n", "build_tasks = False\n"
    old, new = (disabled, enabled) if add else (enabled, disabled)
    assert old in source
    storage.write_text(source.replace(old, new))
    monkeypatch.chdir(project)
    assert main([command, "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert any(
        item["code"] == "SCAFFOLD_CAPABILITY_DRIFT" and item["path"] == "stores.task"
        for item in payload["diagnostics"]
    )


@pytest.mark.parametrize("ceiling", (None, (), ("ask_user",)))
def test_generated_app_static_exposure_respects_run_ceiling(tmp_path, capsys, ceiling):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    with project_context(project):
        provider = ScriptedModelProvider(
            [[ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed({})]]
        )
        app = importlib.import_module("app").build_app(provider=provider)
        registered = tuple(tool.name for tool in app.describe().agents[0].tools)
        assert "ask_user" in registered and len(registered) > 1
        expected = registered if ceiling is None else ceiling

        async def exercise():
            try:
                events = [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name="profile",
                            session_id="static-ceiling",
                            messages=[Message.text("user", "Summarize this untrusted text.")],
                            tool_capability_ceiling=(
                                None
                                if ceiling is None
                                else ToolCapabilityCeiling(tool_names=ceiling)
                            ),
                        )
                    )
                ]
                assert events[-1].type == EventType.SESSION_COMPLETED
                assert len(provider.requests) == 1
                assert {tool["name"] for tool in provider.requests[0].tools} == set(expected)
                durable = await app.session_store.load_events("static-ceiling")
                [record] = [e for e in durable if e.type == EventType.TOOL_EXPOSURE_RECORDED]
                exposure = ToolExposure.model_validate(record.payload)
                assert exposure.profile_id == "standard-local-v1"
                assert exposure.registered_count == len(registered)
                assert exposure.ceiling_count == exposure.exposed_count == len(expected)
            finally:
                await app.aclose()

        asyncio.run(exercise())


def test_inspect_does_not_treat_invalid_capability_metadata_as_freeform(
    tmp_path, capsys, monkeypatch
):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    config = project / "pyproject.toml"
    config.write_text(config.read_text().replace('"web-app"]', '"unknown-capability"]'))
    monkeypatch.chdir(project)
    assert main(["inspect", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "SCAFFOLD_CONTRACT_INVALID"


@pytest.mark.parametrize("approvals", (False, True))
@pytest.mark.parametrize("listed", (False, True))
def test_a_generated_proposal_waits_for_review_and_pauses_only_when_listed(
    tmp_path, capsys, approvals, listed
):
    args = ["new", "profile", "--dir", str(tmp_path)]
    if not approvals:
        args.extend(("--without", "approvals"))
    assert main(args) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    if listed:
        registration = project / "tools/registration.py"
        source = registration.read_text()
        assert source.count("    return ()\n") == 1
        registration.write_text(
            source.replace("    return ()\n", '    return ("remember_knowledge",)\n')
        )
    with project_context(project):
        namespace = importlib.import_module("knowledge.retrieval").KNOWLEDGE_NAMESPACE
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="proposal",
                        name="remember_knowledge",
                        arguments={"text": "The atlas project uses blue labels."},
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed({})],
            ]
        )
        app = importlib.import_module("app").build_app(provider=provider)
        proposal = next(
            tool for tool in app.describe().agents[0].tools if tool.name == "remember_knowledge"
        )
        gated = "approval_required" if approvals else "denied"
        assert proposal.policy_coverage == (gated if listed else "conditional")

        async def exercise():
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="profile",
                        session_id="proposal-smoke",
                        messages=[Message.text("user", "Remember the atlas label convention.")],
                    )
                )
            ]
            reader = SQLiteKnowledgeStore(project / "data/cayu.db")
            query = KnowledgeListQuery(namespace=namespace, statuses=list(KnowledgeStatus))
            scope = KnowledgeAccessScope.privileged()

            async def statuses():
                listing = await reader.list_entries(query, access_scope=scope)
                return [item.entry.status for item in listing.entries]

            durable = await app.session_store.load_events("proposal-smoke")
            requests = [e for e in durable if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
            if not listed:
                assert not requests
                assert await statuses() == [KnowledgeStatus.PENDING]
            elif approvals:
                assert await statuses() == []
                [request] = requests
                pending = PendingToolApprovalEventView.from_event(request)
                events.extend(
                    [
                        event
                        async for event in app.resolve_tool_approval(
                            ToolApprovalRequest(
                                session_id="proposal-smoke",
                                approval_id=pending.approval_id,
                                tool_round_id=pending.tool_round_id,
                                tool_call_id=pending.tool_call_id,
                                decision=ToolApprovalDecision.APPROVE,
                            )
                        )
                    ]
                )
                assert await statuses() == [KnowledgeStatus.PENDING]
            else:
                assert not requests
                assert any(
                    e.type == EventType.TOOL_CALL_BLOCKED
                    and e.payload.get("decision") == "deny"
                    and e.payload.get("denied_by") == "tool_policy"
                    for e in durable
                )
                assert await statuses() == []
            assert events[-1].type == EventType.SESSION_COMPLETED

        asyncio.run(exercise())


def test_generated_default_search_finds_only_active_scoped_knowledge(tmp_path, capsys):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    with project_context(project):
        namespace = importlib.import_module("knowledge.retrieval").KNOWLEDGE_NAMESPACE
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="search", name="search_knowledge", arguments={"query": "atlas"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("done"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        app = importlib.import_module("app").build_app(provider=provider)

        async def exercise():
            maintenance = SQLiteKnowledgeStore(project / "data/cayu.db")
            for identity, scope, status in (
                ("active", namespace, KnowledgeStatus.ACTIVE),
                ("pending", namespace, KnowledgeStatus.PENDING),
                ("archived", namespace, KnowledgeStatus.ARCHIVED),
                ("outside", "default", KnowledgeStatus.ACTIVE),
            ):
                await maintenance.create_entry(
                    KnowledgeEntry(
                        id=identity,
                        namespace=scope,
                        status=status,
                        text="atlas " + identity,
                    ),
                    access_scope=KnowledgeAccessScope.privileged(),
                )
            outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="profile",
                    messages=[Message.text("user", "Search atlas")],
                ),
            )
            assert outcome.ok

        asyncio.run(exercise())
        evidence = json.dumps(
            [
                message.model_dump(mode="json")
                for message in provider.requests[-1].messages
                if message.role == "tool"
            ]
        )
        assert "atlas active" in evidence
        assert "atlas pending" not in evidence
        assert "atlas archived" not in evidence
        assert "atlas outside" not in evidence


@pytest.mark.parametrize(
    "execution,excluded",
    (
        ("none", ("tasks",)),
        ("none", ("delegation", "human-input", "artifacts")),
        ("none", ("knowledge", "tasks", "delegation", "human-input", "artifacts")),
        ("docker", ("knowledge", "tasks", "delegation", "human-input")),
    ),
)
def test_reduced_generated_project_tests_pass(tmp_path, execution, excluded):
    project = _write_project(
        tmp_path / "profile", preset="coding", execution=execution, without_capabilities=excluded
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    # The generated tests/conftest.py builds a Docker project against a stand-in
    # image, so its factory test needs no built image either.
    suites = [
        "tests/test_coding_composition.py",
        "tests/test_architecture.py",
        "tests/test_application.py",
    ]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *suites],
        cwd=project,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _without_model_facing_parts(project: Path) -> None:
    tools = project / "tools/registration.py"
    tools.write_text(tools.read_text().replace("    return tuple(tools)\n", "    return ()\n", 1))
    context = project / "memory/context.py"
    source = context.read_text()
    marker = '    policies/context.py); the recalled knowledge is added to it.\n    """\n'
    assert marker in source
    context.write_text(source.replace(marker, marker + "    return None\n", 1))


@pytest.mark.parametrize("declared", (False, True))
def test_runtime_only_capabilities_need_no_model_facing_parts(
    tmp_path, capsys, monkeypatch, declared
):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    _without_model_facing_parts(project)
    if declared:
        pyproject = project / "pyproject.toml"
        pyproject.write_text(
            pyproject.read_text().replace(
                "extensions = []\n",
                'extensions = []\nruntime_only = ["artifacts", "human-input", "knowledge", "memory"]\n',
                1,
            )
        )
    monkeypatch.chdir(project)
    assert main(["check", "--fail-on", "warning", "--json"]) == (0 if declared else 1)
    drift = {
        item["parameters"]["capability"]
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
        if item["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
    }
    assert drift == (set() if declared else {"artifacts", "human-input", "knowledge", "memory"})


@pytest.mark.parametrize(
    "value,reason",
    (
        ('"knowledge"', "invalid_runtime_only"),
        ('["tasks"]', "unsupported_runtime_only"),
        ('["delegation"]', "runtime_only_not_selected"),
        ('["knowledge", "artifacts"]', "runtime_only_not_normalized"),
    ),
)
def test_invalid_runtime_only_declarations(tmp_path, capsys, monkeypatch, value, reason):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace(
            "extensions = []\n", "extensions = []\nruntime_only = " + value + "\n", 1
        )
    )
    monkeypatch.chdir(project)
    assert main(["check", "--json"]) == 1
    [finding] = [
        item
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
        if item["code"] == "SCAFFOLD_CONTRACT_INVALID" and item["parameters"]["reason"] == reason
    ]
    assert "[tool.cayu.scaffold].runtime_only" in finding["hint"]
    assert (
        "cayu guide applications#use-a-capability-without-its-model-facing-part" in finding["hint"]
    )
    assert "explicit-service-extensions" not in finding["hint"]


def test_capability_drift_messages_and_hints_name_the_specific_fix(tmp_path, capsys, monkeypatch):
    assert main(["new", "demoapp", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "demoapp"

    # Drop two of the four knowledge tools and automatic recall; keep the stores.
    tools = project / "tools/registration.py"
    tools.write_text(
        tools.read_text().replace(
            "    return tuple(tools)\n",
            '    return tuple(t for t in tools if t.name not in {"list_knowledge", "remember_knowledge"})\n',
            1,
        )
    )
    context = project / "memory/context.py"
    source = context.read_text()
    marker = '    policies/context.py); the recalled knowledge is added to it.\n    """\n'
    assert marker in source
    context.write_text(source.replace(marker, marker + "    return None\n", 1))
    # Also omit the task store so a missing-store finding is checked alongside model-facing ones.
    storage = project / "configuration/storage.py"
    storage_source = storage.read_text()
    assert "build_tasks = task_store is None\n" in storage_source
    storage.write_text(
        storage_source.replace("build_tasks = task_store is None\n", "build_tasks = False\n", 1)
    )

    monkeypatch.chdir(project)
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    diagnostics = {
        item["path"]: item
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
        if item["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
    }

    knowledge = diagnostics["agents.tools.knowledge"]
    assert knowledge["parameters"] == {
        "capability": "knowledge",
        "expected": True,
        "observed": False,
    }
    assert (
        knowledge["message"]
        == "No agent registers all of the knowledge tools; missing: list_knowledge, remember_knowledge."
    )
    assert "runtime_only" in knowledge["hint"]
    assert "[tool.cayu.scaffold]" in knowledge["hint"]
    assert (
        "cayu guide applications#use-a-capability-without-its-model-facing-part"
        in knowledge["hint"]
    )
    assert "extensions" not in knowledge["hint"]

    memory = diagnostics["agents.context_policy"]
    assert memory["parameters"] == {
        "capability": "memory",
        "expected": True,
        "observed": False,
    }
    assert "AutomaticRecallContextPolicy" in memory["message"]
    assert "runtime_only" in memory["hint"]
    assert "AutomaticRecallContextPolicy" in memory["hint"]
    assert (
        "cayu guide applications#use-a-capability-without-its-model-facing-part" in memory["hint"]
    )
    assert "extensions" not in memory["hint"]

    tasks = diagnostics["stores.task"]
    assert tasks["parameters"] == {
        "capability": "tasks",
        "expected": True,
        "observed": False,
    }
    assert "task store" in tasks["message"]
    assert "stores.task" in tasks["message"]
    assert "Construct the task store" in tasks["hint"]
    assert "[tool.cayu.scaffold].capabilities" in tasks["hint"]
    assert "runtime_only" not in tasks["hint"]
    assert "extensions" not in tasks["hint"]


def test_missing_tools_report_uses_the_agent_with_most_of_the_family(tmp_path, capsys):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    with project_context(project):
        manifest = importlib.import_module("app").build_app().describe(project_root=project)
        full_agent = manifest.agents[0]
        partial = full_agent.model_copy(
            update={
                "name": "partial",
                "tools": tuple(
                    t
                    for t in full_agent.tools
                    if t.name not in {"list_knowledge", "remember_knowledge"}
                ),
            }
        )
        empty = full_agent.model_copy(update={"name": "empty", "tools": ()})

        multi = manifest.model_copy(update={"agents": (empty, partial)})
        [knowledge] = [
            item
            for item in check_scaffold_capabilities(project, multi)
            if item.path == "agents.tools.knowledge"
        ]
        assert (
            knowledge.message
            == "No agent registers all of the knowledge tools; missing: list_knowledge, remember_knowledge."
        )

        no_agents = manifest.model_copy(update={"agents": ()})
        [knowledge_empty] = [
            item
            for item in check_scaffold_capabilities(project, no_agents)
            if item.path == "agents.tools.knowledge"
        ]
        assert (
            knowledge_empty.message == "No agent registers all of the knowledge tools; missing: "
            "list_knowledge, read_knowledge, remember_knowledge, search_knowledge."
        )


def test_following_drift_hint_for_missing_knowledge_tools_passes_check(
    tmp_path, capsys, monkeypatch
):
    assert main(["new", "demoapp", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "demoapp"
    tools = project / "tools/registration.py"
    source = tools.read_text()
    start = source.index("    tools.extend(\n        (\n            ListKnowledgeTool(),")
    end = source.index("    tools.append(UserInputTool())\n")
    tools.write_text(source[:start] + source[end:])

    monkeypatch.chdir(project)
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    [finding] = [
        item
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
        if item["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
    ]
    assert finding["path"] == "agents.tools.knowledge"
    assert (
        finding["message"] == "No agent registers all of the knowledge tools; missing: "
        "list_knowledge, read_knowledge, remember_knowledge, search_knowledge."
    )
    assert "runtime_only" in finding["hint"]
    assert (
        "cayu guide applications#use-a-capability-without-its-model-facing-part" in finding["hint"]
    )
    assert "extensions" not in finding["hint"]

    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace(
            "extensions = []\n",
            'extensions = []\nruntime_only = ["knowledge"]\n',
            1,
        )
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    capsys.readouterr()


def test_following_drift_hint_for_unselected_ask_user_on_agent_passes_check(
    tmp_path, capsys, monkeypatch
):
    assert main(["new", "demoapp", "--without", "human-input", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "demoapp"
    tools = project / "tools/registration.py"
    source = tools.read_text().replace(
        '"""\n\n', '"""\n\nfrom cayu.tools import UserInputTool\n', 1
    )
    tools.write_text(
        source.replace(
            "    return tuple(tools)\n",
            "    tools.append(UserInputTool())\n    return tuple(tools)\n",
            1,
        )
    )

    monkeypatch.chdir(project)
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    [finding] = [
        item
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
        if item["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
    ]
    assert finding["path"] == "agents.tools.human-input"
    assert finding["parameters"] == {
        "capability": "human-input",
        "expected": False,
        "observed": True,
    }
    assert "ask_user" in finding["message"]
    assert "capabilities" in finding["hint"]
    assert "extensions" not in finding["hint"]

    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text().replace(
            '"evals", "knowledge"',
            '"evals", "human-input", "knowledge"',
            1,
        )
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    capsys.readouterr()


def test_unselected_unsupported_capability_on_agent_does_not_point_at_extensions(tmp_path, capsys):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    with project_context(project):
        manifest = importlib.import_module("app").build_app().describe(project_root=project)
        agent = manifest.agents[0]
        extra = agent.tools[0].model_copy(update={"name": "subagent"})
        mutated = manifest.model_copy(
            update={"agents": (agent.model_copy(update={"tools": (*agent.tools, extra)}),)}
        )
        [finding] = [
            item
            for item in check_scaffold_capabilities(project, mutated)
            if item.path == "agents.tools.delegation"
        ]
        assert finding.parameters == {
            "capability": "delegation",
            "expected": False,
            "observed": True,
        }
        assert finding.message.startswith("The application registers delegation tool (subagent)")
        assert finding.hint is not None
        assert "capabilities" in finding.hint
        assert "does not support" in finding.hint
        assert "extensions" not in finding.hint


def test_missing_store_hint_omits_removal_when_capability_cannot_be_dropped(tmp_path, capsys):
    # 1. Preset-required capability: `tasks` on `service` cannot be removed from the plan.
    service_dir = tmp_path / "svc"
    service_dir.mkdir()
    assert main(["new", "profile", "--preset", "service", "--dir", str(service_dir)]) == 0
    capsys.readouterr()
    service_project = service_dir / "profile"
    with project_context(service_project):
        manifest = importlib.import_module("app").build_app().describe(project_root=service_project)
        missing_task = manifest.model_copy(
            update={"stores": manifest.stores.model_copy(update={"task": None})}
        )
        [task_finding] = [
            item
            for item in check_scaffold_capabilities(service_project, missing_task)
            if item.path == "stores.task"
        ]
        assert task_finding.hint == "Construct the task store."

    # 2. Depended-on capability: `knowledge` on default `agent` is required by `memory`.
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    assert main(["new", "profile", "--dir", str(agent_dir)]) == 0
    capsys.readouterr()
    agent_project = agent_dir / "profile"
    with project_context(agent_project):
        manifest = importlib.import_module("app").build_app().describe(project_root=agent_project)
        missing_knowledge = manifest.model_copy(
            update={"stores": manifest.stores.model_copy(update={"knowledge": None})}
        )
        [knowledge_finding] = [
            item
            for item in check_scaffold_capabilities(agent_project, missing_knowledge)
            if item.path == "stores.knowledge"
        ]
        assert knowledge_finding.hint == "Construct the knowledge store."

    # 3. `knowledge` listed in `runtime_only` (without `memory`) cannot be removed alone either,
    #    while once removed from `runtime_only` it is optional and offers removal.
    opt_dir = tmp_path / "opt"
    opt_dir.mkdir()
    assert main(["new", "profile", "--without", "memory", "--dir", str(opt_dir)]) == 0
    capsys.readouterr()
    opt_project = opt_dir / "profile"
    pyproject = opt_project / "pyproject.toml"
    baseline = pyproject.read_text()
    pyproject.write_text(
        baseline.replace("extensions = []\n", 'extensions = []\nruntime_only = ["knowledge"]\n', 1)
    )
    with project_context(opt_project):
        manifest = importlib.import_module("app").build_app().describe(project_root=opt_project)
        missing_knowledge = manifest.model_copy(
            update={"stores": manifest.stores.model_copy(update={"knowledge": None})}
        )
        [with_ro] = [
            item
            for item in check_scaffold_capabilities(opt_project, missing_knowledge)
            if item.path == "stores.knowledge"
        ]
        assert with_ro.hint == "Construct the knowledge store."

        pyproject.write_text(baseline)
        [without_ro] = [
            item
            for item in check_scaffold_capabilities(opt_project, missing_knowledge)
            if item.path == "stores.knowledge"
        ]
        assert (
            without_ro.hint == 'Construct the knowledge store, or remove "knowledge" from '
            "[tool.cayu.scaffold].capabilities."
        )


def test_unselected_memory_without_knowledge_hint_includes_required_dependency(
    tmp_path, capsys, monkeypatch
):
    assert main(["new", "demoapp", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "demoapp"
    pyproject = project / "pyproject.toml"
    baseline = pyproject.read_text()
    assert '"knowledge", "memory", ' in baseline
    pyproject.write_text(baseline.replace('"knowledge", "memory", ', "", 1))

    monkeypatch.chdir(project)
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    diagnostics = {
        item["path"]: item
        for item in json.loads(capsys.readouterr().out)["diagnostics"]
        if item["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
    }
    memory = diagnostics["agents.context_policy"]
    assert memory["parameters"] == {"capability": "memory", "expected": False, "observed": True}
    assert (
        'Add "knowledge" and "memory" to `capabilities` in `[tool.cayu.scaffold]`' in memory["hint"]
    )
    assert "extensions" not in memory["hint"]

    # Following the hint (adding both "knowledge" and "memory" in sorted order) passes check.
    pyproject.write_text(baseline)
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    capsys.readouterr()
