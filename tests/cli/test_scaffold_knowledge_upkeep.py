"""Generated projects with the `knowledge` capability start with the upkeep preset on.

Each project is built, not only rendered: the check is on the app `build_app()` returns, and
the prompt part is in the prompt its main agent is registered with.
"""

from __future__ import annotations

import asyncio
import importlib
import subprocess
from pathlib import Path
from typing import Any

import pytest
from tests.coding_scaffold_fixtures import admit_fixture_image

from cayu.cli import main
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.evals import ScriptedModelProvider
from cayu.knowledge.upkeep import (
    KNOWLEDGE_REMEMBER_PROMPT,
    KNOWLEDGE_UPKEEP_PROMPT,
    count_knowledge_upkeep,
)

_NAME = "upkeep-app"


@pytest.fixture(autouse=True)
def _local_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_REQUIRE_POSTGRES", "CAYU_DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CAYU_MEMORY_EVIDENCE_KEY", "k" * 64)


def _repository(path: Path) -> Path:
    path.mkdir()
    (path / "example.py").write_text("VALUE = 1\n", encoding="utf-8")
    for command in (
        ["init", "-q", "-b", "main"],
        ["add", "example.py"],
        [
            *("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid"),
            *("commit", "-q", "-m", "baseline"),
        ],
    ):
        subprocess.run(["git", "-C", str(path), *command], check=True, capture_output=True)
    return path


def _built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> tuple[list[str], str, bool, set[str]]:
    """The built app's check ids, its main agent's prompt, whether it keeps flags, and the
    names of its main agent's tools."""

    project = tmp_path / "project"
    for relative, content in project_files(_NAME, **options).items():
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    with project_context(project):
        arguments: dict[str, Any] = {"provider": ScriptedModelProvider([])}
        if options.get("preset") == "coding":
            operations = importlib.import_module("operations.coding")
            monkeypatch.setattr(operations, "_verify_coding_dependencies", lambda root: None)
            if options.get("execution") == "docker":
                admit_fixture_image(monkeypatch, operations)
            arguments["workspace_root"] = _repository(tmp_path / "source")
        app = importlib.import_module("app").build_app(**arguments)

        async def inspect() -> tuple[list[str], str, bool, set[str]]:
            try:
                if app.knowledge_store is not None:
                    # As the guide counts a project's entries.
                    report = await count_knowledge_upkeep(
                        app.knowledge_store, access_scope=app.knowledge_access_scope
                    )
                    assert report.active.total == report.pending.total == 0
                agent = app._agent_registry.registrations[_NAME]
                return (
                    [check.id for check in app.knowledge_checks.checks],
                    agent.spec.system_prompt or "",
                    app.notice_store is not None,
                    {tool.name for tool in agent.tools.values()},
                )
            finally:
                await app.aclose()

        return asyncio.run(inspect())


_DOCKER_CODING = {"preset": "coding", "execution": "docker", "coding_toolchain": "python"}


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"execution": "docker"},
        {"with_capabilities": ("organizations",)},
        {"preset": "coding"},
        _DOCKER_CODING,
    ],
    ids=["agent", "agent-docker", "agent-organizations", "coding", "coding-docker"],
)
def test_a_project_with_knowledge_starts_with_the_upkeep_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    checks, prompt, keeps_flags, tools = _built(tmp_path, monkeypatch, options)
    assert checks == ["cayu.valid-until"]
    # Projects hold the text itself, so this is also what keeps it from drifting: the model
    # gets the measured wording, character for character.
    assert prompt.count(KNOWLEDGE_UPKEEP_PROMPT) == 1
    if "organizations" in options.get("with_capabilities", ()):
        # A note waiting for review is shown to the organization's other members, also one from
        # a conversation its owner keeps to themselves, so these agents aren't asked to save
        # unasked.
        assert KNOWLEDGE_REMEMBER_PROMPT not in prompt
    else:
        # Directly before it, the part that asks to remember unasked. The coding prompt is
        # running text; the agent's parts are lines.
        between = " " if options.get("preset") == "coding" else "\n"
        assert prompt.count(KNOWLEDGE_REMEMBER_PROMPT) == 1
        assert f"{KNOWLEDGE_REMEMBER_PROMPT}{between}{KNOWLEDGE_UPKEEP_PROMPT}" in prompt
    # The tools the texts name.
    assert {"current_time", "remember_knowledge"} <= tools
    assert keeps_flags


@pytest.mark.parametrize(
    "options",
    [
        {"without_capabilities": ("knowledge", "memory")},
        {"preset": "service"},
        {"preset": "b2b"},
        {"preset": "coding", "without_capabilities": ("knowledge",)},
        {**_DOCKER_CODING, "without_capabilities": ("knowledge",)},
    ],
    ids=["agent", "service", "b2b", "coding", "coding-docker"],
)
def test_a_project_without_knowledge_gets_neither_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    files = project_files(_NAME, **options)
    assert not [
        path
        for path, text in files.items()
        if "knowledge_upkeep" in text
        or KNOWLEDGE_UPKEEP_PROMPT in text
        or KNOWLEDGE_REMEMBER_PROMPT in text
    ]
    checks, prompt, _, tools = _built(tmp_path, monkeypatch, options)
    assert checks == []
    assert KNOWLEDGE_UPKEEP_PROMPT not in prompt
    # The part names a tool these agents don't have.
    assert "remember_knowledge" not in tools
    assert KNOWLEDGE_REMEMBER_PROMPT not in prompt


@pytest.mark.parametrize(
    ("without", "version"), [((), "5"), (("knowledge",), "2")], ids=["knowledge", "no-knowledge"]
)
def test_the_docker_coding_profile_advances_only_with_the_new_prompt(
    without: tuple[str, ...], version: str
) -> None:
    source = project_files(_NAME, **_DOCKER_CODING, without_capabilities=without)["agents/agent.py"]
    identity = source.split("PRIMARY_EXECUTION_PROFILE_IDENTITY = ", 1)[1].split("\n)", 1)[0]
    assert f'behavior_version="{version}",' in identity


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_an_earlier_project_adds_the_text_where_the_guide_says_and_passes_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, preset: str
) -> None:
    assert main(["new", _NAME, "--dir", str(tmp_path), "--preset", preset]) == 0
    project = tmp_path / _NAME
    for path in ("prompts/agent.py", "prompts/coding.py"):
        if (project / path).exists():
            text = (project / path).read_text(encoding="utf-8")
            without = text
            for part in (KNOWLEDGE_REMEMBER_PROMPT, KNOWLEDGE_UPKEEP_PROMPT):
                assert part in without
                without = without.replace(f'    "{part}",\n', "").replace(f" {part}", "")
                assert part not in without
            (project / path).write_text(without, encoding="utf-8")
    agent = project / "agents/agent.py"
    source = agent.read_text(encoding="utf-8")
    state = "_AUTHORING_STATE: str | None = None\n"
    assert source.count(state) == 1
    source = source.replace(
        "from cayu import AgentSpec\n",
        "from cayu import AgentSpec\nfrom cayu.knowledge.upkeep import KNOWLEDGE_UPKEEP_PROMPT\n",
        1,
    ).replace(state, f"{state}_SYSTEM_PROMPT_PARTS.append(KNOWLEDGE_UPKEEP_PROMPT)\n")
    agent.write_text(source, encoding="utf-8")
    monkeypatch.chdir(project)
    capsys.readouterr()

    assert main(["check", "--json"]) == 0, capsys.readouterr().out
    with project_context(project):
        prompt = importlib.import_module("agents.agent").AGENT.system_prompt
    assert prompt.count(KNOWLEDGE_UPKEEP_PROMPT) == 1


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_the_remember_part_can_be_left_out_and_added_where_the_guide_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, preset: str
) -> None:
    assert main(["new", _NAME, "--dir", str(tmp_path), "--preset", preset]) == 0
    project = tmp_path / _NAME
    path = project / ("prompts/coding.py" if preset == "coding" else "prompts/agent.py")
    generated = path.read_text(encoding="utf-8")
    if preset == "coding":
        part, following = f"{KNOWLEDGE_REMEMBER_PROMPT} ", KNOWLEDGE_UPKEEP_PROMPT
    else:
        part = f'    "{KNOWLEDGE_REMEMBER_PROMPT}",\n'
        following = f'    "{KNOWLEDGE_UPKEEP_PROMPT}",\n'
    # Left out, the project is one made before the part existed.
    earlier = generated.replace(part, "")
    assert KNOWLEDGE_REMEMBER_PROMPT not in earlier and KNOWLEDGE_UPKEEP_PROMPT in earlier
    monkeypatch.chdir(project)
    for source in (earlier, earlier.replace(following, part + following)):
        path.write_text(source, encoding="utf-8")
        capsys.readouterr()
        assert main(["check", "--json"]) == 0, capsys.readouterr().out
    assert source == generated
