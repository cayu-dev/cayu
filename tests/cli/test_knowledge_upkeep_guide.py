"""`cayu guide knowledge-upkeep` and the scaffold's pointer to it stay true to the code."""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
from datetime import timedelta

import pytest

from cayu import CayuApp
from cayu.cli import main
from cayu.cli.scaffold import project_files
from cayu.knowledge.agent_checks import agent_knowledge_check
from cayu.knowledge.checks import MAX_KNOWLEDGE_CHECKS_PER_USE, KnowledgeChecks
from cayu.knowledge.records import KnowledgeEntry
from cayu.knowledge.upkeep import (
    KNOWLEDGE_REMEMBER_PROMPT,
    KNOWLEDGE_UPKEEP_PROMPT,
    KnowledgeUpkeepCounts,
)

_DOCS = "../../../docs/memory-foundation.md"


def _guide(capsys) -> str:
    assert main(["guide", "knowledge-upkeep", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["package_source"] == "cayu.guides/knowledge-upkeep.md"
    return document["content"]


def _commands(guide: str) -> set[tuple[str, ...]]:
    """Each `cayu knowledge ...` subcommand path written in the guide's shell blocks."""

    commands = set()
    for block in re.findall(r"```bash\n(.*?)```", guide, re.DOTALL):
        for line in block.splitlines():
            words = line.split("#", 1)[0].split()
            if words[:2] != ["cayu", "knowledge"]:
                continue
            path = ["knowledge", words[2]]
            if words[2] in {"flags", "outcomes"}:
                path.append(words[3])
            commands.add(tuple(path))
    return commands


def test_every_knowledge_command_in_the_guide_exists(capsys) -> None:
    commands = _commands(_guide(capsys))

    assert {
        ("knowledge", "add"),
        ("knowledge", "changed"),
        ("knowledge", "flags", "list"),
        ("knowledge", "flags", "show"),
        ("knowledge", "flags", "summary"),
        ("knowledge", "confirm"),
        ("knowledge", "edit"),
        ("knowledge", "archive"),
        ("knowledge", "outcomes", "report"),
        ("knowledge", "outcomes", "list"),
    } <= commands
    for command in sorted(commands):
        with pytest.raises(SystemExit) as exited:
            main([*command, "--help"])
        assert exited.value.code == 0, command
        capsys.readouterr()


def test_the_guide_states_the_defaults_the_code_has(capsys) -> None:
    guide = " ".join(_guide(capsys).split())
    checks = KnowledgeChecks()

    assert CayuApp().knowledge_checks.checks == ()
    assert "Off: nothing runs until a check is registered" in guide
    assert checks.at_use is True
    assert checks.unchecked == "mark"
    assert 'The entry is shown marked "Not checked"' in guide
    assert checks.ask_on_cannot_tell is False
    assert "| An agent recheck whose model can't tell | Nobody is asked |" in guide
    assert checks.fresh_for is None
    assert checks.plain_floor == timedelta(seconds=60)
    assert checks.recheck_floor == timedelta(minutes=10)
    assert checks.unwatched_floor == timedelta(hours=1)
    assert (
        '| How long "still correct" lasts | Until what the entry rests on changes: plain checks '
        "run on every use (resting a minute after a confirmation, an hour on a scheduled "
        "pass), agent rechecks only after a change (not within ten minutes of a "
        "confirmation); with no "
        "fingerprint, up to a day within a session and at least an hour (a day on a scheduled "
        "pass) |"
    ) in guide
    assert checks.while_rechecking == "wait"
    assert "| While a recheck at use runs | The model waits for the verdict |" in guide
    assert "answering while a recheck runs" not in guide
    assert checks.wrong == "propose"
    assert checks.governance is None
    assert (
        "| A wrong verdict that knows the fix | Proposed under the application's rule for new "
        "knowledge, given as `KnowledgeChecks(governance=..., activation_policy=...)`; with none "
        "given, for a person to keep or drop." in guide
    )
    assert inspect.signature(agent_knowledge_check).parameters["correct_directly"].default is False
    assert "| A correction an agent recheck gives | Proposed for review |" in guide
    assert "Not built yet: pausing a session to ask a person about a flag." in guide
    entry = KnowledgeEntry(id="tone", kind="preference", text="Short answers.")
    assert not any(checks.is_exempt(entry, trigger) for trigger in (None, "at_use"))
    assert "| Exemptions | None: every check runs on every entry it applies to |" in guide
    at_use = inspect.signature(agent_knowledge_check).parameters["at_use"]
    assert at_use.default is None
    assert "| Agent rechecks at use | Off: not checked, nothing spent |" in guide
    assert "agent rechecks at use" not in guide.split("Not built yet:")[1].split("## ")[0]
    for section in (
        "knowledge-flags",
        "what-knowledge-rests-on",
        "checking-knowledge-against-what-it-rests-on",
        "flagging-knowledge-when-work-that-relied-on-it-is-rejected",
    ):
        assert f"({_DOCS}#{section})" in guide


def test_the_guide_says_what_the_ready_made_upkeep_does(capsys) -> None:
    guide = " ".join(_guide(capsys).split())

    assert "Nothing changes for an app that adds neither." in guide
    assert "Sessions already running keep the prompt they started with" in guide
    assert "What it costs: no model run." in guide
    assert "One result has at most 100 entries checked" in guide
    assert MAX_KNOWLEDGE_CHECKS_PER_USE == 100
    assert "longer than two seconds for a result" in guide
    assert KnowledgeChecks().deadline_seconds == 2.0
    # tests/core/test_knowledge_upkeep.py runs what these say.
    for sentence in (
        "an entry confirmed before it is flagged is still flagged the next time it is read",
        "`cayu knowledge edit ENTRY_ID --revision N --valid-until TIME`, or `--remove-valid-until`",
        "The flag leaves the list without a confirmation",
        "An earlier confirmation by a person doesn't carry over to the new revision",
        "each registered check that applies looks at the new revision once more",
        "not those a later check refreshed",
        "also when the edit gives the text the entry already has",
        "If the entry has another open flag too, settle that one first.",
        "with `--valid-until TIME` in the same command if you know the new date; then you are done",
        "An edit without a date keeps the old `valid_until`",
        "comes back on the new revision the next time the agent reads it: confirm it then",
        "is counted only when the scope admits expired entries (`include_expired=True`)",
        "it leaves expired entries out",
    ):
        assert sentence in guide
    assert "eight reads at a time" in guide
    assert KnowledgeChecks().max_concurrency == 8
    for field in dataclasses.fields(KnowledgeUpkeepCounts):
        assert f"`{field.name}`" in guide


def test_the_guide_gives_the_current_text_and_the_tool_it_names(capsys) -> None:
    guide = _guide(capsys)
    # On one line, so that it can be copied into a prompt as it is.
    assert f"\n```text\n{KNOWLEDGE_UPKEEP_PROMPT}\n```\n" in guide
    words = " ".join(guide.split())
    assert "`knowledge_upkeep(app)` doesn't register it" in words
    assert "tools=[..., current_time_tool(app)]" in words
    assert "keeps it when you upgrade" in words
    assert "record as `basis` what it checked the note against" in words
    assert "a source the user names but the agent hasn't read goes in the note's text" in words
    assert "in a Docker coding project advance `behavior_version`" in words


def test_the_guide_gives_the_remember_text_and_says_what_it_is_not(capsys) -> None:
    guide = _guide(capsys)
    assert f"\n```text\n{KNOWLEDGE_REMEMBER_PROMPT}\n```\n" in guide
    words = " ".join(guide.split())
    for sentence in (
        "An existing project stays as it is when you upgrade.",
        "To leave it out of a new project, delete that text",
        "every note the agent saves is a proposal",
        "the agent can still open it with `read_knowledge` if it has the entry's id",
        "is an instruction to the model, which it may not follow",
        "`_SYSTEM_PROMPT_PARTS.append(KNOWLEDGE_REMEMBER_PROMPT)` directly before the line",
        "A note still waiting for review can be proposed again",
        "from cayu.knowledge.upkeep import KNOWLEDGE_REMEMBER_PROMPT, KNOWLEDGE_UPKEEP_PROMPT",
        "can be seen by the organization's other members, whatever the conversation's sharing",
        "repeat what an untrusted file or tool output said",
        "How much it helps depends on the model",
        "measure what your own agent saves",
    ):
        assert sentence in words


def test_a_project_with_knowledge_points_to_the_guide_and_registers_the_upkeep() -> None:
    maintenance = project_files("acme-desk")["knowledge/maintenance.py"]
    assert "`uv run --no-sync cayu guide knowledge-upkeep`" in maintenance
    namespace: dict[str, object] = {}
    exec(compile(maintenance, "knowledge/maintenance.py", "exec"), namespace)
    app = CayuApp()
    namespace["register_knowledge_checks"](app)  # type: ignore[operator]
    assert app.knowledge_checks.check_for_reason("valid_until_passed") is not None


def test_a_project_without_knowledge_points_to_the_guide_and_turns_nothing_on() -> None:
    files = project_files("acme-desk", preset="service")
    agents = files["AGENTS.md"]
    row = next(line for line in agents.splitlines() if "notes that go stale" in line)
    assert "`cayu guide knowledge-upkeep#register-a-check`" in row

    maintenance = files["knowledge/maintenance.py"]
    assert "`uv run --no-sync cayu guide knowledge-upkeep`" in maintenance
    namespace: dict[str, object] = {}
    exec(compile(maintenance, "knowledge/maintenance.py", "exec"), namespace)
    assert "register_knowledge_checks" not in namespace

    # The commented example, uncommented, registers the shipped check on the app.
    example = "\n".join(
        line.removeprefix("# ").removeprefix("#")
        for line in maintenance.splitlines()
        if line.startswith("#")
    )
    exec(compile(example, "knowledge/maintenance.py", "exec"), namespace)
    app = CayuApp()
    namespace["register_knowledge_checks"](app)  # type: ignore[operator]
    assert app.knowledge_checks.check_for_reason("valid_until_passed") is not None


def test_the_guide_says_a_generated_project_keeps_flags_with_no_wiring(capsys) -> None:
    import inspect

    from cayu.storage import open_application_stores

    guide = " ".join(_guide(capsys).split())
    assert inspect.signature(open_application_stores).parameters["notices"].default is True
    assert "A generated project has one with no wiring" in guide
    assert "`open_application_stores(..., notices=False)` builds none" in guide
    assert "SQLiteNoticeStore(" not in guide

    maintenance = project_files("acme-desk")["knowledge/maintenance.py"]
    assert "notice store open_application_stores builds" in maintenance
    assert "only when the app has a notice store" not in maintenance
