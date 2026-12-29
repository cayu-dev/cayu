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

_DOCS = "cayu guide docs/memory-foundation"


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
        assert f"`{_DOCS}#{section}`" in guide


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


def test_the_guide_shows_how_to_use_knowledge_use_notes_for_prompts(capsys) -> None:
    import asyncio
    from datetime import UTC, datetime

    from cayu import AgentSpec
    from cayu.evals.testing import ScriptedModelProvider
    from cayu.knowledge.at_use import KNOWLEDGE_UNCHECKED_LINE, KNOWLEDGE_WRONG_PREFIX
    from cayu.knowledge.checks import (
        KnowledgeCheck,
        KnowledgeCheckVerdict,
        KnowledgeCorrection,
    )
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
    from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeStatus
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.knowledge.search import KnowledgeListQuery
    from cayu.messages import MessageRole, TextPart
    from cayu.notices import InMemoryNoticeStore
    from cayu.providers import ModelStreamEvent
    from cayu.sessions.memory import InMemorySessionStore
    from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
    from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus, run_task_worker

    guide = _guide(capsys)
    marker = "**Facts your own code puts in a prompt.**"
    assert marker in guide
    section = guide.split(marker, 1)[1].split("**On a schedule.**", 1)[0]
    words = " ".join(section.split())
    for phrase in (
        "knowledge_use_notes",
        "scoped_knowledge_reader(store, scope)",
        "current_knowledge_flag_store()",
        "still pass `knowledge=`",
        "KnowledgeCheckBinding(",
        "Without `checks=` no check runs and nothing says so.",
        "notes.check_lines(ref)",
        "title and optional text of each flag",
        "notes.note",
        "notes.check_state(ref) is None",
        "flags_unavailable",
        'KnowledgeChecks(unchecked="mark")',
        "MAX_KNOWLEDGE_CHECKS_PER_USE",
        "entry.metadata",
    ):
        assert phrase in words

    match = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert match is not None
    namespace: dict[str, object] = {}
    exec(compile(match.group(1), "knowledge-upkeep#facts-in-prompt", "exec"), namespace)
    handle_order_check = namespace["handle_order_check"]

    approved_text = "Orders over 500 ship free on the standard plan."
    flagged_text = "Express shipping costs 10."
    correction_text = "Express shipping costs 15."
    unreadable_text = "Weekend delivery covers zone 2."
    flag_title = "Shipping rate changed"
    flag_summary = "Express shipping is now 15."

    def _entry(entry_id: str, text: str) -> KnowledgeEntry:
        return KnowledgeEntry(
            id=entry_id,
            namespace="default",
            text=text,
            basis=[
                KnowledgeBasisItem(
                    kind="reference_row",
                    reference=f"shipping_rates/{entry_id}",
                    observed_at=datetime(2026, 1, 1, tzinfo=UTC),
                )
            ],
        )

    async def check_rates(subject) -> KnowledgeCheckVerdict:
        if subject.entry.id == "approved-rate":
            return KnowledgeCheckVerdict.still_correct()
        if subject.entry.id == "stale-rate":
            return KnowledgeCheckVerdict.wrong(
                "rate_changed",
                KnowledgeContradictionEvidence(source="shipping-rates", summary=flag_summary),
                title=flag_title,
                correction=KnowledgeCorrection(text=correction_text),
            )
        return KnowledgeCheckVerdict.cannot_tell()

    class FailingNoticeStore(InMemoryNoticeStore):
        async def list_notices_with_prefixes(self, *args, **kwargs):
            raise RuntimeError("notice store unavailable")

    async def run(notice_store: InMemoryNoticeStore, *, bind_store: bool) -> tuple[str, list[str]]:
        scope = KnowledgeAccessScope(
            allowed_namespaces=["default"],
            allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
        )
        store = (
            InMemoryKnowledgeStore(access_scope=scope) if bind_store else InMemoryKnowledgeStore()
        )
        await store.create_entry(_entry("approved-rate", approved_text), access_scope=scope)
        await store.create_entry(_entry("stale-rate", flagged_text), access_scope=scope)
        await store.create_entry(_entry("unreadable-rate", unreadable_text), access_scope=scope)

        task_store = InMemoryTaskStore()
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("checked"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
            ]
        )
        app = CayuApp(
            session_store=InMemorySessionStore(),
            task_store=task_store,
            knowledge_store=store,
            knowledge_access_scope=scope,
            notice_store=notice_store,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="order-checker", model="scripted"))
        app.knowledge_checks.register(
            KnowledgeCheck(
                id="shipping-rates",
                reasons={"rate_changed"},
                run=check_rates,
                basis_kinds={"reference_row"},
            )
        )
        try:
            created = await app.create_task(
                TaskCreate(type="order-check", input={"request": "Check order 42."})
            )
            handled = await run_task_worker(
                app,
                task_store,
                handle_order_check,  # type: ignore[arg-type]
                worker_id="worker-1",
                max_tasks=1,
            )
            assert handled == 1
            settled = await task_store.load_task(created.id)
            assert settled is not None
            assert settled.status is TaskStatus.COMPLETED
            assert isinstance(settled.result, dict) and settled.result.get("session_id")
            pending = await store.list_entries(
                KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]),
                access_scope=scope,
            )
            pending_texts = [item.entry.text for item in pending.entries]
        finally:
            await app.aclose()

        assert len(provider.requests) == 1
        prompt = "\n".join(
            part.text
            for message in provider.requests[0].messages
            if message.role == MessageRole.USER
            for part in message.content
            if isinstance(part, TextPart)
        )
        return prompt, pending_texts

    for bind_store in (True, False):
        prompt, pending_texts = asyncio.run(run(InMemoryNoticeStore(), bind_store=bind_store))
        assert "Check order 42." in prompt
        assert approved_text in prompt
        assert flagged_text not in prompt
        assert correction_text not in prompt
        assert flag_title not in prompt
        assert flag_summary not in prompt
        assert unreadable_text not in prompt
        assert "May be out of date" not in prompt
        assert KNOWLEDGE_UNCHECKED_LINE not in prompt
        assert KNOWLEDGE_WRONG_PREFIX not in prompt
        assert correction_text in pending_texts

    unavailable_prompt, _ = asyncio.run(run(FailingNoticeStore(), bind_store=True))
    assert "Check order 42." in unavailable_prompt
    for text in (approved_text, flagged_text, correction_text, unreadable_text):
        assert text not in unavailable_prompt
