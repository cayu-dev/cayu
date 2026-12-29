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


def test_the_guide_shows_a_scheduled_page_scan_with_reviewed_knowledge(capsys) -> None:
    import asyncio
    from typing import Any

    from cayu import AgentSpec
    from cayu.evals.testing import ScriptedModelProvider
    from cayu.knowledge.flags import list_knowledge_flags
    from cayu.knowledge.records import KnowledgeStatus
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.knowledge.search import KnowledgeListQuery
    from cayu.messages import MessageRole, TextPart
    from cayu.notices import InMemoryNoticeStore
    from cayu.providers import ModelStreamEvent
    from cayu.sessions.memory import InMemorySessionStore
    from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

    guide = _guide(capsys)
    heading = "## Check facts against pages a scan already read"
    register_heading = "## Register a check"
    assert heading in guide
    assert guide.index(heading) < guide.index(register_heading)
    section = guide.split(heading, 1)[1].split(register_heading, 1)[0]
    words = " ".join(section.split())
    for phrase in (
        "Put the quote in `entry.text`, not in `entry.metadata`",
        "never the network",
        "A changed digest alone isn't a contradiction",
        "`cannot_tell()`",
        'shows as "Not checked" until a person or [an agent\'s recheck](#a-check-run-by-an-agent)',
        "recheck_knowledge_on_change",
        "rather than `maintenance.run()`",
        "[When checks run](#when-checks-run)",
        "KnowledgeStatus.ACTIVE",
    ):
        assert phrase in words

    blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(blocks) == 4
    namespace: dict[str, Any] = {}
    for index, block in enumerate(blocks):
        exec(compile(block, f"knowledge-upkeep#scheduled-scan-{index}", "exec"), namespace)

    draft_page_fact: Any = namespace["draft_page_fact"]
    docs_page_check: Any = namespace["docs_page_check"]
    scan_pages: Any = namespace["scan_pages"]
    approved_facts_for_page: Any = namespace["approved_facts_for_page"]
    compare_page: Any = namespace["compare_page"]

    billing_url = "https://docs.example.test/billing"
    support_url = "https://docs.example.test/support"
    status_url = "https://docs.example.test/status"
    terms_url = "https://docs.example.test/terms"
    urls = [billing_url, support_url, status_url, terms_url]

    live_pages = {
        billing_url: "Billing policy\nRefund window: 30 days\nInvoices are due in 15 days.\n",
        support_url: (
            "Support guide\nSupport hours: 9 to 5\n"
            "Support email: help@example.test\nLast updated: May.\n"
        ),
        status_url: "Service status\nUptime target: 99.9%\n",
        terms_url: "Terms\nNotice period: 14 days\n",
    }
    fetch_counts = {url: 0 for url in urls}

    async def fetch_page(url: str) -> str:
        fetch_counts[url] += 1
        return live_pages[url]

    def _user_prompt(provider: ScriptedModelProvider, index: int) -> str:
        return "\n".join(
            part.text
            for message in provider.requests[index].messages
            if message.role == MessageRole.USER
            for part in message.content
            if isinstance(part, TextPart)
        )

    def _approved_section(prompt: str) -> str:
        return prompt.split("Approved facts:\n", 1)[1].split("\n\nCurrent page text:", 1)[0]

    async def run() -> None:
        scope = KnowledgeAccessScope(
            allowed_namespaces=["default"],
            allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
        )
        store = InMemoryKnowledgeStore(access_scope=scope)
        notice_store = InMemoryNoticeStore()
        workflow = KnowledgeReviewWorkflow(store, access_scope=scope)
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.text_delta("ok"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ]
                for _ in range(4)
            ]
        )
        app = CayuApp(
            session_store=InMemorySessionStore(),
            knowledge_store=store,
            knowledge_access_scope=scope,
            notice_store=notice_store,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="page-judge", model="scripted"))
        pages: dict[str, Any] = {}
        app.knowledge_checks.register(docs_page_check(pages))

        try:
            # Scan 1: fetches each page once and stores text + digest.
            reports_1 = await scan_pages(
                app, urls, fetch_page=fetch_page, pages=pages, deadline_seconds=10
            )
            assert reports_1 == {}
            assert fetch_counts == {url: 1 for url in urls}

            # Draft facts as pending entries; unapproved facts are not shown to the judge.
            drafted = [
                await draft_page_fact(
                    app,
                    entry_id="refund-window",
                    url=billing_url,
                    page=pages[billing_url],
                    sentence="Refund window: 30 days",
                ),
                await draft_page_fact(
                    app,
                    entry_id="support-hours",
                    url=support_url,
                    page=pages[support_url],
                    sentence="Support hours: 9 to 5",
                ),
                await draft_page_fact(
                    app,
                    entry_id="support-email",
                    url=support_url,
                    page=pages[support_url],
                    sentence="Support email: help@example.test",
                ),
                await draft_page_fact(
                    app,
                    entry_id="uptime-target",
                    url=status_url,
                    page=pages[status_url],
                    sentence="Uptime target: 99.9%",
                ),
                await draft_page_fact(
                    app,
                    entry_id="notice-period",
                    url=terms_url,
                    page=pages[terms_url],
                    sentence="Notice period: 14 days",
                ),
            ]
            assert all(entry.status is KnowledgeStatus.PENDING for entry in drafted)
            assert await approved_facts_for_page(app, billing_url) == []

            approved_revisions: dict[str, int] = {}
            for entry in drafted:
                approval = await workflow.approve(
                    entry.id,
                    operation_id=f"keep-{entry.id}",
                    reviewer_identity="reviewer",
                    reviewer_version="1",
                )
                approved_revisions[entry.id] = approval.entry.revision

            assert await approved_facts_for_page(app, billing_url) == ["Refund window: 30 days"]
            assert fetch_counts == {url: 1 for url in urls}

            # Scan 2: billing fact changed, support changed elsewhere, status unchanged,
            # terms rewritten so code cannot tell.
            live_pages[billing_url] = (
                "Billing policy\nRefund window: 14 days\nInvoices are due in 15 days.\n"
            )
            live_pages[support_url] = (
                "Support guide\nSupport hours: 9 to 5\n"
                "Support email: help@example.test\nLast updated: June.\n"
            )
            live_pages[terms_url] = "Terms\nContact legal for cancellation terms.\n"

            reports_2 = await scan_pages(
                app, urls, fetch_page=fetch_page, pages=pages, deadline_seconds=10
            )
            assert set(reports_2) == {billing_url, support_url, terms_url}
            assert status_url not in reports_2
            assert fetch_counts == {url: 2 for url in urls}

            # Changed billing page flags the approved fact and queues one correction.
            assert reports_2[billing_url].flagged == 1
            open_flags = await list_knowledge_flags(notice_store, statuses=("open",))
            assert [(flag.ref.entry_id, flag.ref.revision, flag.reason) for flag in open_flags] == [
                ("refund-window", approved_revisions["refund-window"], "docs_page_changed")
            ]
            pending = await store.list_entries(
                KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]),
                access_scope=scope,
            )
            assert len(pending.entries) == 1
            correction = pending.entries[0].entry
            assert correction.text == "Refund window: 14 days"
            assert len(correction.basis) == 1
            assert correction.basis[0].kind == "docs_page"
            assert correction.basis[0].reference == billing_url
            assert correction.basis[0].fingerprint == pages[billing_url].digest

            # Page that changed elsewhere leaves its facts confirmed with the new digest.
            assert reports_2[support_url].confirmed == 2
            assert reports_2[support_url].flagged == 0
            for support_entry_id in ("support-hours", "support-email"):
                confirmation = await store.read_confirmation(
                    support_entry_id,
                    revision=approved_revisions[support_entry_id],
                    access_scope=scope,
                )
                assert confirmation is not None
                assert any(
                    item.kind == "docs_page"
                    and item.reference == support_url
                    and item.fingerprint == pages[support_url].digest
                    for item in confirmation.basis
                )

            # Rewritten page returns cannot_tell and is withheld from the approved list.
            assert reports_2[terms_url].cannot_tell == 1
            assert reports_2[terms_url].flagged == 0

            # Exercise cursor pagination across multiple pages of facts for one URL.
            original_limit = namespace["MAX_KNOWLEDGE_CHECKS_PER_USE"]
            namespace["MAX_KNOWLEDGE_CHECKS_PER_USE"] = 1
            try:
                paged_support = await approved_facts_for_page(app, support_url)
            finally:
                namespace["MAX_KNOWLEDGE_CHECKS_PER_USE"] = original_limit
            assert set(paged_support) == {
                "Support hours: 9 to 5",
                "Support email: help@example.test",
            }

            # The judge is not given the flagged billing fact or the unchecked terms fact,
            # and still receives the confirmed support facts.
            outcome_billing = await compare_page(app, billing_url, pages[billing_url])
            assert outcome_billing.ok
            billing_approved = _approved_section(_user_prompt(provider, 0))
            assert "Refund window: 30 days" not in billing_approved
            assert "Refund window: 14 days" not in billing_approved
            assert billing_approved == "(none)"

            outcome_support = await compare_page(app, support_url, pages[support_url])
            assert outcome_support.ok
            assert set(_approved_section(_user_prompt(provider, 1)).splitlines()) == {
                "- Support hours: 9 to 5",
                "- Support email: help@example.test",
            }

            outcome_terms = await compare_page(app, terms_url, pages[terms_url])
            assert outcome_terms.ok
            assert _approved_section(_user_prompt(provider, 2)) == "(none)"

            # Unreadable/missing page in storage returns cannot_tell without fetching.
            saved_status_page = pages.pop(status_url)
            assert await approved_facts_for_page(app, status_url) == []
            pages[status_url] = saved_status_page

            # Checks at use did not fetch any page.
            assert fetch_counts == {url: 2 for url in urls}

            # Keeping the correction publishes the entry's next revision,
            # and the next comparison reads it.
            await workflow.approve(
                correction.id,
                operation_id="keep-refund-correction",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
            updated = await store.get_entry("refund-window", access_scope=scope)
            assert updated is not None
            assert updated.revision == approved_revisions["refund-window"] + 1
            assert updated.status is KnowledgeStatus.ACTIVE
            assert updated.text == "Refund window: 14 days"
            assert updated.basis[0].fingerprint == pages[billing_url].digest

            still_pending = await store.list_entries(
                KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]),
                access_scope=scope,
            )
            assert still_pending.entries == []

            outcome_next = await compare_page(app, billing_url, pages[billing_url])
            assert outcome_next.ok
            next_approved = _approved_section(_user_prompt(provider, 3))
            assert next_approved == "- Refund window: 14 days"
            assert "Refund window: 30 days" not in _user_prompt(provider, 3)

            # Still exactly one fetch per page per scan, checks at use included.
            assert fetch_counts == {url: 2 for url in urls}
        finally:
            await app.aclose()

    asyncio.run(run())


def test_scheduled_scan_guide_handles_ambiguous_labels_and_partial_fetch_failure(capsys) -> None:
    import asyncio
    from typing import Any

    from cayu.knowledge.flags import list_knowledge_flags
    from cayu.knowledge.records import KnowledgeStatus
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.knowledge.search import KnowledgeListQuery
    from cayu.notices import InMemoryNoticeStore
    from cayu.sessions.memory import InMemorySessionStore
    from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

    guide = _guide(capsys)
    section = guide.split("## Check facts against pages a scan already read", 1)[1].split(
        "## Register a check", 1
    )[0]
    blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    namespace: dict[str, Any] = {}
    for index, block in enumerate(blocks):
        exec(compile(block, f"knowledge-upkeep#scheduled-scan-edge-{index}", "exec"), namespace)

    draft_page_fact: Any = namespace["draft_page_fact"]
    docs_page_check: Any = namespace["docs_page_check"]
    scan_pages: Any = namespace["scan_pages"]
    approved_facts_for_page: Any = namespace["approved_facts_for_page"]

    async def run_ambiguous_label() -> None:
        scope = KnowledgeAccessScope(
            allowed_namespaces=["default"],
            allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
        )
        store = InMemoryKnowledgeStore(access_scope=scope)
        notice_store = InMemoryNoticeStore()
        workflow = KnowledgeReviewWorkflow(store, access_scope=scope)
        app = CayuApp(
            session_store=InMemorySessionStore(),
            knowledge_store=store,
            knowledge_access_scope=scope,
            notice_store=notice_store,
            enable_logging=False,
        )
        pages: dict[str, Any] = {}
        app.knowledge_checks.register(docs_page_check(pages))

        billing_url = "https://docs.example.test/billing"
        live_pages = {billing_url: "Billing\nRefund window: 30 days\n"}

        async def fetch_page(url: str) -> str:
            return live_pages[url]

        try:
            await scan_pages(
                app, [billing_url], fetch_page=fetch_page, pages=pages, deadline_seconds=10
            )
            drafted = await draft_page_fact(
                app,
                entry_id="refund-window",
                url=billing_url,
                page=pages[billing_url],
                sentence="Refund window: 30 days",
            )
            await workflow.approve(
                drafted.id,
                operation_id="keep-refund",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )

            # Page now carries both the old quote and a conflicting line for the same label.
            live_pages[billing_url] = "Billing\nRefund window: 30 days\nRefund window: 14 days\n"
            reports = await scan_pages(
                app, [billing_url], fetch_page=fetch_page, pages=pages, deadline_seconds=10
            )
            assert reports[billing_url].cannot_tell == 1
            assert reports[billing_url].confirmed == 0
            assert reports[billing_url].flagged == 0
            assert await approved_facts_for_page(app, billing_url) == []
        finally:
            await app.aclose()

    async def run_partial_fetch_failure() -> None:
        scope = KnowledgeAccessScope(
            allowed_namespaces=["default"],
            allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
        )
        store = InMemoryKnowledgeStore(access_scope=scope)
        notice_store = InMemoryNoticeStore()
        workflow = KnowledgeReviewWorkflow(store, access_scope=scope)
        app = CayuApp(
            session_store=InMemorySessionStore(),
            knowledge_store=store,
            knowledge_access_scope=scope,
            notice_store=notice_store,
            enable_logging=False,
        )
        pages: dict[str, Any] = {}
        app.knowledge_checks.register(docs_page_check(pages))

        url_a = "https://docs.example.test/billing"
        url_b = "https://docs.example.test/support"
        live_pages = {
            url_a: "Billing\nRefund window: 30 days\n",
            url_b: "Support\nSupport hours: 9 to 5\n",
        }
        fail_b_once = False

        async def fetch_page(url: str) -> str:
            nonlocal fail_b_once
            if url == url_b and fail_b_once:
                fail_b_once = False
                raise RuntimeError("timed out fetching support page")
            return live_pages[url]

        try:
            await scan_pages(
                app, [url_a, url_b], fetch_page=fetch_page, pages=pages, deadline_seconds=10
            )
            draft_a = await draft_page_fact(
                app,
                entry_id="refund-window",
                url=url_a,
                page=pages[url_a],
                sentence="Refund window: 30 days",
            )
            draft_b = await draft_page_fact(
                app,
                entry_id="support-hours",
                url=url_b,
                page=pages[url_b],
                sentence="Support hours: 9 to 5",
            )
            approved_a = await workflow.approve(
                draft_a.id,
                operation_id="keep-a",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
            await workflow.approve(
                draft_b.id,
                operation_id="keep-b",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )

            # URL A changes and URL B raises during fetch.
            live_pages[url_a] = "Billing\nRefund window: 14 days\n"
            fail_b_once = True
            with pytest.raises(RuntimeError, match="timed out fetching support page"):
                await scan_pages(
                    app, [url_a, url_b], fetch_page=fetch_page, pages=pages, deadline_seconds=10
                )

            # URL A was already rechecked before URL B failed, so its fact is flagged and
            # waiting for review rather than silently skipped on retry.
            open_flags = await list_knowledge_flags(notice_store, statuses=("open",))
            assert [(flag.ref.entry_id, flag.ref.revision, flag.reason) for flag in open_flags] == [
                ("refund-window", approved_a.entry.revision, "docs_page_changed")
            ]
            pending = await store.list_entries(
                KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]),
                access_scope=scope,
            )
            assert [item.entry.text for item in pending.entries] == ["Refund window: 14 days"]
            assert await approved_facts_for_page(app, url_a) == []

            # Retrying the scan completes cleanly and keeps URL A flagged and URL B approved.
            retry_reports = await scan_pages(
                app, [url_a, url_b], fetch_page=fetch_page, pages=pages, deadline_seconds=10
            )
            assert retry_reports == {}
            assert await approved_facts_for_page(app, url_a) == []
            assert await approved_facts_for_page(app, url_b) == ["Support hours: 9 to 5"]
        finally:
            await app.aclose()

    asyncio.run(run_ambiguous_label())
    asyncio.run(run_partial_fetch_failure())


def test_the_guide_shows_an_activation_policy_checking_note_quotes(capsys) -> None:
    import asyncio
    import hashlib
    from typing import Any

    from cayu import Message, RunRequest, TurnRequest, run_to_completion, send_turn
    from cayu.environments import Environment, EnvironmentSpec
    from cayu.evals import ScriptedModelProvider, scripted_structured_output
    from cayu.knowledge.activation_contracts import KnowledgeActivationDisposition
    from cayu.knowledge.governance import KnowledgeActivationPolicy
    from cayu.knowledge.records import KnowledgeStatus
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.knowledge.search import KnowledgeListQuery
    from cayu.messages import ToolResultPart
    from cayu.providers import ModelStreamEvent
    from cayu.sessions.memory import InMemorySessionStore
    from cayu.storage.knowledge_memory import InMemoryKnowledgeStore

    docstring = inspect.getdoc(KnowledgeActivationPolicy) or ""
    assert "request_sha256=request.fingerprint" in docstring
    assert "refused" in docstring

    guide = _guide(capsys)
    section = guide.split("## Say what an entry rests on", 1)[1].split(
        "## Keep flags where people can find them", 1
    )[0]
    after_intro = section.split("To check a note with your own code before it is kept", 1)[1]
    words = " ".join(after_intro.split())
    assert "request_sha256=request.fingerprint" in words
    assert "request.candidate_entry.source_id" in words
    assert "Keep notes out of the structured answer's schema" in words

    blocks = re.findall(r"```python\n(.*?)```", after_intro, re.DOTALL)
    assert len(blocks) == 1
    namespace: dict[str, Any] = {}
    exec(compile(blocks[0], "knowledge-upkeep#activation-policy-quote", "exec"), namespace)

    register_page_reader: Any = namespace["register_page_reader"]
    summarize_page: Any = namespace["summarize_page"]
    summary_output: Any = namespace["SUMMARY_OUTPUT"]

    url = "https://docs.example.test/shipping"
    original_page = (
        "Shipping policy\n"
        "Orders over 500 ship free on the standard plan.\n"
        "Returns are accepted within 30 days of delivery.\n"
    )
    original_digest = hashlib.sha256(original_page.encode("utf-8")).hexdigest()
    basis = [{"kind": "page", "reference": url, "fingerprint": original_digest}]
    pages = {url: original_page}
    shown_pages: dict[str, str] = {}

    async def run() -> None:
        scope = KnowledgeAccessScope(
            allowed_namespaces=["default"],
            allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
        )
        store = InMemoryKnowledgeStore(access_scope=scope)
        provider = ScriptedModelProvider(
            [
                # Run 1, call 1: missing basis -> refused before activation policy.
                [
                    ModelStreamEvent.tool_call(
                        id="call-no-basis",
                        name="remember_knowledge",
                        arguments={
                            "text": (
                                "Free standard shipping starts at 500.\n"
                                'Quote: "Orders over 500 ship free on the standard plan."'
                            )
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                # Run 1, call 2: invented quote -> rejected with quote_not_in_source.
                [
                    ModelStreamEvent.tool_call(
                        id="call-invented-quote",
                        name="remember_knowledge",
                        arguments={
                            "text": (
                                "Free standard shipping starts at 100.\n"
                                'Quote: "Orders over 100 ship free on the standard plan."'
                            ),
                            "basis": basis,
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                # Run 1, call 3: matching quote (with varied whitespace) -> stored pending.
                [
                    ModelStreamEvent.tool_call(
                        id="call-matching-quote",
                        name="remember_knowledge",
                        arguments={
                            "text": (
                                "Free standard shipping starts at 500.\n"
                                'Quote: "Orders over  500\nship free on the standard plan."'
                            ),
                            "basis": basis,
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                # Run 1, final turn: structured answer holds only the summary.
                scripted_structured_output(
                    {"summary": "Standard orders over 500 ship free; returns take 30 days."}
                ),
                # Run 2 (same session after source page changed):
                # 1) quote from mutated page -> rejected with quote_not_in_source.
                [
                    ModelStreamEvent.tool_call(
                        id="call-mutated-quote",
                        name="remember_knowledge",
                        arguments={
                            "text": (
                                "Returns are accepted within 14 days.\n"
                                'Quote: "Returns are accepted within 14 days of delivery."'
                            ),
                            "basis": basis,
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                # 2) note without Quote: "..." -> rejected with quote_missing.
                [
                    ModelStreamEvent.tool_call(
                        id="call-missing-quote",
                        name="remember_knowledge",
                        arguments={
                            "text": "Returns are accepted within 30 days.",
                            "basis": basis,
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                # 3) quote from stored session text -> still passes!
                [
                    ModelStreamEvent.tool_call(
                        id="call-stored-quote",
                        name="remember_knowledge",
                        arguments={
                            "text": (
                                "Returns are accepted within 30 days.\n"
                                'Quote: "Returns are accepted within 30 days of delivery."'
                            ),
                            "basis": basis,
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                scripted_structured_output(
                    {"summary": "Recorded returns window from the shown page."}
                ),
                # Run 3 (session id not in shown_pages) -> rejected with source_unknown.
                [
                    ModelStreamEvent.tool_call(
                        id="call-unknown-source",
                        name="remember_knowledge",
                        arguments={
                            "text": (
                                'Weekend support is closed.\nQuote: "Weekend support is closed."'
                            ),
                            "basis": basis,
                        },
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                scripted_structured_output({"summary": "No source recorded for this session."}),
            ]
        )
        app = CayuApp(
            session_store=InMemorySessionStore(),
            knowledge_store=store,
            knowledge_access_scope=scope,
            enable_logging=False,
        )
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=store,
                knowledge_access_scope=scope,
            ),
            default=True,
        )
        register_page_reader(app, shown_pages, model="scripted")

        def _tool_results(request_index: int) -> dict[str, ToolResultPart]:
            return {
                part.tool_call_id: part
                for message in provider.requests[request_index].messages
                for part in message.content
                if isinstance(part, ToolResultPart)
            }

        try:
            session_id = "page-run-1"
            outcome = await summarize_page(app, pages, shown_pages, url=url, session_id=session_id)
            assert outcome.ok
            assert outcome.structured_output is not None
            assert outcome.structured_output.output == {
                "summary": "Standard orders over 500 ship free; returns take 30 days."
            }

            run1_results = _tool_results(3)
            no_basis = run1_results["call-no-basis"]
            assert no_basis.is_error
            assert "basis" in no_basis.content

            invented = run1_results["call-invented-quote"]
            assert not invented.is_error
            assert "quote_not_in_source" in invented.content
            assert (invented.structured or {})["activation_code"] == "quote_not_in_source"
            assert (invented.structured or {})["written"] is False

            kept = run1_results["call-matching-quote"]
            assert not kept.is_error
            assert (kept.structured or {})["status"] == "pending"

            pending = await store.list_entries(
                KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]),
                access_scope=scope,
            )
            assert len(pending.entries) == 1
            first_entry = pending.entries[0].entry
            assert first_entry.status is KnowledgeStatus.PENDING
            assert 'Quote: "Orders over  500\nship free on the standard plan."' in first_entry.text

            first_receipt = await store.load_entry_activation_receipt(
                first_entry.id, revision=first_entry.revision, access_scope=scope
            )
            assert first_receipt is not None
            assert (
                first_receipt.authority.decision.disposition
                is KnowledgeActivationDisposition.ROUTE_TO_REVIEW
            )
            assert first_receipt.authority.decision.code == "quote_checked"
            assert first_receipt.authority.decision.policy_identity == namespace["POLICY_IDENTITY"]
            assert first_receipt.authority.decision.policy_version == namespace["POLICY_VERSION"]

            # Change the page in the application's source; the session's stored text still holds.
            pages[url] = (
                "Shipping policy\n"
                "Orders over 1000 ship free on the standard plan.\n"
                "Returns are accepted within 14 days of delivery.\n"
            )

            with pytest.raises(ValueError, match="new session ID"):
                await summarize_page(app, pages, shown_pages, url=url, session_id=session_id)
            assert shown_pages[session_id] == original_page

            follow_up = await send_turn(
                app,
                TurnRequest(
                    agent_name="page-reader",
                    session_id=session_id,
                    messages=[Message.text("user", "Remember the returns rule too.")],
                    structured_output=summary_output,
                ),
            )
            assert follow_up.ok

            run2_results = _tool_results(7)
            assert (run2_results["call-mutated-quote"].structured or {})[
                "activation_code"
            ] == "quote_not_in_source"
            assert (run2_results["call-missing-quote"].structured or {})[
                "activation_code"
            ] == "quote_missing"
            stored_quote = run2_results["call-stored-quote"]
            assert (stored_quote.structured or {})["status"] == "pending"

            pending_after = await store.list_entries(
                KnowledgeListQuery(statuses=[KnowledgeStatus.PENDING]),
                access_scope=scope,
            )
            assert len(pending_after.entries) == 2
            second_entry = next(
                item.entry for item in pending_after.entries if item.entry.id != first_entry.id
            )
            second_receipt = await store.load_entry_activation_receipt(
                second_entry.id, revision=second_entry.revision, access_scope=scope
            )
            assert second_receipt is not None
            assert second_receipt.authority.decision.code == "quote_checked"
            assert (
                second_receipt.authority.decision.disposition
                is KnowledgeActivationDisposition.ROUTE_TO_REVIEW
            )

            # A session whose page was never stored is rejected with source_unknown.
            unknown_outcome = await run_to_completion(
                app,
                RunRequest(
                    agent_name="page-reader",
                    session_id="unrecorded-session",
                    messages=[Message.text("user", "Remember the returns rule.")],
                    structured_output=summary_output,
                ),
            )
            assert unknown_outcome.ok
            run3_results = _tool_results(9)
            assert (run3_results["call-unknown-source"].structured or {})[
                "activation_code"
            ] == "source_unknown"
        finally:
            await app.aclose()

    asyncio.run(run())
