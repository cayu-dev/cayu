"""An agent's recheck started at use reads knowledge with its own agent's scope, whatever
agent's use started it; it still runs inside the caller's session labels and member
binding, and callers under different bindings never share a run."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from tests.core.test_knowledge_agent_checks import (
    AGENT,
    MODEL,
    NAMESPACE,
    USAGE,
    _answer,
    _check,
    _entry,
    _recheck_sessions,
    stores,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)
from tests.core.test_knowledge_agent_checks_at_use import WAIT

from cayu._resource_access_binding import ResourceExecutionBinding
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.deadlines import ExecutionDeadline, bind_execution_deadline
from cayu.evals.testing import ScriptedModelProvider, model_facing_text
from cayu.knowledge.access import agent_knowledge_scope, session_knowledge_labels
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    KnowledgeCheckBinding,
    KnowledgeChecks,
    knowledge_check_producer,
    scoped_knowledge_reader,
)
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import knowledge_evidence_audience, knowledge_flag_key
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.knowledge.scopes import AgentKnowledgeScope, inherited_agent_knowledge_lineage
from cayu.notices import InMemoryNoticeStore, notice_text_audience
from cayu.providers import ModelRequest, ModelStreamEvent, UsageDialect
from cayu.resource_access import ResourceAccessPolicy, encode_scope, execution_access
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.sessions.records import SessionStatus
from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

pytestmark = pytest.mark.anyio

ALL = KnowledgeAccessScope.privileged()
REF = KnowledgeRevisionRef(entry_id="parse-note", revision=1)
REASON = "function_changed"
#: The recheck agent's own registered scope: its namespace, and one more to read.
OWN = AgentKnowledgeScope(namespace=NAMESPACE, read_namespaces=("elsewhere",))
#: A reading subagent's scope: its own namespace only.
READER_AGENT = AgentKnowledgeScope(namespace=NAMESPACE)
#: Another reading subagent's: its own namespace and one the recheck agent doesn't read.
OTHER_AGENT = AgentKnowledgeScope(namespace=NAMESPACE, read_namespaces=("unrelated",))
#: A store scope pinning, by session, a team the check doesn't declare.
BY_TEAM = ALL.model_copy(update={"session_label_keys": ("team",)})


class ReadOthers(Tool):
    """The recheck agent's tool: reads the other notes with ``scope`` and says whether
    it found any. Each call's finds are kept in ``found``."""

    spec = ToolSpec(
        name="read_other",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=1024,
    )

    def __init__(self, store: Any, scope: KnowledgeAccessScope, ids: tuple[str, ...]) -> None:
        self.store = store
        self.scope = scope
        self.ids = ids
        self.found: list[list[str]] = []

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        found = [
            entry_id
            for entry_id in self.ids
            if await self.store.get_entry(entry_id, access_scope=self.scope) is not None
        ]
        self.found.append(found)
        return ToolResult(content=f"other={'read' if found else 'none'}")


class Judge(ScriptedModelProvider):
    """Reads the other notes, then answers wrong only when it found one. Its first step
    waits for ``go`` when the test holds it."""

    def __init__(self, *, held: bool = False) -> None:
        super().__init__([], billing_provider_name="openai", usage_dialect=UsageDialect.OPENAI)
        self.go = asyncio.Event()
        if not held:
            self.go.set()

    async def stream(self, request: ModelRequest):
        text = model_facing_text(request)
        if "other=" not in text:
            await self.go.wait()
            events = [
                ModelStreamEvent.tool_call(id="read", name="read_other", arguments={}),
                ModelStreamEvent.completed(USAGE),
            ]
        elif "other=read" in text:
            events = _answer("wrong", reason="It changed.", evidence="The other note says so.")
        else:
            events = _answer("still_correct")
        for event in events:
            yield event


def _app(tool: Tool, provider: ScriptedModelProvider, **options: Any) -> CayuApp:
    app = CayuApp(enable_logging=False, **options)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name=AGENT, model=MODEL), tools=[tool], knowledge_scope=OWN)
    return app


async def _notes(store: Any, notices: Any) -> None:
    await store.create_entry(_entry(), access_scope=ALL)
    await _notes_other(store)


async def _notes_other(store: Any) -> None:
    await store.create_entry(
        _entry("other-note").model_copy(
            update={"namespace": "elsewhere", "basis": [], "labels": {"team": "b"}}
        ),
        access_scope=ALL,
    )


@contextlib.contextmanager
def _narrowed(how: str) -> Iterator[None]:
    """A reader's own narrowing: the knowledge scope of the subagent reading."""

    if how == "lineage":
        with agent_knowledge_scope(READER_AGENT):
            yield
    elif how == "other lineage":
        with agent_knowledge_scope(OTHER_AGENT):
            yield
    else:
        yield


async def _use(store: Any, checks: KnowledgeChecks, notices: Any) -> Any:
    return await knowledge_use_notes(
        [REF],
        flags=notices,
        knowledge=scoped_knowledge_reader(store, ALL),
        checks=KnowledgeCheckBinding(checks, notices=notices),
    )


async def test_a_narrowed_reader_starts_a_recheck_that_reads_with_its_agents_own_scope(
    stores,  # noqa: F811
) -> None:
    store, notices = stores
    await _notes(store, notices)
    tool = ReadOthers(store, ALL, ("other-note",))
    app = _app(tool, Judge())
    try:
        checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
        with _narrowed("lineage"):
            narrowed = await _use(store, checks, notices)
        wide = await _use(store, checks, notices)
        [session] = await _recheck_sessions(app)
    finally:
        await app.aclose()

    # The run read the other note, which the reader's own reads could not reach, and so
    # found the entry wrong, as a scheduled pass would.
    assert tool.found == [["other-note"]]
    notice = await notices.get_notice(knowledge_flag_key(REF, REASON))
    assert notice is not None and notice.status == "open"
    # Its evidence is for readers of what the recheck agent's own scope read.
    audience = knowledge_evidence_audience([OWN.narrow(ALL, write=False)])
    assert notice_text_audience(notice) == audience
    # The recheck session keeps only its own agent's scope, not the reader's.
    assert inherited_agent_knowledge_lineage(session.metadata).scopes == (OWN,)
    [titled] = narrowed.flags[REF]
    [shown] = wide.flags[REF]
    assert titled.title == shown.title
    assert shown.text is not None and "other note" in shown.text
    # The narrowed reader's scope doesn't cover the audience: the title alone.
    assert titled.text is None


async def test_readers_narrowed_differently_share_one_run_and_its_verdict(
    stores,  # noqa: F811
) -> None:
    store, notices = stores
    await _notes(store, notices)
    tool = ReadOthers(store, ALL, ("other-note",))
    provider = Judge(held=True)
    app = _app(tool, provider)
    try:
        check = _check(app, at_use="budget", at_use_wait_seconds=WAIT)
        checks = KnowledgeChecks([check])

        async def use(how: str) -> Any:
            with _narrowed(how):
                return await _use(store, checks, None)

        # Whichever reader starts the run, the others join it.
        both = asyncio.gather(use("lineage"), use("other lineage"), use("none"))
        async with asyncio.timeout(WAIT):
            while not any(shared.waiting == 3 for shared in check.run._running.values()):
                await asyncio.sleep(0)
        provider.go.set()
        results = await both
        sessions = await _recheck_sessions(app)
    finally:
        await app.aclose()

    assert len(sessions) == 1
    assert tool.found == [["other-note"]]
    for result in results:
        [flag] = result.flags[REF]
        assert flag.reason == REASON


async def test_the_run_never_reads_outside_its_agents_scope_or_the_entrys_labels(
    stores,  # noqa: F811
) -> None:
    store, notices = stores
    await store.create_entry(
        _entry().model_copy(update={"labels": {"org": "acme"}}), access_scope=ALL
    )
    # In the agent's namespaces but another organization's; and the entry's organization
    # but a namespace the agent doesn't read.
    await store.create_entry(
        _entry("other-org").model_copy(
            update={"namespace": "elsewhere", "basis": [], "labels": {"org": "globex"}}
        ),
        access_scope=ALL,
    )
    await store.create_entry(
        _entry("outside").model_copy(
            update={"namespace": "outside", "basis": [], "labels": {"org": "acme"}}
        ),
        access_scope=ALL,
    )
    by_org = ALL.model_copy(update={"session_label_keys": ("org",)})
    tool = ReadOthers(store, by_org, ("other-org", "outside"))
    app = _app(tool, Judge())
    try:
        checks = KnowledgeChecks(
            [_check(app, at_use="budget", at_use_wait_seconds=WAIT, pinned_label_keys={"org"})]
        )
        # A reader pinned to the same organization, but with no agent narrowing at all.
        with session_knowledge_labels({"org": "acme"}):
            await _use(store, checks, notices)
    finally:
        await app.aclose()

    assert tool.found == [[]]
    assert await notices.get_notice(knowledge_flag_key(REF, REASON)) is None
    assert await store.read_confirmation(REF.entry_id, access_scope=ALL) is not None


async def test_the_readers_session_labels_still_bound_the_run_at_use(
    stores,  # noqa: F811
) -> None:
    store, notices = stores
    await _notes(store, notices)
    await store.create_entry(
        _entry("team-a-note").model_copy(
            update={"namespace": "elsewhere", "basis": [], "labels": {"team": "a"}}
        ),
        access_scope=ALL,
    )
    tool = ReadOthers(store, BY_TEAM, ("other-note", "team-a-note"))
    app = _app(tool, Judge())
    try:
        checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
        # Unbound, a store pinning a key the check doesn't declare reads only the
        # reader's team, as before: the run is started inside the reader's labels.
        with session_knowledge_labels({"team": "a"}), _narrowed("lineage"):
            await _use(store, checks, notices)
    finally:
        await app.aclose()

    assert tool.found == [["team-a-note"]]


class _Members(ResourceAccessPolicy):
    """Every member may do everything; members differ only in who they are."""

    authority = "own-access-test"
    every = (SessionAccessRule(allow_all=True),)
    scope = SessionAccessScope(
        read=every,
        create=every,
        modify=every,
        delete=every,
        execute=every,
        inspect_state=every,
        update_labels=every,
        relabel=every,
    )

    async def resolve(self, subject: str) -> SessionAccessScope:
        return self.scope


POLICY = _Members()


def _member(name: str) -> ResourceExecutionBinding:
    return ResourceExecutionBinding(
        authority=POLICY.authority, subject=name, admitted_json=encode_scope(POLICY.scope)
    )


@contextlib.asynccontextmanager
async def _as(member: str | None, labels: dict[str, str] | None = None) -> AsyncIterator[None]:
    if member is None:
        yield
        return
    async with execution_access(_member(member), POLICY, labels or {}):
        yield


@pytest.mark.parametrize("mode", ["wait", "proceed"])
@pytest.mark.parametrize(
    ("second", "runs"),
    [("alice", 1), ("bob", 2), (None, 2)],
)
async def test_readers_share_a_run_only_under_the_same_binding(mode, second, runs) -> None:
    store = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    await _notes(store, notices)
    # Bound work reads only with keys its binding's labels give; this one pins none.
    tool = ReadOthers(store, ALL, ("other-note",))
    provider = Judge(held=True)
    app = _app(tool, provider, resource_access_policy=POLICY)
    try:
        check = _check(app, at_use="budget", at_use_wait_seconds=WAIT)
        checks = KnowledgeChecks([check], while_rechecking=mode)

        async def use(member: str | None) -> Any:
            async with _as(member):
                return await _use(store, checks, None)

        first = asyncio.ensure_future(use("alice"))
        async with asyncio.timeout(WAIT):
            while not check.run._running:
                await asyncio.sleep(0)
        second_use = asyncio.ensure_future(use(second))
        async with asyncio.timeout(WAIT):
            if mode == "wait":
                while sum(shared.waiting for shared in check.run._running.values()) < 2:
                    await asyncio.sleep(0)
            else:
                # A use that proceeds returns at once; its recheck, if any, runs on.
                await asyncio.gather(first, second_use)
                while len(check.run._running) < runs:
                    await asyncio.sleep(0)
        provider.go.set()
        await asyncio.gather(first, second_use)
        async with asyncio.timeout(WAIT):
            while checks.health().running or checks.health().rechecking:
                await asyncio.sleep(0.01)
        sessions = await _recheck_sessions(app)
    finally:
        await app.aclose()

    assert len(sessions) == runs
    assert tool.found == [["other-note"]] * runs


@pytest.mark.parametrize(("pinned", "runs"), [(True, 1), (False, 2)])
async def test_one_member_in_differently_labelled_sessions_shares_a_run_when_labels_are_pinned(
    pinned, runs
) -> None:
    store = InMemoryKnowledgeStore()
    await store.create_entry(
        _entry().model_copy(update={"labels": {"org": "acme"}}), access_scope=ALL
    )
    await _notes_other(store)
    tool = ReadOthers(store, ALL, ("other-note",))
    provider = Judge(held=True)
    app = _app(tool, provider, resource_access_policy=POLICY)
    try:
        options: dict[str, Any] = {"pinned_label_keys": {"org"}} if pinned else {}
        check = _check(app, at_use="budget", at_use_wait_seconds=WAIT, **options)
        checks = KnowledgeChecks([check])

        async def use(project: str) -> Any:
            async with _as("alice", {"project": project}):
                return await _use(store, checks, None)

        both = asyncio.gather(use("x"), use("y"))
        async with asyncio.timeout(WAIT):
            while sum(shared.waiting for shared in check.run._running.values()) < 2:
                await asyncio.sleep(0)
        provider.go.set()
        await both
        sessions = await _recheck_sessions(app)
    finally:
        await app.aclose()

    # With pinned keys the run carries the entry's labels and none of the caller's, so
    # one run serves both sessions; without, each run takes its caller's labels.
    assert len(sessions) == runs
    assert sorted(tuple(sorted(session.labels.items())) for session in sessions) == (
        [(("org", "acme"),)] if pinned else [(("project", "x"),), (("project", "y"),)]
    )


async def test_under_a_binding_a_store_pinning_an_undeclared_key_is_refused() -> None:
    store = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    await _notes(store, notices)
    tool = ReadOthers(store, BY_TEAM, ("other-note",))
    app = _app(tool, Judge(), resource_access_policy=POLICY)
    try:
        checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
        # The member's session carries no team: the read is refused, not left unpinned.
        async with _as("alice"):
            await _use(store, checks, notices)
        [session] = await _recheck_sessions(app)
    finally:
        await app.aclose()

    assert tool.found == []
    assert session.status is SessionStatus.FAILED
    assert await notices.get_notice(knowledge_flag_key(REF, REASON)) is None
    assert await store.read_confirmation(REF.entry_id, access_scope=ALL) is None


async def test_the_callers_execution_deadline_still_bounds_the_run(stores) -> None:  # noqa: F811
    store, notices = stores
    await _notes(store, notices)
    tool = ReadOthers(store, ALL, ("other-note",))
    app = _app(tool, Judge())
    try:
        checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
        enclosing = ExecutionDeadline.after(600)
        with bind_execution_deadline(enclosing), _narrowed("lineage"):
            await _use(store, checks, notices)
        [session] = await _recheck_sessions(app)
        spent = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
        with bind_execution_deadline(ExecutionDeadline.after(0)), _narrowed("lineage"):
            await _use(store, spent, InMemoryNoticeStore())
        after = await _recheck_sessions(app)
    finally:
        await app.aclose()

    # The run started inside the caller's deadline, neither lost nor extended.
    assert session.execution_deadline.expires_at == enclosing.expires_at
    # One whose time is already spent starts no run.
    assert [found.id for found in after] == [session.id]


async def test_a_scheduled_pass_reads_as_a_narrowed_readers_recheck_now_does(
    stores,  # noqa: F811
) -> None:
    store, notices = stores
    await _notes(store, notices)
    tool = ReadOthers(store, ALL, ("other-note",))
    app = _app(tool, Judge())
    try:
        checks = KnowledgeChecks([_check(app)])
        producer = knowledge_check_producer(
            checks, store, notices, namespace=NAMESPACE, access_scope=ALL
        )
        await KnowledgeFlagMaintenance(
            store, notices, namespace=NAMESPACE, access_scope=ALL, producers=[producer]
        ).run()
    finally:
        await app.aclose()

    assert tool.found == [["other-note"]]
    notice = await notices.get_notice(knowledge_flag_key(REF, REASON))
    assert notice is not None
    assert notice_text_audience(notice) == knowledge_evidence_audience(
        [OWN.narrow(ALL, write=False)]
    )
