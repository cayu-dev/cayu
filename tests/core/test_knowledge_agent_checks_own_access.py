"""An agent's recheck started at use reads knowledge with its own agent's scope, whatever
agent's use started it; it still runs inside the caller's session labels and member
binding, and callers under different bindings never share a run. A still-correct verdict
from a run under a binding stands for that binding alone."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pytest
from tests.core.test_knowledge_agent_checks import (
    _OBSERVED,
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
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_check_producer,
    scoped_knowledge_reader,
)
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import knowledge_evidence_audience
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeRevisionRef
from cayu.knowledge.scopes import AgentKnowledgeScope, inherited_agent_knowledge_lineage
from cayu.notices import InMemoryNoticeStore, notice_text_audience
from cayu.providers import ModelRequest, ModelStreamEvent, UsageDialect
from cayu.resource_access import (
    ResourceAccessPolicy,
    current_binding,
    encode_scope,
    execution_access,
)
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


async def _use(
    store: Any, checks: KnowledgeChecks, notices: Any, ref: KnowledgeRevisionRef = REF
) -> Any:
    return await knowledge_use_notes(
        [ref],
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
    notice = await _flag_notice(notices)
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
    assert await _flag_notice(notices) is None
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
    assert await _flag_notice(notices) is None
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
    notice = await _flag_notice(notices)
    assert notice is not None
    assert notice_text_audience(notice) == knowledge_evidence_audience(
        [OWN.narrow(ALL, write=False)]
    )


async def _settled(checks: KnowledgeChecks) -> None:
    async with asyncio.timeout(WAIT):
        while checks.health().running or checks.health().rechecking:
            await asyncio.sleep(0.01)


async def _confirmation(store: Any) -> Any:
    return await store.read_confirmation(REF.entry_id, access_scope=ALL)


class ReadsUnbound(ReadOthers):
    """Finds the other note only in a run under no member binding: a bound run says
    still correct, an unbound one wrong."""

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        if current_binding() is not None:
            self.found.append([])
            return ToolResult(content="other=none")
        return await super().run(ctx, args)


def _plain(
    kind: str,
    fingerprints: dict[str, str | None],
    calls: list[str] | None = None,
    fresh_for: Any = None,
) -> KnowledgeCheck:
    """A plain check that watches ``kind`` and refreshes its item to
    ``fingerprints[kind]``, or can't tell while that is ``None``; each run is added to
    ``calls``."""

    async def run(subject: Any) -> KnowledgeCheckVerdict:
        if calls is not None:
            calls.append(kind)
        found = fingerprints[kind]
        if found is None:
            return KnowledgeCheckVerdict.cannot_tell()
        [item] = [item for item in subject.entry.basis if item.kind == kind]
        return KnowledgeCheckVerdict.still_correct(
            [KnowledgeBasisRefresh(kind=kind, reference=item.reference, fingerprint=found)]
        )

    return KnowledgeCheck(
        id=f"plain-{kind}",
        reasons=frozenset({f"{kind}_changed"}),
        run=run,
        basis_kinds=frozenset({kind}),
        fresh_for=fresh_for,
    )


Z = timedelta(0)
#: Step: who reads (a member, or ``None`` unbound), how long after the previous step,
#: and the fingerprints the plain checks find from then on.
_Step = tuple[str | None, timedelta, dict[str, str | None] | None]


async def _runs(
    steps: list[_Step],
    *,
    watched: dict[str, str | None] | None = None,
    mode: Literal["wait", "proceed"] = "wait",
    tool: type[ReadOthers] = ReadOthers,
    between: Any = None,
    calls: list[str] | None = None,
    plain_fresh_for: Any = None,
    agent_options: dict[str, Any] | None = None,
    registry_options: dict[str, Any] | None = None,
    provider: ScriptedModelProvider | None = None,
    after: Any = None,
    store: Any = None,
) -> tuple[list[int], list[Any], Any, Any]:
    """Run each step's use and count the recheck sessions after it. ``watched`` gives
    plain checks by kind (a watched revision); without it the revision is unwatched.
    ``between(index, store)`` runs before each step and may return the revision that
    step reads. ``calls`` collects the plain checks' runs; the other options go to the
    plain checks, the agent check, the registry and the app."""

    store = InMemoryKnowledgeStore() if store is None else store
    notices = InMemoryNoticeStore()
    entry = _entry()
    if watched and "ticket" in watched:
        ticket = KnowledgeBasisItem(
            kind="ticket", reference="ORD-1", fingerprint="t1", observed_at=_OBSERVED
        )
        entry = entry.model_copy(update={"basis": [*entry.basis, ticket]})
    await store.create_entry(entry, access_scope=ALL)
    await _notes_other(store)
    # A plain reader finds nothing else (still correct); see ReadsUnbound.
    reads = tool(store, ALL, ("other-note",) if tool is ReadsUnbound else ())
    app = _app(reads, provider or Judge(), resource_access_policy=POLICY)
    # Started in the past, so a confirmation is never dated ahead of the store's clock.
    # It starts just over two days back: a test must not advance past the store's present.
    times = [datetime.now(UTC) - timedelta(days=2, hours=1)]
    counts: list[int] = []
    results: list[Any] = []
    try:
        registered = [
            _check(app, at_use="budget", at_use_wait_seconds=WAIT, **(agent_options or {}))
        ]
        fingerprints = watched if watched is not None else {}
        # One freshness for every plain check, or one per kind.
        fresh = plain_fresh_for if isinstance(plain_fresh_for, dict) else {}
        registered += [
            _plain(
                kind, fingerprints, calls, fresh.get(kind, plain_fresh_for if not fresh else None)
            )
            for kind in fingerprints
        ]
        checks = KnowledgeChecks(
            registered,
            while_rechecking=mode,
            clock=lambda: times[0],
            **(registry_options or {}),
        )
        ref = REF
        for index, (member, advance, found) in enumerate(steps):
            if between is not None:
                ref = await between(index, store) or ref
            times[0] += advance
            fingerprints.update(found or {})
            async with _as(member):
                results.append(await _use(store, checks, notices, ref))
            await _settled(checks)
            counts.append(len(await _recheck_sessions(app)))
            if after is not None:
                await after(index, store)
        confirmation = await _confirmation(store)
    finally:
        await app.aclose()
    return counts, results, confirmation, notices


def _checked(results: list[Any]) -> list[bool]:
    return [REF not in result.unchecked and not result.flags.get(REF) for result in results]


@pytest.mark.parametrize("mode", ["wait", "proceed"])
@pytest.mark.parametrize("other", ["bob", None])
async def test_a_bound_readers_still_correct_is_not_stored_for_other_readers(mode, other) -> None:
    counts, results, confirmation, _ = await _runs(
        [("alice", Z, None), (other, Z, None)], mode=mode
    )

    # The bound reader is shown the revision as checked (or being rechecked), but nothing
    # is stored for anyone else: the other reader runs its own recheck, and only a run
    # under no binding is stored as the revision's confirmation.
    assert REF not in results[0].unchecked
    assert counts == [1, 2]
    assert (confirmation is not None) is (other is None)


async def test_a_bound_verdict_lapses_after_its_rolling_ceiling() -> None:
    ceiling = timedelta(days=1)
    counts, results, _, _ = await _runs(
        [
            ("alice", Z, None),
            ("alice", ceiling - timedelta(seconds=1), None),
            ("alice", timedelta(seconds=1), None),
            ("alice", ceiling - timedelta(seconds=1), None),
        ],
        watched={"file": "v1"},
    )

    # Nothing durable backs it: a day after the run that gave it, the next use reruns,
    # and that run's verdict counts afresh.
    assert counts == [1, 1, 2, 2]
    assert all(_checked(results))


async def test_a_bound_verdict_that_stands_is_never_recorded_for_other_readers() -> None:
    stored: list[Any] = []

    async def look(index: int, store: Any) -> None:
        stored.append(await _confirmation(store))

    counts, results, _, _ = await _runs(
        [
            (None, Z, None),
            ("alice", timedelta(minutes=11), {"file": "v2"}),
            ("alice", timedelta(minutes=1), None),
            (None, timedelta(minutes=1), None),
        ],
        watched={"file": "v1"},
        between=look,
    )

    # The source moved after the unbound confirmation: the member reruns, then stands on
    # her own kept verdict; the unbound reader still runs its own recheck, and until it
    # does, the stored confirmation keeps its time and the old fingerprint.
    assert counts == [1, 2, 2, 3]
    assert _checked(results)[2]
    first, *bound = stored[1:]
    assert first is not None and [item.fingerprint for item in first.basis] == ["v1"]
    assert bound == [first, first]


async def test_bindings_a_then_b_then_a_each_keep_their_own_verdict() -> None:
    counts, _, confirmation, _ = await _runs(
        [("alice", Z, None), ("bob", Z, None), ("alice", Z, None), ("bob", Z, None)]
    )

    assert counts == [1, 2, 2, 2]
    assert confirmation is None


async def test_an_open_flag_of_the_checks_own_wins_over_a_bound_verdict() -> None:
    # The member's run says still correct; an unbound run then finds the entry wrong.
    counts, results, confirmation, notices = await _runs(
        [("alice", Z, None), (None, Z, None), ("alice", Z, None)], tool=ReadsUnbound
    )

    notice = await _flag_notice(notices)
    assert notice is not None and notice.status == "open"
    assert counts == [1, 2, 2]
    [flag] = results[2].flags[REF]
    assert flag.reason == REASON
    assert confirmation is None


async def test_a_bound_verdict_is_for_its_revision_only() -> None:
    async def edit(index: int, store: Any) -> KnowledgeRevisionRef | None:
        if index != 1:
            return None
        stored = await store.get_entry(REF.entry_id, access_scope=ALL)
        edited = stored.model_copy(update={"revision": 2, "text": "Edited."})
        await store.append_entry_revision(edited, expected_revision=1, access_scope=ALL)
        return KnowledgeRevisionRef(entry_id=REF.entry_id, revision=2)

    counts, _, _, _ = await _runs([("alice", Z, None), ("alice", Z, None)], between=edit)

    assert counts == [1, 2]


async def test_a_bound_and_an_unbound_reader_at_once_keep_their_own_verdicts() -> None:
    store = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    await _notes(store, notices)
    tool = ReadsUnbound(store, ALL, ("other-note",))
    provider = Judge(held=True)
    app = _app(tool, provider, resource_access_policy=POLICY)
    try:
        check = _check(app, at_use="budget", at_use_wait_seconds=WAIT)
        checks = KnowledgeChecks([check])

        async def use(member: str | None) -> Any:
            async with _as(member):
                return await _use(store, checks, notices)

        both = asyncio.gather(use("alice"), use(None))
        async with asyncio.timeout(WAIT):
            while sum(shared.waiting for shared in check.run._running.values()) < 2:
                await asyncio.sleep(0)
        provider.go.set()
        bound, unbound = await both
        sessions = await _recheck_sessions(app)
        confirmation = await _confirmation(store)
    finally:
        await app.aclose()

    # Two runs; the store holds the unbound run's verdict (wrong), never the bound
    # run's still correct, which only the member's own use was shown.
    assert len(sessions) == 2
    assert REF not in bound.unchecked and not bound.flags.get(REF)
    [flag] = unbound.flags[REF]
    assert flag.reason == REASON
    assert confirmation is None


async def test_a_bound_readers_wrong_verdict_is_flagged_for_every_reader_as_before() -> None:
    store = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    await _notes(store, notices)
    tool = ReadOthers(store, ALL, ("other-note",))
    app = _app(tool, Judge(), resource_access_policy=POLICY)
    try:
        checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
        async with _as("alice"):
            await _use(store, checks, notices)
        # The flag is the store's: an unbound reader is shown it and starts no run.
        unbound = await _use(store, checks, notices)
        sessions = await _recheck_sessions(app)
    finally:
        await app.aclose()

    notice = await _flag_notice(notices)
    assert notice is not None and notice.status == "open"
    [flag] = unbound.flags[REF]
    assert flag.reason == REASON
    assert len(sessions) == 1
    assert await _confirmation(store) is None


HOUR = timedelta(hours=1)
FIVE = timedelta(minutes=5)
TEN = timedelta(minutes=10)


class UnsureUnbound(ReadOthers):
    """Reads nothing; a run under no member binding is told it can't tell."""

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.found.append([])
        return ToolResult(
            content="other=none" if current_binding() is not None else "other=unknown"
        )


class Hesitant(Judge):
    """As ``Judge``, but answers can't tell to ``other=unknown``."""

    async def stream(self, request: ModelRequest):
        if "other=unknown" in model_facing_text(request):
            for event in _answer("cannot_tell"):
                yield event
            return
        async for event in super().stream(request):
            yield event


async def test_an_owed_change_a_binding_judged_stays_owed_for_every_other_reader() -> None:
    counts, results, _, _ = await _runs(
        [
            # Unbound: the recheck can't tell, so the change it watches is owed.
            (None, Z, None),
            # The member's run judges it, and her next use is spared.
            ("alice", timedelta(minutes=1), None),
            ("alice", timedelta(minutes=1), None),
            # Another binding is still owed it.
            ("bob", timedelta(minutes=1), None),
            # So is a reader under none, once its own can't-tell hold has passed.
            (None, timedelta(minutes=10), None),
            # A new change wakes it again for the member.
            ("alice", timedelta(minutes=1), {"file": "v3"}),
        ],
        watched={"file": "v2"},
        plain_fresh_for="every_use",
        agent_options={"fresh_for": HOUR},
        tool=UnsureUnbound,
        provider=Hesitant(),
    )

    assert counts == [1, 2, 2, 3, 4, 5]
    assert _checked(results)[1:3] == [True, True]


async def test_an_owed_change_owed_again_by_another_reader_is_owed_again_for_a_binding() -> None:
    counts, _, _, _ = await _runs(
        [
            ("alice", Z, None),
            # The source changes; an unbound run can't tell, so it is owed.
            (None, FIVE, {"file": "v2"}),
            # Alice's run settles it for her alone.
            ("alice", timedelta(minutes=1), None),
            # It changes again, and is owed again: nobody with her access judged that.
            (None, timedelta(minutes=1), {"file": "v3"}),
            ("alice", timedelta(minutes=1), None),
        ],
        watched={"file": "v1"},
        registry_options={"fresh_for": HOUR},
        tool=UnsureUnbound,
        provider=Hesitant(),
    )

    assert counts == [1, 2, 3, 3, 4]


async def test_a_binding_never_settles_an_owed_change_for_another_binding() -> None:
    counts, _, _, _ = await _runs(
        [
            # Bob's run keeps the revision fresh for him for the window.
            ("bob", Z, None),
            # The source changes; an unbound run can't tell, so the change is owed.
            (None, timedelta(minutes=1), {"file": "v2"}),
            # Alice's run judges it for her alone.
            ("alice", timedelta(minutes=1), None),
            # Bob is fresh, so only the owed change runs his recheck again; once he
            # has judged it, it is settled for him too.
            ("bob", timedelta(minutes=1), None),
            ("bob", timedelta(minutes=1), None),
        ],
        watched={"file": "v1"},
        registry_options={"fresh_for": HOUR},
        tool=UnsureUnbound,
        provider=Hesitant(),
    )

    assert counts == [1, 2, 3, 4, 4]


#: Uses, each (minutes after the previous one, the fingerprints the plain checks find
#: from then on, and whether the reader under test makes it or a reader under none),
#: run once with a reader under no binding as that reader and once with a member.
SEQUENCES: dict[str, list[tuple[float, dict[str, str | None] | None, bool]]] = {
    "steady": [(0, None, True), (15, None, True), (15, None, True)],
    "changed": [(0, {"file": "v2"}, True), (5, None, True), (5, None, True)],
    "change_in_floor": [
        (0, None, True),
        (2, {"file": "v2"}, True),
        (9, None, True),
        (1, None, True),
    ],
    "seconds_apart": [
        (0, None, True),
        (0.5, None, True),
        (0.5, {"file": "v2"}, True),
        (0.5, None, True),
    ],
    "cannot_tell": [(0, {"file": None}, True), (1, {"file": "v1"}, True), (5, None, True)],
    # The store moves a fingerprint keeping its confirmation's time, after the shadow.
    "stored_moves": [
        (0, None, False),
        (70, None, True),
        (5, {"file": "v2"}, False),
        (5, None, True),
        (15, None, True),
    ],
    # The shadow moves a fingerprint keeping its confirmation's time.
    "shadow_moves": [
        (0, None, False),
        (5, {"file": "v2"}, True),
        (5, None, True),
        (15, None, True),
    ],
}
KINDS: dict[str, dict[str, Any]] = {
    "until_changed": {},
    "own_window": {"agent_options": {"fresh_for": HOUR}},
    "registry_window": {"registry_options": {"fresh_for": HOUR}},
}
#: The plain checks beside the recheck: none, or their freshness.
COMPANIONS: dict[str, Any] = {
    "none": "none",
    "default": None,
    "every_use": "every_use",
    "window": TEN,
    "two": {"file": None, "ticket": HOUR},
}
#: One case for each kind and companion, and the sequences where the paths differ.
CASES = [
    *(("changed", kind, companion, "wait") for kind in KINDS for companion in list(COMPANIONS)[:4]),
    *(("change_in_floor", kind, "default", "wait") for kind in KINDS),
    ("seconds_apart", "until_changed", "default", "wait"),
    ("seconds_apart", "registry_window", "default", "wait"),
    ("cannot_tell", "until_changed", "default", "wait"),
    ("cannot_tell", "own_window", "every_use", "wait"),
    ("steady", "own_window", "window", "wait"),
    ("steady", "registry_window", "default", "wait"),
    ("changed", "until_changed", "default", "proceed"),
    ("changed", "own_window", "window", "proceed"),
    ("changed", "registry_window", "default", "proceed"),
    ("stored_moves", "until_changed", "two", "wait"),
    ("shadow_moves", "until_changed", "two", "wait"),
]


@pytest.mark.parametrize(("sequence", "kind", "companion", "mode"), CASES)
async def test_a_member_sees_and_pays_what_an_unbound_reader_does(
    sequence, kind, companion, mode
) -> None:
    async def trace(member: str | None) -> tuple[list[Any], Any]:
        calls: list[str] = []
        plain_runs: list[int] = []
        renewals: list[Any] = []

        async def after(index: int, store: Any) -> None:
            plain_runs.append(len(calls))
            renewals.append(await store.read_check_renewals(REF.entry_id, access_scope=ALL))

        steps = SEQUENCES[sequence]
        counts, results, confirmation, _ = await _runs(
            [(member if test else None, timedelta(minutes=m), found) for m, found, test in steps],
            watched=None
            if companion == "none"
            else {"file": "v1", "ticket": "t1"}
            if companion == "two"
            else {"file": "v1"},
            plain_fresh_for=COMPANIONS[companion],
            mode=mode,
            calls=calls,
            after=after,
            **KINDS[kind],
        )
        shown = [
            (
                REF in r.unchecked,
                REF in r.rechecking,
                sorted(f.reason for f in r.flags.get(REF, ())),
            )
            for r in results
        ]
        return list(zip(counts, plain_runs, shown, strict=True)), (confirmation, renewals[-1])

    unbound, _ = await trace(None)
    bound, (confirmation, renewed) = await trace("alice")

    # Runs of the recheck and of the plain checks, and what each use is shown, are the
    # same; and nothing the member's recheck found is in the store.
    assert bound == unbound
    if all(test for _, _, test in SEQUENCES[sequence]):
        assert confirmation is None
        assert "file-notes" not in renewed


async def test_a_members_plain_floor_spares_no_other_reader() -> None:
    calls: list[str] = []
    plain_runs: list[int] = []

    async def after(index: int, store: Any) -> None:
        plain_runs.append(len(calls))

    counts, _, _, _ = await _runs(
        [
            (None, Z, None),
            ("alice", timedelta(minutes=11), {"file": "v2"}),
            ("alice", timedelta(minutes=2), None),
            # Within the member's plain floor: an unbound reader still checks v2 itself.
            (None, timedelta(seconds=15), None),
        ],
        watched={"file": "v1"},
        calls=calls,
        after=after,
    )

    assert counts == [1, 2, 2, 3]
    assert plain_runs[3] == plain_runs[2] + 1


class Unidentified:
    """A store that can't be weakly referenced, so readers of it can't be told apart
    and the checks keep nothing for them."""

    __slots__ = ("store",)

    def __init__(self) -> None:
        self.store = InMemoryKnowledgeStore()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.store, name)


async def test_through_a_store_whose_readers_cant_be_told_apart_nothing_bound_is_stored() -> None:
    counts, results, confirmation, _ = await _runs(
        [("alice", Z, None), (None, Z, None)], tool=ReadsUnbound, store=Unidentified()
    )

    # Alice's run says still correct and keeps nothing; the unbound reader runs its own
    # recheck and finds the entry wrong.
    assert counts == [1, 2]
    assert _checked(results) == [True, False]
    assert confirmation is None


async def test_through_such_a_store_an_unbound_reader_still_stores_its_verdict() -> None:
    counts, _, confirmation, _ = await _runs(
        [(None, Z, None), (None, Z, None)], store=Unidentified()
    )

    assert counts == [1, 1]
    assert confirmation is not None


async def _flag_notice(notices):
    """The notice of the flag on ``REF`` for ``REASON``, in whichever store it names."""

    from cayu.knowledge.flags import current_knowledge_flags

    found = await current_knowledge_flags(
        notices, [REF], statuses=("open", "acknowledged", "resolved")
    )
    flags = [flag for flag in found.get(REF, ()) if flag.reason == REASON]
    return flags[0].notice if flags else None
