"""Who a notice's text may be shown to: kept beside the notice, bound to its text, and
recorded by an agent's recheck from what its run read."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, LiteralString, cast

import pytest
from tests.core.test_knowledge_agent_checks import (
    AGENT,
    MODEL,
    NAMESPACE,
    USAGE,
    _answer,
    _check,
    _entry,
    _scripted,
    _wrong_with,
    stores,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.context.base import ContextPolicy, ContextRequest
from cayu.knowledge.agent_checks import AgentRecheck
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_check_producer,
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import knowledge_correction_audience, knowledge_correction_id
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import (
    knowledge_evidence_audience,
    knowledge_flag,
    knowledge_flag_audience,
    knowledge_flag_key,
    raise_knowledge_flag,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.on_change import recheck_knowledge_on_change
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.knowledge.scopes import AgentKnowledgeScope
from cayu.notices import (
    NOTICE_RECORD_MAX_BYTES,
    NOTICE_TEXT_AUDIENCE_UNKNOWN,
    InMemoryNoticeStore,
    NoticeStore,
    notice_text_audience,
)
from cayu.providers import ModelStreamEvent
from cayu.storage import KnowledgeAccessScope
from cayu.storage._notice_schema import NOTICE_REVISION, NOTICE_TEXT_AUDIENCE_REVISION
from cayu.storage.migrations import REVISIONS, SchemaMode, SchemaTooOld, revision
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

pytestmark = pytest.mark.anyio

ALL = KnowledgeAccessScope.privileged()
NARROW = KnowledgeAccessScope.for_namespace("repository")
AUDIENCE = knowledge_evidence_audience([NARROW])
OTHER = KnowledgeAccessScope.for_namespace("elsewhere")
WIDER = knowledge_evidence_audience([OTHER])
UNKNOWN = knowledge_evidence_audience(None)
REF = KnowledgeRevisionRef(entry_id="parse-note", revision=1)


class _Backend:
    def __init__(self, name: str, tmp_path, request) -> None:
        self.name = name
        self.memory = InMemoryNoticeStore()
        if name == "sqlite":
            self.path = tmp_path / "notices.sqlite"
        elif name == "postgres":
            self.dsn = request.getfixturevalue("postgres_test_dsn")

    def open(self, schema_mode: SchemaMode = SchemaMode.CREATE) -> NoticeStore:
        if self.name == "memory":
            return self.memory
        if self.name == "sqlite":
            return SQLiteNoticeStore(self.path, schema_mode=schema_mode)
        from cayu.storage.notices_postgres import PostgresNoticeStore

        return PostgresNoticeStore(self.dsn, schema_mode=schema_mode)

    async def execute(self, sql: str, params: tuple = ()) -> list[tuple]:
        if self.name == "sqlite":
            connection = sqlite3.connect(self.path)
            try:
                rows = connection.execute(sql, params).fetchall()
                connection.commit()
                return rows
            finally:
                connection.close()
        import psycopg

        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            cur = await conn.execute(cast("LiteralString", sql.replace("?", "%s")), params)
            return await cur.fetchall() if cur.description else []


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def backend(request, tmp_path) -> _Backend:
    return _Backend(request.param, tmp_path, request)


def test_the_revision_adds_to_the_notices_and_keeps_their_floor() -> None:
    added = revision(NOTICE_TEXT_AUDIENCE_REVISION)
    assert added in REVISIONS
    assert added.kind == "additive"
    assert added.compatible_from == revision(NOTICE_REVISION).compatible_from


async def test_the_audience_is_written_with_the_text_and_kept_by_answers(backend) -> None:
    store = backend.open()
    try:
        raised = await store.raise_notice("k", "Title", text="Evidence", text_audience=AUDIENCE)
        assert notice_text_audience(raised) == AUDIENCE
        assert notice_text_audience(await store.get_notice("k")) == AUDIENCE
        # Raised again by a run with other access: the audience follows the new text.
        again = await store.raise_notice("k", "Title", text="Other", text_audience=WIDER)
        assert notice_text_audience(again) == WIDER and again.occurrence == 1
        acknowledged = await store.acknowledge_notice("k", 1, by="person")
        assert notice_text_audience(acknowledged) == WIDER
        [listed] = await store.list_notices(limit=5, statuses=("acknowledged",))
        assert notice_text_audience(listed) == WIDER
        # Raised with none: anyone who sees the notice reads its text again.
        assert notice_text_audience(await store.raise_notice("k", "Title", text="Plain")) is None
        resolved = await store.resolve_notice("k")
        assert resolved is not None and notice_text_audience(resolved) is None
        if backend.name != "memory":
            # Beside the record, never in it, so a release that predates it reads it.
            [(record,)] = await backend.execute("SELECT notice_json FROM cayu_notices")
            assert "text_audience" not in record
    finally:
        await store.close()


@pytest.mark.parametrize("name", ["sqlite", "postgres"])
async def test_text_rewritten_by_an_older_binary_is_not_trusted_to_its_audience(
    name, tmp_path, request
) -> None:
    backend = _Backend(name, tmp_path, request)
    store = backend.open()
    flag_key = knowledge_flag_key(REF, "function_changed")
    raised = await store.raise_notice(flag_key, "Title", text="Evidence", text_audience=AUDIENCE)
    # What a binary from before the column writes: the record only, the column untouched.
    rewritten = raised.model_copy(update={"text": "New evidence, read with other access."})
    await backend.execute(
        "UPDATE cayu_notices SET notice_json = ? WHERE notice_key = ?",
        (rewritten.model_dump_json(), flag_key),
    )
    try:
        notice = await store.get_notice(flag_key)
        assert notice is not None and notice.text == "New evidence, read with other access."
        assert notice_text_audience(notice) == NOTICE_TEXT_AUDIENCE_UNKNOWN
        flag = knowledge_flag(notice)
        assert flag is not None and knowledge_flag_audience(flag) == UNKNOWN
    finally:
        await store.close()


@pytest.mark.parametrize("name", ["sqlite", "postgres"])
async def test_a_database_before_the_revision_migrates_and_keeps_its_notices(
    name, tmp_path, request
) -> None:
    backend = _Backend(name, tmp_path, request)
    store = backend.open()
    await store.raise_notice("k", "Title", text="Evidence")
    await store.close()
    # Back to the revision before, as a release that shipped it left the database.
    await backend.execute("ALTER TABLE cayu_notices DROP COLUMN text_audience")
    await backend.execute(
        f"DELETE FROM cayu_schema_migrations WHERE revision >= {NOTICE_TEXT_AUDIENCE_REVISION}"
    )
    with pytest.raises(SchemaTooOld, match="requires >= "):
        validating = backend.open(SchemaMode.VALIDATE)
        try:
            await validating.get_notice("k")  # PostgreSQL checks on first use.
        finally:
            await validating.close()
    store = backend.open(SchemaMode.MIGRATE)
    try:
        kept = await store.get_notice("k")
        raised = await store.raise_notice("k", "Title", text="Evidence", text_audience=AUDIENCE)
    finally:
        await store.close()
    assert kept is not None and kept.text == "Evidence" and notice_text_audience(kept) is None
    assert notice_text_audience(raised) == AUDIENCE


def test_an_audience_holds_scope_fields_once_each_and_only_digests_of_predicates() -> None:
    assert knowledge_evidence_audience([NARROW, NARROW.model_copy()]) == AUDIENCE
    [scope] = json.loads(AUDIENCE)["scopes"]
    assert set(scope) <= set(KnowledgeAccessScope.model_fields)
    from cayu.resource_access import encode_scope
    from cayu.sessions._access_rules import (
        SessionAccessRule,
        SessionAccessScope,
        SessionAccessSelector,
    )

    def recorded(org: str) -> tuple[str, set[str]]:
        rule = SessionAccessRule(selectors=(SessionAccessSelector(key="org", values=(org,)),))
        bound = encode_scope(SessionAccessScope(read=(rule,)))
        audience = knowledge_evidence_audience(
            [NARROW.model_copy(update={"resource_constraints": (bound,)})]
        )
        return audience, set(json.loads(audience)["scopes"][0]["resource_constraint_sha256"])

    acme, acme_digests = recorded("acme")
    # A member binding's predicates are kept only as digests, never as text. A reader
    # covers them when its own predicates' digests are all there: the same binding's do,
    # another member's don't.
    assert "acme" not in acme and "resource_constraints" not in acme
    assert recorded("acme")[1] <= acme_digests
    assert not recorded("globex")[1] <= acme_digests


@pytest.mark.parametrize(
    "audience", ["not json", "x" * (NOTICE_RECORD_MAX_BYTES + 1), "{}", "[" * 100_000]
)
def test_a_verdict_with_an_audience_that_isnt_one_still_flags_for_all_knowledge(audience):
    evidence = KnowledgeContradictionEvidence(source="a check", summary="It changed.")
    verdict = KnowledgeCheckVerdict.wrong("function_changed", evidence, audience=audience)
    assert verdict.audience == UNKNOWN


class _Sessions:
    def __init__(self, found: dict[str, list[Any]] | None) -> None:
        self.found = found

    async def list_sessions(self, query: Any) -> Any:
        if self.found is None:
            raise OSError("unavailable")
        field = "parent" if query.parent_session_id else "root"
        return SimpleNamespace(sessions=self.found.get(field, []))


_RUN = SimpleNamespace(id="knowledge-recheck-1")


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        ({}, AUDIENCE),
        # Only the run itself names itself as root.
        ({"root": [_RUN]}, AUDIENCE),
        # A child, or a session rooted in the run, may have read outside what was
        # recorded; so may sessions that can't be listed.
        ({"parent": [object()]}, UNKNOWN),
        ({"root": [_RUN, SimpleNamespace(id="later")]}, UNKNOWN),
        (None, UNKNOWN),
    ],
)
async def test_work_a_run_handed_on_makes_its_audience_all_knowledge(found, expected):
    recheck = AgentRecheck.__new__(AgentRecheck)
    recheck.check_id = "notes"
    recheck.app = SimpleNamespace(session_store=_Sessions(found))
    async with asyncio.timeout(30) as budget:
        assert await recheck._audience(_RUN.id, [NARROW], budget) == expected


class ReadOther(Tool):
    """The recheck agent's tool: reads another note with all knowledge in view."""

    spec = ToolSpec(
        name="read_other",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=1024,
    )

    def __init__(self, store: Any) -> None:
        self.store = store

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        other = await self.store.get_entry("other-note", access_scope=ALL)
        return ToolResult(content=f"other={'read' if other else 'none'}")


class RecallsOneNamespace(ContextPolicy):
    """Reads knowledge while the recheck's context is built, as recall would."""

    def __init__(self, store: Any) -> None:
        self.store = store

    async def build(self, request: ContextRequest) -> list:
        await self.store.get_entry("parse-note", access_scope=NARROW)
        return list(request.messages)


def _recheck_app(store: Any, answer: list | None = None, *, read: bool = True) -> CayuApp:
    app = CayuApp(enable_logging=False)
    steps = [
        ModelStreamEvent.tool_call(id="read", name="read_other", arguments={}),
        ModelStreamEvent.completed(USAGE),
    ]
    answer = answer or _answer("wrong", reason="It changed.", evidence="The other note says so.")
    app.register_provider(_scripted(*([steps] if read else []), answer), default=True)
    app.register_agent(
        AgentSpec(name=AGENT, model=MODEL),
        tools=[ReadOther(store)],
        context_policy=RecallsOneNamespace(store),
        knowledge_scope=AgentKnowledgeScope(namespace=NAMESPACE, read_namespaces=("elsewhere",)),
    )
    return app


def _expected() -> str:
    # What the run's agent scope let each read reach: its tool asked for everything, its
    # context for one namespace.
    agent = AgentKnowledgeScope(namespace=NAMESPACE, read_namespaces=("elsewhere",))
    return knowledge_evidence_audience(
        [agent.narrow(ALL, write=False), agent.narrow(NARROW, write=False)]
    )


@pytest.mark.parametrize("trigger", ["at_use", "scheduled", "on_change"])
async def test_a_recheck_records_what_its_tools_and_context_read(stores, trigger) -> None:  # noqa: F811
    store, notices = stores
    await store.create_entry(_entry(), access_scope=ALL)
    await store.create_entry(
        _entry("other-note").model_copy(update={"namespace": "elsewhere", "basis": []}),
        access_scope=ALL,
    )
    app = _recheck_app(store)
    try:
        checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=30)])
        if trigger == "at_use":
            await knowledge_use_notes(
                [REF],
                flags=notices,
                knowledge=scoped_knowledge_reader(store, ALL),
                checks=KnowledgeCheckBinding(checks, notices=notices),
            )
        elif trigger == "scheduled":
            producer = knowledge_check_producer(
                checks, store, notices, namespace=NAMESPACE, access_scope=ALL
            )
            maintenance = KnowledgeFlagMaintenance(
                store, notices, namespace=NAMESPACE, access_scope=ALL, producers=[producer]
            )
            await maintenance.run()
            first = await _flag_notice(notices, "function_changed")
            # The next pass keeps the flag it can't rerun for, and raises it again as it was.
            await maintenance.run()
            kept = await _flag_notice(notices, "function_changed")
            assert first is not None and kept is not None
            assert kept.text == first.text and notice_text_audience(kept) == _expected()
        else:
            await recheck_knowledge_on_change(
                checks,
                store,
                notices,
                kind="file",
                reference="example/orders.py",
                access_scope=ALL,
                deadline_seconds=30,
            )
    finally:
        await app.aclose()

    notice = await _flag_notice(notices, "function_changed")
    assert notice is not None and notice.text is not None and "other note" in notice.text
    assert notice_text_audience(notice) == _expected()


async def test_a_proposal_keeps_its_own_runs_audience_and_none_survives_a_keep(stores) -> None:  # noqa: F811
    store, notices = stores
    await store.create_entry(_entry(), access_scope=ALL)
    await store.create_entry(
        _entry("other-note").model_copy(update={"namespace": "elsewhere", "basis": []}),
        access_scope=ALL,
    )
    proposal_id = knowledge_correction_id(REF, "function_changed")

    async def scheduled(app: CayuApp) -> None:
        try:
            checks = KnowledgeChecks([_check(app, fresh_for=timedelta(seconds=1))])
            producer = knowledge_check_producer(
                checks, store, notices, namespace=NAMESPACE, access_scope=ALL
            )
            await KnowledgeFlagMaintenance(
                store, notices, namespace=NAMESPACE, access_scope=ALL, producers=[producer]
            ).run(now=datetime.now(UTC) + timedelta(minutes=5))
        finally:
            await app.aclose()

    await scheduled(_recheck_app(store, _wrong_with("Quoted from elsewhere.")))
    proposal = await store.get_entry(proposal_id, access_scope=ALL)
    assert proposal is not None and knowledge_correction_audience(proposal) == _expected()
    # Only scope shapes and predicate digests are kept, readable with the proposal.
    recorded = json.loads(proposal.metadata["cayu:correction"]["audience"])
    for scope in json.loads(recorded["audience"])["scopes"]:
        assert set(scope) <= {*KnowledgeAccessScope.model_fields, "resource_constraint_sha256"}

    # A later run that reads less raises the flag again: the proposal, written once, keeps
    # the audience of the run that wrote it.
    await scheduled(_recheck_app(store, _wrong_with("Something else."), read=False))
    flag = knowledge_flag(await _flag_notice(notices, "function_changed"))
    assert flag is not None and knowledge_flag_audience(flag) != _expected()
    kept = await store.get_entry(proposal_id, access_scope=ALL)
    assert kept is not None and knowledge_correction_audience(kept) == _expected()
    # Text changed after it was written: who it is for can't be told.
    assert knowledge_correction_audience(kept.model_copy(update={"text": "Edited."})) == UNKNOWN

    # Kept by a person, the correction becomes the entry's next revision without it.
    from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

    await KnowledgeReviewWorkflow(store, access_scope=ALL).keep(
        proposal_id, operation_id="keep-1", reviewer_identity="person", reviewer_version="1"
    )
    applied = await store.get_entry(REF.entry_id, access_scope=ALL)
    assert applied is not None and applied.revision == 2
    assert "audience" not in json.dumps(applied.metadata)


def _proposal(author: Any = None, session_id: str | None = None, audience: str | None = None):
    from cayu.knowledge.checks import KnowledgeCorrection
    from cayu.knowledge.corrections import CHECK_CORRECTION_AUTHOR, _build

    correction = KnowledgeCorrection(text="Corrected.", session_id=session_id)
    evidence = KnowledgeContradictionEvidence(source="a check", summary="It changed.")
    proposal, _ = _build(
        _entry(),
        correction,
        reason="function_changed",
        check_id="notes",
        evidence=evidence,
        at=datetime.now(UTC),
        author=author or CHECK_CORRECTION_AUTHOR,
        audience=audience,
    )
    return proposal


def test_a_proposal_without_an_audience_reads_by_who_wrote_it() -> None:
    from cayu.knowledge.corrections import model_correction_author

    # An agent's recheck wrote it before audiences were kept: can't be told.
    assert knowledge_correction_audience(_proposal(session_id="recheck-1")) == UNKNOWN
    # The model's own flag tool, or a plain check: no audience, shown as before.
    by_model = _proposal(model_correction_author("assistant"), session_id="session-1")
    assert knowledge_correction_audience(by_model) is None
    assert knowledge_correction_audience(_proposal()) is None
    assert knowledge_correction_audience(_proposal(audience=AUDIENCE)) == AUDIENCE


async def test_predicate_digests_stay_with_the_flag_and_never_reach_the_proposal() -> None:
    from cayu.resource_access import encode_scope
    from cayu.sessions._access_rules import (
        SessionAccessRule,
        SessionAccessScope,
        SessionAccessSelector,
    )

    rule = SessionAccessRule(selectors=(SessionAccessSelector(key="org", values=("acme",)),))
    predicate = encode_scope(SessionAccessScope(read=(rule,)))
    # What a run under a member binding records.
    audience = knowledge_evidence_audience(
        [NARROW.model_copy(update={"resource_constraints": (predicate,)})]
    )
    [digest] = json.loads(audience)["scopes"][0]["resource_constraint_sha256"]
    proposal = _proposal(session_id="recheck-1", audience=audience)
    assert knowledge_correction_audience(proposal) == UNKNOWN
    assert digest not in json.dumps(proposal.metadata)
    assert "resource_constraint_sha256" not in json.dumps(proposal.metadata)
    flag = await raise_knowledge_flag(
        InMemoryNoticeStore(), REF, "function_changed", "T", text="E", audience=audience
    )
    assert knowledge_flag_audience(flag) == audience


def _listing_waits(app: CayuApp, release: asyncio.Event) -> None:
    """Listing the sessions a run handed work on to waits for ``release``."""

    listing = app.session_store.list_sessions

    async def list_sessions(query: Any) -> Any:
        if query.parent_session_id is not None or query.root_session_id is not None:
            await release.wait()
        return await listing(query)

    app.session_store.list_sessions = list_sessions  # type: ignore[method-assign]


async def _answered(pair: Any, *, fast: bool, trigger: str, waiters: int = 1) -> tuple:
    store, notices = pair
    await store.create_entry(_entry(), access_scope=ALL)
    await store.create_entry(
        _entry("other-note").model_copy(update={"namespace": "elsewhere", "basis": []}),
        access_scope=ALL,
    )
    release = asyncio.Event()
    if fast:
        release.set()
    app = _recheck_app(store, _wrong_with("Quoted from the other note."))
    _listing_waits(app, release)
    # The run answers at once; only working out who its evidence is for waits.
    # When that work can't finish, the check runs until its time is up.
    check = _check(app, at_use="budget", at_use_wait_seconds=60, timeout_seconds=50 if fast else 10)
    checks = KnowledgeChecks(
        [check], while_rechecking="proceed" if trigger == "proceed" else "wait"
    )
    try:
        if trigger == "scheduled":
            producer = knowledge_check_producer(
                checks, store, notices, namespace=NAMESPACE, access_scope=ALL
            )
            await KnowledgeFlagMaintenance(
                store, notices, namespace=NAMESPACE, access_scope=ALL, producers=[producer]
            ).run()
        else:

            async def use() -> Any:
                return await knowledge_use_notes(
                    [REF],
                    flags=notices,
                    knowledge=scoped_knowledge_reader(store, ALL),
                    checks=KnowledgeCheckBinding(checks, notices=notices),
                )

            await asyncio.gather(*(use() for _ in range(waiters)))
            from cayu.knowledge.checks import _SETTLING

            # Corrections are settled in tasks of their own, which outlive the use.
            for _ in range(1200):
                health = checks.health()
                if health.running == 0 and health.rechecking == 0 and not _SETTLING:
                    break
                await asyncio.sleep(0.05)
    finally:
        release.set()
        await app.aclose()
    notice = await _flag_notice(notices, "function_changed")
    proposal = await store.get_entry(
        knowledge_correction_id(REF, "function_changed"), access_scope=ALL
    )
    return notice, proposal, checks


@pytest.mark.parametrize(
    ("trigger", "waiters"),
    [("at_use", 1), ("proceed", 1), ("at_use", 2), ("scheduled", 1)],
)
@pytest.mark.parametrize("fast", [False, True])
async def test_a_verdict_in_hand_is_never_lost_to_working_out_its_audience(
    stores,  # noqa: F811
    trigger,
    waiters,
    fast,
) -> None:
    notice, proposal, checks = await _answered(stores, fast=fast, trigger=trigger, waiters=waiters)

    # The flag is raised and the correction proposed whether or not the audience was
    # worked out in time; if not, it is the audience of what can't be told.
    assert notice is not None and notice.status == "open"
    assert notice_text_audience(notice) == (_expected() if fast else UNKNOWN)
    assert proposal is not None
    # A run that found the revision wrong holds nothing for the next one.
    assert not checks._inconclusive


async def _flag_notice(notices, reason):
    """The notice of the flag on ``REF`` for ``reason``, in whichever store it names."""

    from cayu.knowledge.flags import current_knowledge_flags

    found = await current_knowledge_flags(
        notices, [REF], statuses=("open", "acknowledged", "resolved")
    )
    flags = [flag for flag in found.get(REF, ()) if flag.reason == reason]
    return flags[0].notice if flags else None
