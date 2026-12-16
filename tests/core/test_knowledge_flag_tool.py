"""A model flags a kept entry it was shown that turned out wrong, on every store."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu import AgentSpec, CayuApp, Message, ResumeRequest, RunRequest
from cayu.cli.knowledge import _applied_correction_rows, _correction_rows
from cayu.context.footprints import RequestFootprintConfig
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import Event, EventType
from cayu.knowledge._flag_settlement import confirm_knowledge_entry
from cayu.knowledge._flag_views import knowledge_flag_detail
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeActivationSource,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_checks_scope,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_CORRECTION_METADATA_KEY,
    knowledge_correction_applied,
    knowledge_correction_id,
    knowledge_correction_target,
)
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.outcomes import (
    _knowledge_session_scope,
    _KnowledgeSessionReads,
    knowledge_revision_shown,
)
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.memory.base import AutomaticRecallPolicy
from cayu.memory.context import AutomaticRecallContextPolicy, AutomaticRecallSourceConfig
from cayu.memory.recall import (
    KNOWLEDGE_LEXICAL_CHANNEL,
    KNOWLEDGE_SEMANTIC_CHANNEL,
    TRANSCRIPT_LEXICAL_CHANNEL,
)
from cayu.memory.retrieval import (
    WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
    WeightedReciprocalRankFusionConfig,
)
from cayu.messages import MessageRole, TextPart, ToolResultPart
from cayu.notices import InMemoryNoticeStore, NoticeStore
from cayu.providers import ModelStreamEvent
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import EventRecord
from cayu.storage import migrations as schema
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_flagging import FLAG_KNOWLEDGE_REASON, FlagKnowledgeTool

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

NAMESPACE = "support"
# As a generated project binds its store: kept and proposed entries, no archived ones.
SCOPE = KnowledgeAccessScope(
    allowed_namespaces=[NAMESPACE],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
)
WINDOW = KnowledgeRevisionRef(entry_id="returns-window", revision=1)
_OLD = "Returns are accepted within 30 days of delivery."
_NEW = "Returns are accepted within 60 days of delivery."
_SAID = "The customer says the returns window was extended to 60 days last month."
_TITLE = "The agent reports a user said this is wrong"
_FOOTPRINT = RequestFootprintConfig(
    fingerprint_key_id="test-memory-key",
    fingerprint_key="knowledge-flag-tool-test-key-material",
)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def stores(request, tmp_path):
    backend = request.param
    if backend == "memory":
        knowledge: Any = InMemoryKnowledgeStore()
        notices: NoticeStore = InMemoryNoticeStore()
    elif backend == "sqlite":
        from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
        from cayu.storage.notices_sqlite import SQLiteNoticeStore

        path = tmp_path / "cayu.sqlite"
        knowledge = SQLiteKnowledgeStore(path)
        notices = SQLiteNoticeStore(str(path))
    else:
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore
        from cayu.storage.notices_postgres import PostgresNoticeStore

        dsn = request.getfixturevalue("postgres_test_dsn")
        knowledge = PostgresKnowledgeStore(
            dsn, min_size=1, max_size=4, schema_mode=schema.SchemaMode.CREATE
        )
        notices = PostgresNoticeStore(dsn, schema_mode=schema.SchemaMode.CREATE)
    await knowledge.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, title="Returns window", text=_OLD),
        access_scope=SCOPE,
    )
    try:
        yield knowledge, notices
    finally:
        await notices.close()
        close = getattr(knowledge, "close", None)
        if close is not None:
            await close()


class Script:
    """Each session makes ``calls`` in turn, one per model step, then stops; the tool
    results the model read are kept by session."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.requests: list[Any] = []

    def __call__(self, request):
        self.requests.append(request)
        last_user = max(
            index
            for index, message in enumerate(request.messages)
            if message.role == MessageRole.USER
        )
        done = sum(message.role == MessageRole.TOOL for message in request.messages[last_user:])
        if done >= len(self.calls):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        name, arguments = self.calls[done]
        return [
            ModelStreamEvent.tool_call(id=f"call-{done}", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    def results(self) -> list[ToolResultPart]:
        messages = self.requests[-1].messages
        last_user = max(
            index for index, message in enumerate(messages) if message.role == MessageRole.USER
        )
        return [
            part
            for message in messages[last_user:]
            for part in message.content
            if isinstance(part, ToolResultPart)
        ]

    def memory(self) -> str:
        """The automatic recall block of the session's first request."""

        return "".join(
            part.text
            for message in self.requests[0].messages
            for part in message.content
            if type(part) is TextPart and part.text.startswith("<cayu_automatic_memory")
        )


def _recall_policy() -> AutomaticRecallContextPolicy:
    version = "knowledge-flag-tool-recall-v1"
    return AutomaticRecallContextPolicy(
        admission_policy=AutomaticRecallPolicy(
            calibration_version=version,
            fusion_strategy_version=WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
            fusion_configuration_version=version,
            minimum_inject_score=0.01,
            minimum_offer_score=0.005,
        ),
        fusion_config=WeightedReciprocalRankFusionConfig(
            configuration_version=version,
            channel_weights={
                channel: 1.0
                for channel in (
                    KNOWLEDGE_LEXICAL_CHANNEL,
                    KNOWLEDGE_SEMANTIC_CHANNEL,
                    TRANSCRIPT_LEXICAL_CHANNEL,
                )
            },
            max_candidates_per_channel=20,
            fused_head_limit=20,
        ),
        sources=AutomaticRecallSourceConfig(knowledge_namespace=NAMESPACE),
    )


def _app(
    knowledge, notices, script: Script, tool: FlagKnowledgeTool, *, recall=False, clock=None, **app
):
    app = CayuApp(
        enable_logging=False,
        notice_store=notices,
        request_footprint=_FOOTPRINT,
        clock=clock,
        **app,
    )
    app.register_provider(ScriptedModelProvider(response_factory=script), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"), knowledge_store=knowledge, knowledge_access_scope=SCOPE
        ),
        default=True,
    )
    tools = [SearchKnowledgeTool(default_namespace=NAMESPACE), ReadKnowledgeTool(), tool]
    app.register_agent(AgentSpec(name="support", model="model"), tools=tools)
    if recall:
        app.register_agent(
            AgentSpec(name="recalling", model="model"),
            tools=tools,
            context_policy=_recall_policy(),
        )
    return app


async def _session(
    app: CayuApp,
    script: Script,
    session_id: str,
    calls,
    *,
    agent: str = "support",
    resume: bool = False,
) -> list[ToolResultPart]:
    script.calls, script.requests = list(calls), []
    message = Message.text("user", "How long is the returns window?")
    if resume:
        _ = [
            event
            async for event in app.resume(ResumeRequest(session_id=session_id, messages=[message]))
        ]
    else:
        request = RunRequest(agent_name=agent, session_id=session_id, messages=[message])
        _ = [event async for event in app.run(request)]
    return script.results()


_SEARCH = ("search_knowledge", {"query": "returns window"})


def _flag(**extra: Any) -> tuple[str, dict[str, Any]]:
    return (
        "flag_knowledge",
        {"entry_id": WINDOW.entry_id, "revision": 1, "source": "user", "reason": _SAID, **extra},
    )


async def _current(knowledge, entry_id: str = WINDOW.entry_id) -> Any:
    return await knowledge.get_entry(entry_id, access_scope=SCOPE)


async def _flags(notices, statuses=("open",)):
    return await list_knowledge_flags(notices, entry_ids=[WINDOW.entry_id], statuses=statuses)


# ---------------------------------------------------------------------------
# Flagged once, seen by later sessions, settled by a person
# ---------------------------------------------------------------------------


async def test_a_flag_marks_later_sessions_until_a_person_confirms_it(stores) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, FlagKnowledgeTool(), recall=True)
    try:
        # The same call twice: one flag.
        _, first, again = await _session(app, script, "told", [_SEARCH, _flag(), _flag()])
        assert first.content.startswith("Flagged revision 1 of 'returns-window'.")
        assert (first.structured or {}).get("flag") == "raised"
        # The model's reason stays with the session, in the call's result.
        assert (first.structured or {}).get("reason_text") == _SAID
        assert "already flagged" in again.content
        [flag] = await _flags(notices)
        assert (flag.ref, flag.reason, flag.notice.occurrence) == (
            WINDOW,
            FLAG_KNOWLEDGE_REASON,
            1,
        )
        # The inbox gets the agent's report in a fixed form, never the model's own words.
        assert flag.title == _TITLE
        assert flag.text == "The agent reported this in session told."
        detail = await knowledge_flag_detail(notices, _loader(knowledge), WINDOW.entry_id)
        assert detail is not None
        [row] = detail["flags"]
        assert row["evidence"] is None and row["state"] == "open"
        assert (await _current(knowledge)).revision == 1

        # A later session sees it marked, in automatic recall and in a search.
        [searched] = await _session(app, script, "later", [_SEARCH], agent="recalling")
        assert f"May be out of date: {_TITLE}" in script.memory()
        assert f"May be out of date: {_TITLE}" in searched.content

        # A person confirms it is still correct: later uses are unmarked, and flagging it
        # again doesn't open it.
        entry = await _current(knowledge)
        await confirm_knowledge_entry(
            knowledge,
            notices,
            notices,
            entry,
            by="reviewer",
            expected_revision=1,
            access_scope=SCOPE,
        )
        searched, flagged = await _session(app, script, "after", [_SEARCH, _flag()])
        assert "May be out of date" not in searched.content
        assert (flagged.structured or {}).get("flag") == "confirmed"
        assert "already confirmed" in flagged.content
        assert await _flags(notices) == []
        [confirmed] = [
            f for f in await _flags(notices, ("acknowledged",)) if f.reason == FLAG_KNOWLEDGE_REASON
        ]
        assert confirmed.notice.occurrence == 1
    finally:
        await app.aclose()


def _loader(knowledge):
    async def load(entry_id: str, revision: int | None):
        from cayu.knowledge.scopes import knowledge_review_scope

        return await knowledge.get_entry(
            entry_id, revision=revision, access_scope=knowledge_review_scope(SCOPE)
        )

    return load


async def test_a_correction_waits_for_review_and_keeping_it_settles_the_flag(stores) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, FlagKnowledgeTool())
    try:
        corrected = _flag(corrected_text=_NEW)
        _, proposed, replay = await _session(app, script, "told", [_SEARCH, corrected, corrected])
        proposal_id = knowledge_correction_id(WINDOW, FLAG_KNOWLEDGE_REASON)
        assert (proposed.structured or {}).get("correction") == "proposed"
        assert proposal_id in proposed.content and "waits for review" in proposed.content
        assert (replay.structured or {}).get("correction") == "already_proposed"
        # One flag, one proposal; the entry is unchanged until a person keeps it.
        assert len(await _flags(notices)) == 1
        assert (await _current(knowledge)).revision == 1
        proposal = await _current(knowledge, proposal_id)
        assert proposal.status is KnowledgeStatus.PENDING and proposal.text == _NEW
        assert knowledge_correction_target(proposal) == (WINDOW, FLAG_KNOWLEDGE_REASON)
        # The model wrote it, and the full reason stays on the proposal.
        assert proposal.created_by_type is KnowledgeActorType.MODEL
        recorded = proposal.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY]
        assert (recorded["session_id"], recorded["proposed_by"]) == ("told", "model")
        assert recorded["evidence"] == {"source": "user", "summary": _SAID}
        rows = {row["field"]: row["value"] for row in _correction_rows(proposal.metadata)}
        assert rows["proposed_by"] == "model (flag_knowledge)" and rows["session"] == "told"
        assert "proposed_by_check" not in rows
        # It is linked to the flag as a check's correction is.
        detail = await knowledge_flag_detail(notices, _loader(knowledge), WINDOW.entry_id)
        assert detail is not None
        assert detail["flags"][0]["correction"] == {"entry_id": proposal_id, "state": "pending"}

        # Keeping it is an edit of the entry, which settles the flag.
        await KnowledgeReviewWorkflow(knowledge, access_scope=SCOPE).approve(
            proposal_id,
            operation_id="keep-correction",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )
        current = await _current(knowledge)
        assert (current.revision, current.text, current.title) == (2, _NEW, "Returns window")
        detail = await knowledge_flag_detail(notices, _loader(knowledge), WINDOW.entry_id)
        assert detail is not None and detail["flags"][0]["state"] == "edited"
    finally:
        await app.aclose()


class Policy:
    """An activation policy that answers ``disposition`` and keeps what it was asked."""

    def __init__(self, disposition: KnowledgeActivationDisposition) -> None:
        self.disposition = disposition
        self.requests: list[Any] = []

    async def decide_activation(self, request: Any) -> KnowledgeActivationDecision:
        self.requests.append(request)
        return KnowledgeActivationDecision(
            request_sha256=request.fingerprint,
            disposition=self.disposition,
            policy_identity="example-policy",
            policy_version="1",
            code="checked",
        )


_AUTOMATIC = KnowledgeGovernanceConfig(
    mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
    policy_identity="example-policy",
    policy_version="1",
)


async def test_the_correction_replaces_the_entry_only_under_the_applications_rule(
    stores,
) -> None:
    knowledge, notices = stores
    script = Script()
    policy = Policy(KnowledgeActivationDisposition.ACTIVATE)
    tool = FlagKnowledgeTool(correct_directly=True, governance=_AUTOMATIC, activation_policy=policy)
    app = _app(knowledge, notices, script, tool)
    try:
        corrected = _flag(corrected_text=_NEW)
        _, applied, replay, other = await _session(
            app,
            script,
            "told",
            [_SEARCH, corrected, corrected, _flag(corrected_text="Returns: 90 days.")],
        )
        assert (applied.structured or {}).get("correction") == "applied"
        assert "now revision 2" in applied.content
        assert (replay.structured or {}).get("replayed") is True
        assert (replay.structured or {}).get("flag") == "resolved"
        # Another correction of the replaced revision isn't a replay: read the new one.
        assert (other.structured or {}).get("error") == "not_current"
        # The rule was asked once, about a replacement the model wrote, not as the entry's
        # own author.
        [request] = policy.requests
        assert request.source is KnowledgeActivationSource.MODEL_TOOL
        assert (request.expected_revision, request.target_revision) == (1, 2)
        assert request.candidate_entry.created_by_type is KnowledgeActorType.MODEL
        assert request.candidate_entry.created_by == "support"
        current = await _current(knowledge)
        assert (current.revision, current.text) == (2, _NEW)
        applied_record = knowledge_correction_applied(current)
        assert applied_record is not None and applied_record.corrected == WINDOW
        assert applied_record.applied_by == "model"
        rows = {row["field"]: row["value"] for row in _applied_correction_rows(current.metadata, 2)}
        assert rows["corrected_by"] == "model (flag_knowledge)" and rows["session"] == "told"
        # The change settled the flag: it stays as the record of why, but asks no one.
        assert await _flags(notices) == []
        assert await _current(
            knowledge, knowledge_correction_id(WINDOW, FLAG_KNOWLEDGE_REASON)
        ) is (None)
        detail = await knowledge_flag_detail(notices, _loader(knowledge), WINDOW.entry_id)
        assert detail is not None and detail["flags"][0]["state"] == "resolved"
    finally:
        await app.aclose()


@pytest.mark.parametrize("change", ["archive", "correct"])
async def test_an_agents_archive_or_correction_resolves_the_question_through_the_app(
    change, monkeypatch
) -> None:
    from cayu.knowledge.checks import RECHECK_CANNOT_TELL_REASON
    from cayu.knowledge.flags import knowledge_flag_key

    knowledge, notices, script = InMemoryKnowledgeStore(), InMemoryNoticeStore(), Script()
    entry = KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD)
    await knowledge.create_entry(entry, access_scope=SCOPE)
    await raise_knowledge_flag(notices, WINDOW, RECHECK_CANNOT_TELL_REASON, "Asked")
    policy = Policy(KnowledgeActivationDisposition.ACTIVATE)
    grant = {"correct_directly": True, "governance": _AUTOMATIC, "activation_policy": policy}
    tool = FlagKnowledgeTool(**({"allow_archive": True} if change == "archive" else grant))
    checks = KnowledgeChecks(ask_on_cannot_tell=True)
    app = _app(knowledge, notices, script, tool, knowledge_checks=checks)
    resolved, resolve = [], app.resolve_notice

    async def through_app(key):
        resolved.append(key)
        return await resolve(key)

    monkeypatch.setattr(app, "resolve_notice", through_app)
    try:
        call = _flag(archive=True) if change == "archive" else _flag(corrected_text=_NEW)
        _, changed = await _session(app, script, "told", [_SEARCH, call])
        assert (changed.structured or {}).get("archived") is True or (
            (changed.structured or {}).get("correction") == "applied"
        )
        asked = knowledge_flag_key(WINDOW, RECHECK_CANNOT_TELL_REASON)
        assert asked in resolved and (await notices.get_notice(asked)).status == "resolved"
    finally:
        await app.aclose()


async def test_archive_needs_the_grant_and_replays(stores) -> None:
    knowledge, notices = stores
    script = Script()
    # Without the grant the model isn't offered `archive`, and naming it is refused.
    assert "archive" not in FlagKnowledgeTool().spec.input_schema["properties"]
    app = _app(knowledge, notices, script, FlagKnowledgeTool())
    try:
        _, refused = await _session(app, script, "no-grant", [_SEARCH, _flag(archive=True)])
        assert refused.is_error
        assert await _flags(notices) == []
        assert (await _current(knowledge)).status is KnowledgeStatus.ACTIVE
    finally:
        await app.aclose()

    app = _app(knowledge, notices, script, FlagKnowledgeTool(allow_archive=True))
    try:
        _, archived, replay, plain = await _session(
            app, script, "granted", [_SEARCH, _flag(archive=True), _flag(archive=True), _flag()]
        )
        assert (archived.structured or {}).get("archived") is True
        assert "no longer used" in archived.content
        assert (replay.structured or {}).get("replayed") is True
        # A call that didn't ask to archive isn't that call again.
        assert (plain.structured or {}).get("error") == "not_current"
        assert await _current(knowledge) is None  # the scope admits no archived entries
        detail = await knowledge_flag_detail(notices, _loader(knowledge), WINDOW.entry_id)
        assert detail is not None and detail["flags"][0]["state"] == "resolved"
        assert await _flags(notices) == []
        assert detail["entry_status"] == "archived"
    finally:
        await app.aclose()


async def test_a_revision_the_session_was_not_shown_is_refused(stores) -> None:
    knowledge, notices = stores
    # Out of the session's scope: no tool could have shown it.
    await knowledge.create_entry(
        KnowledgeEntry(id="billing-rule", namespace="billing", text="Invoices go out monthly."),
        access_scope=KnowledgeAccessScope.privileged(),
    )
    script = Script()
    app = _app(knowledge, notices, script, FlagKnowledgeTool(allow_archive=True))
    try:
        unshown, outside, guessed = await _session(
            app,
            script,
            "unshown",
            [
                _flag(archive=True),
                (
                    "flag_knowledge",
                    {"entry_id": "billing-rule", "revision": 1, "source": "work", "reason": "No."},
                ),
                _SEARCH,
            ],
        )
        assert unshown.is_error and (unshown.structured or {}).get("error") == "not_shown"
        assert outside.is_error and (outside.structured or {}).get("error") == "not_shown"
        # Shown now, but at another revision than the one named.
        _, stale = await _session(
            app,
            script,
            "stale",
            [_SEARCH, ("flag_knowledge", {**_flag()[1], "revision": 2})],
        )
        assert (stale.structured or {}).get("error") == "not_shown"
        assert await list_knowledge_flags(notices) == []
        assert (await _current(knowledge)).status is KnowledgeStatus.ACTIVE
        assert guessed.content  # the search itself ran
    finally:
        await app.aclose()


async def _confirm_by_person(knowledge, notices) -> None:
    # No flag to answer: the confirmation, and the mark that a person made it.
    await confirm_knowledge_entry(
        knowledge,
        notices,
        notices,
        await _current(knowledge),
        by="reviewer",
        expected_revision=1,
        access_scope=SCOPE,
    )


@pytest.mark.parametrize(
    "confirmed", ["check_flag", "plain", "plain_then_check", "flagged_then_reopened"]
)
async def test_a_revision_a_person_confirmed_is_never_changed_directly(stores, confirmed) -> None:
    knowledge, notices = stores
    if confirmed == "check_flag":
        # A check flagged it, and a person said it is still correct.
        flag = await raise_knowledge_flag(notices, WINDOW, "catalog_changed", "Catalog changed")
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="reviewer")
    elif confirmed == "flagged_then_reopened":
        # Rejected work flagged it, a person confirmed it, then more rejected work opened
        # the flag again and a check confirmed the revision in its own name.
        await raise_knowledge_flag(notices, WINDOW, "rejected_work", "Work rejected")
        await _confirm_by_person(knowledge, notices)
        [acknowledged] = [
            f for f in await _flags(notices, ("acknowledged",)) if f.reason == "rejected_work"
        ]
        await raise_knowledge_flag(
            notices,
            WINDOW,
            "rejected_work",
            "Work rejected again",
            reopen=acknowledged.notice.occurrence,
        )
        await knowledge.confirm_entry(
            WINDOW.entry_id,
            expected_revision=1,
            access_scope=SCOPE,
            confirmed_by=KnowledgeConfirmer(
                type=KnowledgeActorType.SYSTEM,
                identity=KNOWLEDGE_CHECKS_CONFIRMER,
                checks=("catalog",),
            ),
        )
    else:
        # A person confirmed it with no flag at all.
        await _confirm_by_person(knowledge, notices)
        # The mark asks no one anything: no open flag, and the flag views leave it out.
        assert await _flags(notices) == []
        detail = await knowledge_flag_detail(notices, _loader(knowledge), WINDOW.entry_id)
        assert detail is not None and detail["flags"] == []
        if confirmed == "plain_then_check":
            # A check's later confirmation replaces the store's one confirmation.
            await knowledge.confirm_entry(
                WINDOW.entry_id,
                expected_revision=1,
                access_scope=SCOPE,
                confirmed_by=KnowledgeConfirmer(
                    type=KnowledgeActorType.SYSTEM,
                    identity=KNOWLEDGE_CHECKS_CONFIRMER,
                    checks=("catalog",),
                ),
            )
            latest = await knowledge.read_confirmation(WINDOW.entry_id, access_scope=SCOPE)
            assert latest.confirmed_by.type is not KnowledgeActorType.USER
    script = Script()
    policy = Policy(KnowledgeActivationDisposition.ACTIVATE)
    tool = FlagKnowledgeTool(
        correct_directly=True,
        governance=_AUTOMATIC,
        activation_policy=policy,
        allow_archive=True,
    )
    app = _app(knowledge, notices, script, tool)
    try:
        _, corrected, archived = await _session(
            app, script, "told", [_SEARCH, _flag(corrected_text=_NEW), _flag(archive=True)]
        )
        assert (corrected.structured or {}).get("person_confirmed") is True
        assert (corrected.structured or {}).get("correction") == "proposed"
        assert "not changed directly" in corrected.content
        assert (archived.structured or {}).get("archived") is False
        assert policy.requests == []
        current = await _current(knowledge)
        assert (current.revision, current.status, current.text) == (1, KnowledgeStatus.ACTIVE, _OLD)
        # The flag still asks a person to look again.
        assert FLAG_KNOWLEDGE_REASON in {flag.reason for flag in await _flags(notices)}
    finally:
        await app.aclose()


class _Clock:
    # The app's clock runs two days ahead of the wall clock the events are stamped with:
    # the limit counts on the app's clock alone.
    def __init__(self) -> None:
        self.now = datetime.now(UTC) + timedelta(days=2)

    def __call__(self) -> datetime:
        return self.now


async def test_a_session_raises_at_most_ten_flags_a_day_also_after_a_resume() -> None:
    knowledge = InMemoryKnowledgeStore()
    notices = InMemoryNoticeStore()
    ids = [f"returns-note-{n:02d}" for n in range(11)]
    for entry_id in ids:
        await knowledge.create_entry(
            KnowledgeEntry(
                id=entry_id, namespace=NAMESPACE, text=f"Returns window note {entry_id}."
            ),
            access_scope=SCOPE,
        )

    def flag(entry_id: str) -> tuple[str, dict[str, Any]]:
        return ("flag_knowledge", {**_flag()[1], "entry_id": entry_id})

    search = ("search_knowledge", {"query": "returns window note", "limit": 25})
    script = Script()
    clock = _Clock()
    app = _app(knowledge, notices, script, FlagKnowledgeTool(), clock=clock)
    try:
        results = await _session(
            app, script, "long", [search, *(flag(i) for i in ids[:10]), flag(ids[0]), flag(ids[10])]
        )
        flagged, repeated, eleventh = results[1:11], results[11], results[12]
        assert [(r.structured or {}).get("flag") for r in flagged] == ["raised"] * 10
        # Repeating a flag it raised isn't a new one.
        assert (repeated.structured or {}).get("flag") == "already_open"
        assert (eleventh.structured or {}).get("error") == "too_many_flags"
        assert "last 24 hours" in eleventh.content and "flag again after" in eleventh.content
        # Counted from the session's own events, so a resumed session keeps its count.
        [resumed] = await _session(app, script, "long", [flag(ids[10])], resume=True)
        assert (resumed.structured or {}).get("error") == "too_many_flags"
        # A day later the window has rolled on.
        clock.now += timedelta(hours=25)
        _, later = await _session(app, script, "long", [search, flag(ids[10])], resume=True)
        assert (later.structured or {}).get("flag") == "raised"
    finally:
        await app.aclose()


# ---------------------------------------------------------------------------
# The tool outside a session, and what it refuses there
# ---------------------------------------------------------------------------


class _Events:
    """A session's events, newest last, read as a session store reads them."""

    def __init__(self, events: list[Event]) -> None:
        self.records = [EventRecord(sequence=i + 1, event=e) for i, e in enumerate(events)]
        self.queries: list[Any] = []

    async def query_events(self, query=None):
        self.queries.append(query)
        records = [
            r
            for r in self.records
            if r.event.session_id == query.session_id
            and (query.event_type is None or r.event.type == query.event_type)
            and (query.tool_name is None or r.event.tool_name == query.tool_name)
            and (query.before_sequence is None or r.sequence < query.before_sequence)
            and (query.after_sequence is None or r.sequence > query.after_sequence)
        ]
        if query.order_by == "sequence_desc":
            records.reverse()
        return records[: query.limit]


def _lookup(*refs: KnowledgeRevisionRef, session_id: str = "s") -> Event:
    return Event(
        type=EventType.KNOWLEDGE_LOOKUP,
        session_id=session_id,
        payload={
            "entry_ids": [],
            "shown_ids": [ref.entry_id for ref in refs],
            "shown_revisions": [ref.revision for ref in refs],
            "shown_as": ["text"] * len(refs),
        },
    )


async def test_what_was_shown_is_read_newest_first_within_a_window() -> None:
    other = KnowledgeRevisionRef(entry_id="other", revision=1)
    events = _Events([_lookup(WINDOW), *[_lookup(other) for _ in range(30)]])
    assert await knowledge_revision_shown(events, "s", WINDOW, lookback=31)
    # Too long ago: read it again.
    assert not await knowledge_revision_shown(events, "s", WINDOW, lookback=30)
    # The newest match ends the read.
    events.queries.clear()
    assert await knowledge_revision_shown(events, "s", other, lookback=31)
    assert len(events.queries) == 1


def _ctx(store, scope: KnowledgeAccessScope = SCOPE) -> ToolContext:
    return ToolContext(session_id="s", knowledge_store=store, knowledge_access_scope=scope)


async def test_outside_a_session_or_past_the_revision_nothing_is_flagged() -> None:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
    )
    # A correction waiting for review, and a revision this session read.
    draft = KnowledgeRevisionRef(entry_id="draft", revision=1)
    await store.create_entry(
        KnowledgeEntry(
            id=draft.entry_id, namespace=NAMESPACE, text=_NEW, status=KnowledgeStatus.PENDING
        ),
        access_scope=SCOPE,
    )
    notices = InMemoryNoticeStore()
    tool = FlagKnowledgeTool(flags=notices)
    args = _flag()[1]
    session = _KnowledgeSessionReads(_Events([_lookup(WINDOW, draft)]), "s", "flag_knowledge")

    # Outside a session nothing can be told about what was shown.
    result = await tool.run(_ctx(store), args)
    assert (result.structured or {}).get("error") == "shown_unknown"
    with _knowledge_session_scope(session):
        # A proposal isn't kept knowledge.
        result = await tool.run(_ctx(store), {**args, "entry_id": draft.entry_id})
        assert (result.structured or {}).get("error") == "proposal"
        assert "waiting for review" in result.content
        # Out of the session's scope now.
        outside = KnowledgeAccessScope.for_namespace("elsewhere")
        result = await tool.run(_ctx(store, outside), args)
        assert (result.structured or {}).get("error") == "not_current"
        entry = await store.get_entry(WINDOW.entry_id, access_scope=SCOPE)
        await store.append_entry_revision(
            entry.model_copy(update={"revision": 2, "text": _NEW}),
            expected_revision=1,
            access_scope=SCOPE,
        )
        result = await tool.run(_ctx(store), args)
        assert (result.structured or {}).get("error") == "not_current"
    assert await list_knowledge_flags(notices) == []


async def test_a_reason_a_registered_check_owns_is_refused() -> None:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
    )
    notices = InMemoryNoticeStore()

    async def still_correct(subject):
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [KnowledgeCheck(id="owner", reasons=frozenset({FLAG_KNOWLEDGE_REASON}), run=still_correct)]
    )
    session = _KnowledgeSessionReads(_Events([_lookup(WINDOW)]), "s", "flag_knowledge")
    with _knowledge_session_scope(session), knowledge_checks_scope(checks, notices=notices):
        result = await FlagKnowledgeTool().run(_ctx(store), _flag()[1])
    assert (result.structured or {}).get("error") == "reason_owned_by_check"
    assert await list_knowledge_flags(notices) == []


def test_direct_changes_need_their_own_grant() -> None:
    policy = Policy(KnowledgeActivationDisposition.ACTIVATE)
    # The rule alone, as remember_knowledge is given it, grants nothing here.
    with pytest.raises(ValueError, match="correct_directly=True"):
        FlagKnowledgeTool(governance=_AUTOMATIC, activation_policy=policy)
    with pytest.raises(ValueError, match="activation_policy"):
        FlagKnowledgeTool(correct_directly=True, governance=_AUTOMATIC)
    with pytest.raises(ValueError, match="automatic or autonomous"):
        FlagKnowledgeTool(
            correct_directly=True, governance=KnowledgeGovernanceConfig(), activation_policy=policy
        )
    with pytest.raises(TypeError, match="allow_archive"):
        FlagKnowledgeTool(allow_archive="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reason"):
        FlagKnowledgeTool(reason="Not A Code")
    with pytest.raises(ValueError, match="max_flags_per_window"):
        FlagKnowledgeTool(max_flags_per_window=0)
    with pytest.raises(ValueError, match="flag_window"):
        FlagKnowledgeTool(flag_window=timedelta(seconds=5))
    with pytest.raises(ValueError, match="person_confirmed"):
        FlagKnowledgeTool(reason="person_confirmed")


def _completed(session_id: str, flag: str, tool: str = "flag_knowledge") -> Event:
    at = datetime.now(UTC).isoformat()
    return Event(
        type=EventType.TOOL_CALL_COMPLETED,
        session_id=session_id,
        tool_name=tool,
        payload={"result": {"structured": {"flag": flag, "at": at}}},
    )


async def test_a_tool_reads_only_its_own_session() -> None:
    elsewhere = KnowledgeRevisionRef(entry_id="elsewhere", revision=1)
    events = _Events(
        [
            _lookup(elsewhere, session_id="other"),
            _completed("other", "raised"),
            _completed("mine", "raised"),
            _completed("mine", "already_open"),
            _completed("mine", "raised", tool="another_tool"),
        ]
    )
    reads = _KnowledgeSessionReads(events, "mine", "flag_knowledge")
    # Shown to another session isn't shown to this one, and only its own calls count.
    assert not await reads.was_shown(elsewhere)
    since = datetime.now(UTC) - timedelta(hours=1)
    raised = await reads.completed_since(since, limit=10, structured={"flag": "raised"})
    assert len(raised) == 1
    # No other query goes through, nor is the store reachable by name.
    with pytest.raises(PermissionError):
        await reads._query(EventQuery(session_id="other", event_type=EventType.KNOWLEDGE_LOOKUP))
    with pytest.raises(PermissionError):
        await reads._query(EventQuery(session_id="mine", event_type=EventType.SESSION_COMPLETED))
    # Nor another tool's calls in the same session.
    with pytest.raises(PermissionError):
        await reads._query(
            EventQuery(
                session_id="mine",
                event_type=EventType.TOOL_CALL_COMPLETED,
                tool_name="another_tool",
            )
        )
    assert not hasattr(reads, "sessions") and not hasattr(reads, "session_id")


async def test_a_person_confirming_meanwhile_stops_the_direct_change() -> None:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
    )
    notices = InMemoryNoticeStore()

    class ConfirmsMeanwhile(Policy):
        async def decide_activation(self, request: Any) -> KnowledgeActivationDecision:
            # While the rule decides, a person confirms the revision.
            flag = await raise_knowledge_flag(notices, WINDOW, "catalog_changed", "Changed")
            await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="p")
            return await super().decide_activation(request)

    policy = ConfirmsMeanwhile(KnowledgeActivationDisposition.ACTIVATE)
    tool = FlagKnowledgeTool(
        flags=notices, correct_directly=True, governance=_AUTOMATIC, activation_policy=policy
    )
    session = _KnowledgeSessionReads(_Events([_lookup(WINDOW)]), "s", "flag_knowledge")
    with _knowledge_session_scope(session):
        result = await tool.run(_ctx(store), _flag(corrected_text=_NEW)[1])
    assert len(policy.requests) == 1
    assert (result.structured or {}).get("correction") == "proposed"
    assert (await store.get_entry(WINDOW.entry_id, access_scope=SCOPE)).revision == 1


async def test_a_model_correction_needs_a_model_author_before_any_write() -> None:
    from cayu.knowledge.checks import KnowledgeCorrection
    from cayu.knowledge.corrections import (
        CHECK_CORRECTION_AUTHOR,
        KnowledgeCorrectionAuthor,
        settle_model_knowledge_correction,
    )
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

    class NoStore:
        def __getattr__(self, name):
            raise AssertionError(f"the store was used: {name}")

    entry = KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD)
    correction = KnowledgeCorrection(text=_NEW)
    arguments: dict[str, Any] = {
        "reason": FLAG_KNOWLEDGE_REASON,
        "tool": "flag_knowledge",
        "evidence": KnowledgeContradictionEvidence(source="user", summary="Wrong."),
        "at": datetime.now(UTC),
        "title": "Wrong",
    }
    with pytest.raises(ValueError, match="model's author"):
        await settle_model_knowledge_correction(
            NoStore(), entry, correction, author=CHECK_CORRECTION_AUTHOR, **arguments
        )
    with pytest.raises(TypeError, match="KnowledgeCorrectionAuthor"):
        await settle_model_knowledge_correction(
            NoStore(), entry, correction, author="model", **arguments
        )
    with pytest.raises(ValueError, match="applied_by"):
        KnowledgeCorrectionAuthor(applied_by="person")  # type: ignore[arg-type]


def _rules(*tenants: str) -> tuple[Any, ...]:
    from cayu.sessions._access_rules import SessionAccessRule, SessionAccessSelector

    if not tenants:
        return ()
    return (SessionAccessRule(selectors=(SessionAccessSelector("tenant", values=tenants),)),)


@pytest.mark.parametrize(
    ("grant", "labels", "flags", "changes"),
    [
        # Reads shared knowledge, writes only its own tenant's.
        ({"read": ("own", "shared"), "create": ("own",)}, {"tenant": "own"}, None, "not_allowed"),
        (
            {"read": ("own", "shared"), "create": ("own",)},
            {"tenant": "shared"},
            "not_allowed",
            "not_allowed",
        ),
        (
            {"read": ("own", "shared"), "create": ("own",), "modify": ("own",)},
            {"tenant": "own"},
            None,
            None,
        ),
        (
            {"read": ("own", "shared"), "create": ("own", "shared"), "modify": ("own",)},
            {"tenant": "shared"},
            None,
            "not_allowed",
        ),
        ({"read": ("own",)}, {"tenant": "own"}, "not_allowed", "not_allowed"),
        (None, {"tenant": "own"}, "access_denied", "access_denied"),
    ],
)
async def test_under_a_binding_the_entrys_labels_decide_what_may_be_written(
    monkeypatch, grant, labels, flags, changes
) -> None:
    """The decision ``flag_knowledge`` makes under a resource binding, with a stub policy,
    as the store checks a write: read and ``create`` rules matching the entry's labels to
    flag and propose, ``modify`` as well to correct or archive directly."""

    from types import SimpleNamespace

    from cayu import resource_access
    from cayu._resource_access_errors import ResourceAccessDenied
    from cayu.sessions._access_rules import SessionAccessScope
    from cayu.tools import knowledge_flagging

    async def admitted(action: str = "read") -> bool:
        return False

    async def bounds(binding, policy, kind="sessions"):
        assert kind == "knowledge"
        if grant is None:
            raise ResourceAccessDenied()
        scope = SessionAccessScope(
            **{action: _rules(*tenants) for action, tenants in grant.items()}
        )
        return SimpleNamespace(admitted=scope, current=scope)

    monkeypatch.setattr(knowledge_flagging, "knowledge_not_admitted", admitted)
    monkeypatch.setattr(resource_access, "effective_bounds", bounds)
    token = resource_access._active.set(SimpleNamespace(binding=object(), policy=object()))
    try:
        create = await knowledge_flagging._writes_refused(WINDOW, "create", labels)
        modify = await knowledge_flagging._writes_refused(WINDOW, "modify", labels)
    finally:
        resource_access._active.reset(token)
    assert (None if create is None else (create.structured or {}).get("error")) == flags
    assert (None if modify is None else (modify.structured or {}).get("error")) == changes
    if grant is None:
        assert "couldn't be confirmed" in create.content


async def test_a_confirmation_in_the_applications_inbox_holds_for_a_tool_with_its_own_store() -> (
    None
):
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
    )
    inbox, own = InMemoryNoticeStore(), InMemoryNoticeStore()
    # A person answered a check's flag in the application's inbox.
    flag = await raise_knowledge_flag(inbox, WINDOW, "catalog_changed", "Catalog changed")
    await inbox.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="reviewer")
    tool = FlagKnowledgeTool(flags=own, allow_archive=True)
    session = _KnowledgeSessionReads(_Events([_lookup(WINDOW)]), "s", "flag_knowledge")
    with (
        _knowledge_session_scope(session),
        knowledge_checks_scope(KnowledgeChecks(), notices=inbox),
    ):
        result = await tool.run(_ctx(store), _flag(archive=True)[1])
    assert (result.structured or {}).get("person_confirmed") is True
    assert (result.structured or {}).get("archived") is False
    assert (
        await store.get_entry(WINDOW.entry_id, access_scope=SCOPE)
    ).status is KnowledgeStatus.ACTIVE


async def test_a_mark_that_cannot_be_acknowledged_is_resolved_and_never_shown() -> None:
    from cayu.knowledge._flag_views import PERSON_CONFIRMED_REASON
    from cayu.knowledge.at_use import knowledge_use_notes

    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
    )
    notices = InMemoryNoticeStore()

    class Failing:
        async def acknowledge_notice(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("acknowledgement failed")

    await confirm_knowledge_entry(
        store,
        notices,
        Failing(),
        await store.get_entry(WINDOW.entry_id, access_scope=SCOPE),
        by="reviewer",
        expected_revision=1,
        access_scope=SCOPE,
    )
    # Not left open for anyone, and the confirmation itself stands.
    assert await list_knowledge_flags(notices, statuses=("open", "acknowledged")) == []
    [resolved] = await list_knowledge_flags(notices, statuses=("resolved",))
    assert resolved.reason == PERSON_CONFIRMED_REASON
    assert await store.read_confirmation(WINDOW.entry_id, access_scope=SCOPE) is not None
    # A mark left open some other way never reaches the model.
    await raise_knowledge_flag(notices, WINDOW, PERSON_CONFIRMED_REASON, "Confirmed")
    notes = await knowledge_use_notes([WINDOW], flags=notices)
    assert not notes.flags_for(WINDOW) and notes.note is None
