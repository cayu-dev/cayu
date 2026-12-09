"""Automatic recall runs the application's checks and freezes what they said."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from tests.core.test_automatic_recall_context import (
    _RECALL_FLAGS_OMITTED_NOTE,
    _admission,
    _CountingKnowledgeStore,
    _CountingSessionStore,
    _direct_context_memory_evidence_key,  # noqa: F401 - the module's autouse key fixture
    _fixture,
    _fusion,
    _knowledge_only_policy,
    _knowledge_session,
    _manifest,
    _NoopMemoryBoundaryTool,
    _policy,
    _RemoveAnchorAfterFirstBoundary,
    _request,
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.context.footprints import RequestFootprintConfig
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.knowledge.at_use import (
    KNOWLEDGE_FLAG_NOTE,
    KNOWLEDGE_UNCHECKED_LINE,
    KNOWLEDGE_UNCHECKED_NOTE,
    KNOWLEDGE_WITHHELD_LINE,
    knowledge_flags_scope,
)
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    knowledge_checks_scope,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.memory.context import (
    KNOWLEDGE_LEXICAL_CHANNEL,
    KNOWLEDGE_SEMANTIC_CHANNEL,
    TRANSCRIPT_LEXICAL_CHANNEL,
    AutomaticRecallContextPolicy,
    AutomaticRecallSourceConfig,
    MemoryDeltaPolicy,
)
from cayu.messages import Message, TextPart
from cayu.notices import InMemoryNoticeStore
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._memory_evidence import memory_evidence_key, memory_evidence_key_scope
from cayu.sessions.requests import RunRequest
from cayu.storage import KnowledgeEntry
from cayu.storage.memory import KnowledgeAccessScope

_EVIDENCE = KnowledgeContradictionEvidence(
    source="release-plan", summary="The plan now says Monday."
)


class Plan:
    def __init__(self, verdict: KnowledgeCheckVerdict) -> None:
        self.verdict = verdict
        self.calls = 0

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        self.calls += 1
        return self.verdict

    def checks(self, **options) -> KnowledgeChecks:
        return KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="release-plan",
                    reasons=frozenset({"plan_changed"}),
                    run=self,
                    without_basis=True,
                )
            ],
            **options,
        )


def _j(text: str) -> str:
    """``text`` as it appears inside the JSON manifest."""

    return json.dumps(text)[1:-1]


async def _recall(binding: KnowledgeCheckBinding | None, notices: Any, *, steps: int = 1):
    sessions, knowledge, session, messages = await _fixture()
    policy = _policy()
    results = []
    checkpoint = None
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        for step in range(1, steps + 1):
            request = _request(
                sessions=sessions,
                knowledge=knowledge,
                session=session,
                messages=[*messages, *[Message.text("assistant", "tool round")] * (step - 1)],
                step=step,
            )
            result = await policy.build_with_checkpoint(request, checkpoint=checkpoint)
            checkpoint = result.checkpoint
            results.append(result)
    return results


def test_recall_is_byte_identical_with_no_checks_registered() -> None:
    async def run() -> None:
        notices = InMemoryNoticeStore()
        [plain] = await _recall(None, notices)
        [empty] = await _recall(KnowledgeCheckBinding(KnowledgeChecks(), notices=notices), notices)
        assert _manifest(empty) == _manifest(plain)

    asyncio.run(run())


def test_a_wrong_verdict_is_frozen_with_the_recall_and_not_rechecked() -> None:
    async def run() -> None:
        notices = InMemoryNoticeStore()
        plan = Plan(KnowledgeCheckVerdict.wrong("plan_changed", _EVIDENCE))
        binding = KnowledgeCheckBinding(plan.checks(), notices=notices)
        first, second = await _recall(binding, notices, steps=2)
        manifest = _manifest(first)
        assert _j("Contradicted by release-plan: The plan now says Monday.") in manifest
        assert _j(KNOWLEDGE_FLAG_NOTE) in manifest
        assert "Atlas release evidence says Friday." in manifest
        # The next step re-renders the frozen projection: same bytes, no second check.
        assert _manifest(second) == manifest
        assert plan.calls == 1
        [flag] = await list_knowledge_flags(notices)
        assert flag.reason == "plan_changed"

    asyncio.run(run())


def test_recall_marks_or_withholds_what_could_not_be_checked() -> None:
    async def run() -> None:
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        marked, again = await _recall(KnowledgeCheckBinding(plan.checks()), None, steps=2)
        manifest = _manifest(marked)
        assert _j(KNOWLEDGE_UNCHECKED_LINE) in manifest
        assert _j(KNOWLEDGE_UNCHECKED_NOTE) in manifest
        assert "Atlas release evidence says Friday." in manifest
        # The marks are frozen: the next step renders them again without checking again.
        assert _manifest(again) == manifest and plan.calls == 1

        withheld, again = await _recall(
            KnowledgeCheckBinding(plan.checks(unchecked="withhold")), None, steps=2
        )
        assert _manifest(again) == _manifest(withheld)
        manifest = _manifest(withheld)
        assert _j(KNOWLEDGE_WITHHELD_LINE) in manifest
        assert "Atlas release evidence says Friday." not in manifest
        # The frozen projection keeps it withheld on the next step.
        projection = withheld.checkpoint["automatic_recall"]["projection"]
        assert all(
            item["text"] == ""
            for item in projection["focus"]["items"]
            if "flags" in item and KNOWLEDGE_WITHHELD_LINE in item["flags"]
        )

    asyncio.run(run())


def test_check_marks_never_push_a_recall_past_its_budget_and_withholding_stays() -> None:
    async def run() -> None:
        async def recall(checks: KnowledgeChecks | None, budget: int) -> str:
            knowledge, sessions, session, messages = await _knowledge_session(
                f"checks-budget-{budget}-{checks is not None}"
            )
            await knowledge.create_entry(
                KnowledgeEntry(
                    id="atlas-big",
                    namespace="project:cayu",
                    text="Atlas release evidence says Friday. " + "detail " * 990,
                )
            )
            policy = _knowledge_only_policy(
                MemoryDeltaPolicy(max_delta_bytes=budget, max_cumulative_bytes=budget)
            )
            request = _request(
                sessions=sessions, knowledge=knowledge, session=session, messages=messages
            )
            binding = None if checks is None else KnowledgeCheckBinding(checks)
            with knowledge_checks_scope(binding):
                return _manifest(await policy.build_with_checkpoint(request, checkpoint=None))

        plain = await recall(None, 8_000)
        # Just room for the knowledge, not for its mark and note.
        budget = len(plain.encode()) + 20
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        manifest = await recall(plan.checks(), budget)
        assert len(manifest.encode()) <= budget
        assert "Atlas release evidence says Friday." in manifest
        assert _j(KNOWLEDGE_UNCHECKED_LINE) not in manifest
        assert _j(_RECALL_FLAGS_OMITTED_NOTE) not in manifest

        withheld = await recall(plan.checks(unchecked="withhold"), budget)
        assert "Atlas release evidence says Friday." not in withheld
        assert _j(KNOWLEDGE_WITHHELD_LINE) in withheld

    asyncio.run(run())


def test_a_memory_delta_runs_the_checks_on_the_items_it_delivers() -> None:
    async def run(display: str):
        knowledge, sessions, session, messages = await _knowledge_session(f"checks-{display}")
        await knowledge.create_entry(
            KnowledgeEntry(id="atlas-base", namespace="project:cayu", text="Atlas release notes.")
        )
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        policy = _knowledge_only_policy(MemoryDeltaPolicy())
        with knowledge_checks_scope(plan.checks(unchecked=display)):
            first = await policy.build_with_checkpoint(
                _request(
                    sessions=sessions, knowledge=knowledge, session=session, messages=messages
                ),
                checkpoint=None,
            )
            await knowledge.create_entry(
                KnowledgeEntry(
                    id="atlas-new",
                    namespace="project:cayu",
                    text="Atlas release evidence says Saturday.",
                )
            )
            second = await policy.build_with_checkpoint(
                _request(
                    sessions=sessions,
                    knowledge=knowledge,
                    session=session,
                    messages=messages,
                    step=2,
                ),
                checkpoint=first.checkpoint,
            )
        [delta] = second.checkpoint["automatic_recall"]["delta_state"]["deltas"]
        [item] = delta["projection"]["items"]
        return item, delta["projection"]

    item, projection = asyncio.run(run("mark"))
    assert item["flags"] == [KNOWLEDGE_UNCHECKED_LINE]
    assert projection["flag_note"] == KNOWLEDGE_UNCHECKED_NOTE
    item, projection = asyncio.run(run("withhold"))
    assert item["flags"] == [KNOWLEDGE_WITHHELD_LINE] and item["text"] == ""
    assert "flag_note" not in projection


def test_a_withheld_short_text_never_pushes_a_recall_past_its_budget() -> None:
    async def run() -> None:
        async def recall(checks: KnowledgeChecks | None, budget: int) -> str:
            knowledge, sessions, session, messages = await _knowledge_session(
                f"short-{budget}-{checks is not None}"
            )
            await knowledge.create_entry(
                KnowledgeEntry(id="atlas-short", namespace="project:cayu", text="Atlas: Friday.")
            )
            policy = _knowledge_only_policy(
                MemoryDeltaPolicy(max_delta_bytes=budget, max_cumulative_bytes=budget)
            )
            request = _request(
                sessions=sessions, knowledge=knowledge, session=session, messages=messages
            )
            with knowledge_checks_scope(checks):
                return _manifest(await policy.build_with_checkpoint(request, checkpoint=None))

        plain = await recall(None, 8_000)
        budget = len(plain.encode()) + 5
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        manifest = await recall(plan.checks(unchecked="withhold"), budget)
        # The line doesn't fit, so the item goes without it, and without its text.
        assert len(manifest.encode()) <= budget
        assert "Atlas: Friday." not in manifest
        assert _j(KNOWLEDGE_WITHHELD_LINE) not in manifest

    asyncio.run(run())


def test_the_app_runs_checks_on_a_reanchor_and_a_retry_renders_it_without_checking() -> None:
    async def run() -> None:
        sessions = _CountingSessionStore()
        knowledge = _CountingKnowledgeStore(
            access_scope=KnowledgeAccessScope.for_namespace("project:cayu")
        )
        await knowledge.create_entry(
            KnowledgeEntry(
                id="atlas-reanchor",
                namespace="project:cayu",
                text="Verified Atlas release evidence says Friday.",
            )
        )
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="call_complete_memory_boundary",
                        name="complete_memory_boundary",
                        arguments={},
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                [
                    ModelStreamEvent.text_delta("Friday"),
                    ModelStreamEvent.completed({"finish_reason": "stop"}),
                ],
            ]
        )
        policy = AutomaticRecallContextPolicy(
            _RemoveAnchorAfterFirstBoundary(),
            admission_policy=_admission(),
            fusion_config=_fusion(
                KNOWLEDGE_LEXICAL_CHANNEL, KNOWLEDGE_SEMANTIC_CHANNEL, TRANSCRIPT_LEXICAL_CHANNEL
            ),
            sources=AutomaticRecallSourceConfig(knowledge_namespace="project:cayu"),
            delta_policy=MemoryDeltaPolicy(reanchor_on_projection_loss=True),
        )
        footprint_config = RequestFootprintConfig(
            fingerprint_key_id="test-memory-key",
            fingerprint_key="automatic-recall-test-key-material",
        )
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        app = CayuApp(
            session_store=sessions,
            request_footprint=footprint_config,
            enable_logging=False,
            knowledge_checks=plan.checks(unchecked="withhold"),
        )
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=knowledge), default=True
        )
        app.register_agent(
            AgentSpec(name="assistant", model="fake-model"),
            context_policy=policy,
            tools=[_NoopMemoryBoundaryTool()],
        )
        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id="checks-reanchor",
                        messages=[Message.text("user", "When is Atlas released?")],
                    )
                )
            ]
        finally:
            await app.aclose()
        assert events[-1].type is EventType.SESSION_COMPLETED

        def memory(request, prefix: str) -> list[str]:
            return [
                part.text
                for message in request.messages
                for part in message.content
                if type(part) is TextPart and part.text.startswith(prefix)
            ]

        [first] = memory(provider.requests[0], "<cayu_automatic_memory")
        [second] = memory(provider.requests[1], "<cayu_memory_delta")
        for shown in (first, second):
            assert "says Friday" not in shown
            assert _j(KNOWLEDGE_WITHHELD_LINE) in shown
        assert "reanchored_current_revision" in second
        calls = plan.calls

        checkpoint = await sessions.load_checkpoint("checks-reanchor")
        trigger = checkpoint["automatic_recall"]["delta_state"]["deltas"][0]["trigger"]
        recovered = await sessions.load("checks-reanchor")
        snapshot = await sessions.load_transcript_snapshot("checks-reanchor")
        with (
            memory_evidence_key_scope(memory_evidence_key(footprint_config)),
            knowledge_checks_scope(plan.checks(unchecked="withhold")),
        ):
            retry = await policy.build_with_checkpoint(
                _request(
                    sessions=sessions,
                    knowledge=knowledge,
                    session=recovered,
                    messages=[record.message for record in snapshot.records],
                    step=2,
                    interaction_id=checkpoint["automatic_recall"]["interaction_id"],
                    model_step_id=trigger["model_step_id"],
                ),
                checkpoint=checkpoint,
            )
        assert memory(retry, "<cayu_memory_delta") == [second]
        assert plan.calls == calls

    asyncio.run(run())


def test_a_recall_policy_can_turn_checks_off_on_its_own() -> None:
    async def run() -> None:
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        policy = AutomaticRecallContextPolicy(
            admission_policy=_admission(),
            fusion_config=_fusion(
                KNOWLEDGE_LEXICAL_CHANNEL, KNOWLEDGE_SEMANTIC_CHANNEL, TRANSCRIPT_LEXICAL_CHANNEL
            ),
            sources=AutomaticRecallSourceConfig(knowledge_namespace="project:cayu"),
            check_knowledge=False,
        )
        assert policy.configuration_material()["check_knowledge"] is False
        assert "check_knowledge" not in _policy().configuration_material()
        sessions, knowledge, session, messages = await _fixture()
        request = _request(
            sessions=sessions, knowledge=knowledge, session=session, messages=messages
        )
        with knowledge_checks_scope(plan.checks()):
            result = await policy.build_with_checkpoint(request, checkpoint=None)
        assert plan.calls == 0
        assert _j(KNOWLEDGE_UNCHECKED_LINE) not in _manifest(result)

    asyncio.run(run())


def test_a_later_recall_still_marks_what_a_check_found_wrong_with_only_the_checks_bound() -> None:
    async def run() -> None:
        notices = InMemoryNoticeStore()
        plan = Plan(KnowledgeCheckVerdict.wrong("plan_changed", _EVIDENCE))
        binding = KnowledgeCheckBinding(plan.checks(), notices=notices)
        sessions, knowledge, session, messages = await _fixture()
        manifests = []
        with knowledge_checks_scope(binding):  # no flags scope bound
            for _ in range(2):
                request = _request(
                    sessions=sessions, knowledge=knowledge, session=session, messages=messages
                )
                manifests.append(
                    _manifest(await _policy().build_with_checkpoint(request, checkpoint=None))
                )
        assert plan.calls == 1
        for manifest in manifests:
            assert _j("Contradicted by release-plan: The plan now says Monday.") in manifest

    asyncio.run(run())


def test_recall_marks_or_withholds_an_entry_one_check_finds_wrong_and_another_cant_judge() -> None:
    async def wrong(_subject):
        return KnowledgeCheckVerdict.wrong("plan_changed", _EVIDENCE)

    async def undecided(_subject):
        return KnowledgeCheckVerdict.cannot_tell()

    def checks(mode: str) -> KnowledgeChecks:
        return KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="plan", reasons=frozenset({"plan_changed"}), run=wrong, without_basis=True
                ),
                KnowledgeCheck(
                    id="undecided", reasons=frozenset({"u"}), run=undecided, without_basis=True
                ),
            ],
            unchecked=mode,
        )

    async def run() -> None:
        notices = InMemoryNoticeStore()
        [marked] = await _recall(KnowledgeCheckBinding(checks("mark"), notices=notices), notices)
        manifest = _manifest(marked)
        assert _j("Contradicted by release-plan: The plan now says Monday.") in manifest
        assert _j(KNOWLEDGE_UNCHECKED_LINE) in manifest

        sessions, knowledge, session, messages = await _fixture()
        policy = AutomaticRecallContextPolicy(
            admission_policy=_admission(),
            fusion_config=_fusion(
                KNOWLEDGE_LEXICAL_CHANNEL, KNOWLEDGE_SEMANTIC_CHANNEL, TRANSCRIPT_LEXICAL_CHANNEL
            ),
            sources=AutomaticRecallSourceConfig(knowledge_namespace="project:cayu"),
            show_knowledge_flags=False,
        )
        request = _request(
            sessions=sessions, knowledge=knowledge, session=session, messages=messages
        )
        with knowledge_checks_scope(KnowledgeCheckBinding(checks("withhold"), notices=notices)):
            withheld = _manifest(await policy.build_with_checkpoint(request, checkpoint=None))
        assert "May be out of date" not in withheld
        assert _j(KNOWLEDGE_WITHHELD_LINE) in withheld
        assert "Atlas release evidence says Friday." not in withheld

    asyncio.run(run())


def test_recall_marks_entries_without_a_basis_only_when_asked() -> None:
    from cayu.knowledge.at_use import KNOWLEDGE_UNRECHECKABLE_NOTE

    def policy(marked: bool) -> AutomaticRecallContextPolicy:
        return AutomaticRecallContextPolicy(
            admission_policy=_admission(),
            fusion_config=_fusion(
                KNOWLEDGE_LEXICAL_CHANNEL, KNOWLEDGE_SEMANTIC_CHANNEL, TRANSCRIPT_LEXICAL_CHANNEL
            ),
            sources=AutomaticRecallSourceConfig(knowledge_namespace="project:cayu"),
            mark_unrecheckable=marked,
        )

    async def recall(marked: bool, binding: KnowledgeCheckBinding | None = None) -> str:
        sessions, knowledge, session, messages = await _fixture()
        request = _request(
            sessions=sessions, knowledge=knowledge, session=session, messages=messages
        )
        with knowledge_checks_scope(binding):
            result = await policy(marked).build_with_checkpoint(request, checkpoint=None)
        return _manifest(result)

    async def run() -> None:
        plain = await recall(False)
        assert _j(KNOWLEDGE_UNRECHECKABLE_NOTE) not in plain
        assert policy(False).configuration_material() == _policy().configuration_material()
        assert policy(True).configuration_fingerprint() != policy(False).configuration_fingerprint()
        marked = await recall(True)
        assert marked.count(_j(KNOWLEDGE_UNRECHECKABLE_NOTE)) == 1
        # A check that couldn't judge it leaves "Not checked" in its place, not both.
        unsure = Plan(KnowledgeCheckVerdict.cannot_tell())
        both = await recall(True, KnowledgeCheckBinding(unsure.checks()))
        assert _j(KNOWLEDGE_UNCHECKED_LINE) in both
        assert _j(KNOWLEDGE_UNRECHECKABLE_NOTE) not in both

    asyncio.run(run())


def test_recall_shows_a_proposed_correction_in_place_of_the_wrong_text_and_freezes_it() -> None:
    from cayu.knowledge.at_use import KNOWLEDGE_CORRECTION_INFIX, KNOWLEDGE_WRONG_PREFIX
    from cayu.knowledge.checks import KnowledgeCorrection
    from cayu.knowledge.corrections import knowledge_correction_id
    from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus

    async def run() -> None:
        sessions, _, session, _ = await _fixture()
        # Proposals are written and read in the reader's scope, which admits pending ones.
        scope = KnowledgeAccessScope.for_namespace(
            "project:cayu", allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING]
        )
        knowledge = _CountingKnowledgeStore(access_scope=scope)
        await knowledge.create_entry(
            KnowledgeEntry(
                id="release-day", namespace="project:cayu", text="The release ships on Friday."
            )
        )
        messages = [Message.text("user", "When does the release ship?")]
        notices = InMemoryNoticeStore()
        correction = KnowledgeCorrection(text="The release ships on Monday.")
        plan = Plan(KnowledgeCheckVerdict.wrong("plan_changed", _EVIDENCE, correction=correction))
        policy = _policy()
        results = []
        checkpoint = None
        with (
            knowledge_flags_scope(notices),
            knowledge_checks_scope(KnowledgeCheckBinding(plan.checks(), notices=notices)),
        ):
            for step in (1, 2):
                request = _request(
                    sessions=sessions,
                    knowledge=knowledge,
                    session=session,
                    messages=[*messages, *[Message.text("assistant", "tool round")] * (step - 1)],
                    step=step,
                )
                result = await policy.build_with_checkpoint(request, checkpoint=checkpoint)
                checkpoint = result.checkpoint
                results.append(result)
        first, second = results
        manifest = _manifest(first)
        assert _j(KNOWLEDGE_CORRECTION_INFIX + "The release ships on Monday.") in manifest
        assert "on Friday" not in manifest
        projection = first.checkpoint["automatic_recall"]["projection"]
        corrected = [
            item
            for item in projection["focus"]["items"]
            if "flags" in item and item["flags"][-1].startswith(KNOWLEDGE_WRONG_PREFIX)
        ]
        assert corrected and all(item["text"] == "" for item in corrected)
        # Frozen with the recall: the next step renders the same bytes without checking.
        assert _manifest(second) == manifest and plan.calls == 1
        # The admission records the correction the model read, not the withheld revision.
        [admitted] = [
            telemetry.payload
            for telemetry in first.recall_telemetry
            if telemetry.event_type == EventType.KNOWLEDGE_LOOKUP
        ]
        proposal = knowledge_correction_id(
            KnowledgeRevisionRef(entry_id="release-day", revision=1), "plan_changed"
        )
        assert admitted["shown_ids"] == [proposal] and admitted["entry_ids"] == []
        assert admitted["shown_as"] == ["text"]

    asyncio.run(run())


def test_with_checks_off_at_use_recall_still_shows_what_they_recorded() -> None:
    from cayu.knowledge.at_use import (
        KNOWLEDGE_CORRECTION_INFIX,
        KNOWLEDGE_WRONG_PREFIX,
        KNOWLEDGE_WRONG_WITHHELD_SUFFIX,
    )
    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.knowledge.corrections import propose_knowledge_correction
    from cayu.knowledge.flags import raise_knowledge_flag
    from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeStatus

    async def recall(wrong: str) -> str:
        sessions, _, session, _ = await _fixture()
        scope = KnowledgeAccessScope.for_namespace(
            "project:cayu", allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING]
        )
        knowledge = _CountingKnowledgeStore(access_scope=scope)
        await knowledge.create_entry(
            KnowledgeEntry(
                id="release-day", namespace="project:cayu", text="The release ships on Friday."
            )
        )
        entry = await knowledge.get_entry("release-day")
        notices = InMemoryNoticeStore()
        # What a scheduled pass recorded: the flag and the proposed correction.
        await raise_knowledge_flag(
            notices,
            KnowledgeRevisionRef(entry_id="release-day", revision=1),
            "plan_changed",
            "Moved",
        )
        await propose_knowledge_correction(
            scoped_knowledge_reader(knowledge, scope),
            entry,
            KnowledgeCorrection(text="The release ships on Monday."),
            reason="plan_changed",
            check_id="release-plan",
            evidence=_EVIDENCE,
            at=entry.updated_at,
        )
        plan = Plan(KnowledgeCheckVerdict.cannot_tell())
        binding = KnowledgeCheckBinding(plan.checks(at_use=False, wrong=wrong), notices=notices)
        request = _request(
            sessions=sessions,
            knowledge=knowledge,
            session=session,
            messages=[Message.text("user", "When does the release ship?")],
        )
        with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
            result = await _policy().build_with_checkpoint(request, checkpoint=None)
        assert plan.calls == 0
        return _manifest(result)

    proposed = asyncio.run(recall("propose"))
    assert _j(KNOWLEDGE_CORRECTION_INFIX + "The release ships on Monday.") in proposed
    assert "on Friday" not in proposed
    withheld = asyncio.run(recall("withhold"))
    assert _j(KNOWLEDGE_WRONG_PREFIX + "Moved" + KNOWLEDGE_WRONG_WITHHELD_SUFFIX) in withheld
    assert "on Friday" not in withheld and "on Monday" not in withheld
