"""A model revises or retires a kept entry it was shown, on every store."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from tests.core.test_knowledge_flag_tool import (
    _NEW,
    _OLD,
    _SEARCH,
    NAMESPACE,
    SCOPE,
    WINDOW,
    Script,
    _app,
    _current,
    _session,
    stores,
)

from cayu.cli.knowledge import _correction_rows
from cayu.knowledge._flag_settlement import confirm_knowledge_entry, revise_knowledge_entry
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeActivationSource,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.checks import RECHECK_CANNOT_TELL_REASON, KnowledgeChecks
from cayu.knowledge.corrections import (
    knowledge_correction_applied,
    knowledge_correction_id,
    proposed_change_reason,
    proposes_retirement,
)
from cayu.knowledge.evidence_confidence import KNOWLEDGE_CONFIDENCE_METADATA_KEY
from cayu.knowledge.flags import list_knowledge_flags, raise_knowledge_flag
from cayu.knowledge.note_rules import SimilarNoteRule
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeEntry,
    KnowledgeStatus,
)
from cayu.storage.knowledge_review import KnowledgeCorrectionKept, KnowledgeReviewWorkflow
from cayu.tools import (
    RememberKnowledgePolicy,
    RememberKnowledgeTool,
    RetireKnowledgeTool,
    ReviseKnowledgeTool,
)
from cayu.tools.base import ToolContext

__all__ = ["stores"]

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_WHY = "The returns page now says 60 days."
_ACTIVATE = KnowledgeActivationDisposition.ACTIVATE


class Policy:
    """An activation policy that answers ``disposition`` and keeps what it was asked."""

    def __init__(self, disposition=_ACTIVATE, meanwhile=None) -> None:
        self.disposition = disposition
        self.meanwhile = meanwhile
        self.requests: list[Any] = []

    async def decide_activation(self, request: Any) -> KnowledgeActivationDecision:
        self.requests.append(request)
        if self.meanwhile is not None:
            await self.meanwhile()
        return KnowledgeActivationDecision(
            request_sha256=request.fingerprint,
            disposition=self.disposition,
            policy_identity="example-policy",
            policy_version="1",
            code="checked",
        )


def _remember_policy(**changes: Any) -> RememberKnowledgePolicy:
    return RememberKnowledgePolicy(**{"default_namespace": NAMESPACE, **changes})


def _tools(rule: Policy | None = None, **changes: Any) -> dict[str, Any]:
    if rule is not None:
        changes["governance"] = KnowledgeGovernanceConfig(
            mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
            policy_identity="example-policy",
            policy_version="1",
        )
    policy = _remember_policy(**changes)
    return {
        "revise": ReviseKnowledgeTool(policy=policy, activation_policy=rule),
        "retire": RetireKnowledgeTool(policy=policy, activation_policy=rule),
    }


def _call(change: str, **extra: Any) -> tuple[str, dict[str, Any]]:
    arguments = {"entry_id": WINDOW.entry_id, "revision": 1, "reason": _WHY, **extra}
    if change == "revise":
        arguments.setdefault("text", _NEW)
    return f"{change}_knowledge", arguments


def _structured(result: Any) -> dict[str, Any]:
    return result.structured or {}


def _workflow(knowledge) -> KnowledgeReviewWorkflow:
    return KnowledgeReviewWorkflow(knowledge, access_scope=SCOPE)


async def _keep(knowledge, proposal_id: str, operation_id: str = "keep-1"):
    return await _workflow(knowledge).keep(
        proposal_id,
        operation_id=operation_id,
        reviewer_identity="reviewer",
        reviewer_version="1",
        annotations={"reason": "Checked."},
    )


async def _confirm(knowledge, notices) -> None:
    await confirm_knowledge_entry(
        knowledge,
        notices,
        notices,
        await _current(knowledge),
        by="reviewer",
        expected_revision=1,
        access_scope=SCOPE,
    )


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_change_waits_for_a_person_and_keeping_it_makes_it(stores, change) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools()[change])
    proposal_id = knowledge_correction_id(WINDOW, change)
    try:
        _, first, again = await _session(
            app, script, "told", [_SEARCH, _call(change), _call(change)]
        )
        for result in (first, again):
            assert not result.is_error and proposal_id in result.content
            assert _structured(result)["outcome"] == "proposed"
            assert _structured(result)["proposal_id"] == proposal_id
        assert [_structured(r)["replayed"] for r in (first, again)] == [False, True]
        # One proposal, and the entry stands.
        entry = await _current(knowledge)
        assert (entry.revision, entry.text) == (1, _OLD)
        proposal = await _current(knowledge, proposal_id)
        assert proposal.status is KnowledgeStatus.PENDING
        assert proposal.text == (_NEW if change == "revise" else _OLD)
        assert proposal.created_by_type is KnowledgeActorType.MODEL
        assert proposes_retirement(proposal) is (change == "retire")
        assert proposed_change_reason(proposal) == _WHY
        rows = {row["field"]: row["value"] for row in _correction_rows(proposal.metadata)}
        assert rows["retires" if change == "retire" else "corrects"] == "returns-window revision 1"
        assert (rows["session"], rows["evidence"]) == ("told", _WHY)

        kept = await _keep(knowledge, proposal_id)
        assert isinstance(kept, KnowledgeCorrectionKept) and not kept.replayed
        assert (kept.entry.id, kept.entry.revision) == (WINDOW.entry_id, 2)
        assert (kept.reviewer_identity, kept.reason) == ("reviewer", "Checked.")
        repeated = await _keep(knowledge, proposal_id)
        assert repeated.replayed and repeated.entry == kept.entry
        with pytest.raises(ValueError, match="already kept"):
            await _keep(knowledge, proposal_id, "keep-2")
        if change == "revise":
            assert kept.entry.text == _NEW and kept.entry.status is KnowledgeStatus.ACTIVE
        else:
            assert kept.entry.status is KnowledgeStatus.ARCHIVED
            assert await _current(knowledge) is None
            decision = await _workflow(knowledge).archived_decision(kept.entry)
            assert (decision["decided_by"], decision["reason"]) == ("reviewer", _WHY)
    finally:
        await app.aclose()


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_the_applications_rule_can_make_the_change_at_once(stores, change) -> None:
    knowledge, notices = stores
    script, rule = Script(), Policy()
    app = _app(knowledge, notices, script, _tools(rule)[change])
    try:
        await raise_knowledge_flag(notices, WINDOW, "reported_wrong", "Reported")
        other = _call(change, text="Returns: 90 days.") if change == "revise" else None
        _, made, again, *rest = await _session(
            app,
            script,
            "told",
            [_SEARCH, _call(change), _call(change), *([other] if other else [])],
        )
        assert _structured(made)["outcome"] == "applied" and _structured(made)["new_revision"] == 2
        assert _structured(again)["outcome"] == "applied" and _structured(again)["replayed"] is True
        # Another text for the replaced revision isn't the same call.
        assert [_structured(r).get("error") for r in rest] == ["not_current"] * len(rest)
        [request] = rule.requests
        assert request.source is KnowledgeActivationSource.MODEL_TOOL
        assert (request.candidate_retirement is not None) is (change == "retire")
        assert request.expected_revision == 1
        if change == "revise":
            assert request.candidate_entry.created_by == "support"
        assert "candidate_retirement" not in request.model_dump()
        if change == "revise":
            current = await _current(knowledge)
            assert (current.revision, current.text) == (2, _NEW)
            applied = knowledge_correction_applied(current)
            assert applied is not None and applied.check_id == "revise_knowledge"
            record = current.metadata["cayu:revision_edit"]["correction"]
            assert (record["session_id"], record["evidence"]["summary"]) == ("told", _WHY)
        else:
            assert await _current(knowledge) is None
            archived = await _workflow(knowledge).get_archived(WINDOW.entry_id)
            assert archived is not None
            decision = await _workflow(knowledge).archived_decision(archived)
            assert decision["reason"] == _WHY
            annotations = archived.metadata["cayu:review_archive"]["annotations"]
            assert annotations["session_id"] == "told"
            assert annotations["activation"]["code"] == "checked"
        # Nobody is asked about the replaced revision any more, and nothing waits.
        assert await list_knowledge_flags(notices, statuses=("open",)) == []
        assert await _current(knowledge, knowledge_correction_id(WINDOW, change)) is None
    finally:
        await app.aclose()


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_rejected_change_writes_nothing(stores, change) -> None:
    knowledge, notices = stores
    script, rule = Script(), Policy(KnowledgeActivationDisposition.REJECT)
    app = _app(knowledge, notices, script, _tools(rule)[change])
    try:
        _, result = await _session(app, script, "told", [_SEARCH, _call(change)])
        assert result.is_error and _structured(result)["outcome"] == "rejected"
        assert (await _current(knowledge)).revision == 1
        assert await _current(knowledge, knowledge_correction_id(WINDOW, change)) is None
    finally:
        await app.aclose()


@pytest.mark.parametrize("when", ["before", "while_deciding"])
@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_revision_a_person_confirmed_is_only_proposed(stores, change, when) -> None:
    knowledge, notices = stores

    async def confirm() -> None:
        await _confirm(knowledge, notices)

    rule = Policy(meanwhile=confirm if when == "while_deciding" else None)
    if when == "before":
        await confirm()
    script = Script()
    app = _app(knowledge, notices, script, _tools(rule)[change])
    try:
        _, result = await _session(app, script, "told", [_SEARCH, _call(change)])
        assert _structured(result)["outcome"] == "proposed"
        assert _structured(result)["person_confirmed"] is (when == "before")
        assert len(rule.requests) == (0 if when == "before" else 1)
        entry = await _current(knowledge)
        assert (entry.revision, entry.status) == (1, KnowledgeStatus.ACTIVE)
    finally:
        await app.aclose()


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_retitled_revision_a_person_confirmed_is_still_only_proposed(
    stores, change
) -> None:
    knowledge, notices = stores
    await _confirm(knowledge, notices)
    await revise_knowledge_entry(
        knowledge,
        await _current(knowledge),
        title="Our returns window",
        expected_revision=1,
        by="editor",
        access_scope=SCOPE,
        notices=notices,
    )
    rule = Policy()
    script = Script()
    app = _app(knowledge, notices, script, _tools(rule)[change])
    try:
        _, result = await _session(app, script, "told", [_SEARCH, _call(change, revision=2)])
        assert _structured(result)["outcome"] == "proposed"
        assert _structured(result)["person_confirmed"] is True
        assert rule.requests == []
        entry = await _current(knowledge)
        assert (entry.revision, entry.status) == (2, KnowledgeStatus.ACTIVE)
    finally:
        await app.aclose()


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_waiting_proposal_of_a_changed_entry_can_only_be_dropped(stores, change) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools()[change])
    proposal_id = knowledge_correction_id(WINDOW, change)
    try:
        await _session(app, script, "told", [_SEARCH, _call(change)])
        entry = await _current(knowledge)
        await knowledge.append_entry_revision(
            entry.model_copy(update={"revision": 2, "text": "Returns: 45 days."}),
            expected_revision=1,
            access_scope=SCOPE,
        )
        with pytest.raises(ValueError, match="drop the proposal"):
            await _keep(knowledge, proposal_id)
        assert (await _current(knowledge)).revision == 2
        await _workflow(knowledge).reject(
            proposal_id,
            expected_revision=1,
            operation_id="drop-1",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )
        _, stale = await _session(app, script, "later", [_SEARCH, _call(change)])
        assert _structured(stale).get("error") in ("not_current", "not_shown")

        # A rule that refuses what a reviewer turned down: the proposed text was, the text of
        # an entry that a person decided not to retire wasn't.
        rule = SimilarNoteRule(word_threshold=0.99, rejected=True)
        note = await RememberKnowledgeTool(policy=_remember_policy(refuse_similar=rule)).run(
            ToolContext(
                session_id="note",
                agent_name="support",
                knowledge_store=knowledge,
                knowledge_access_scope=SCOPE,
            ),
            {
                "title": "Returns window",
                "text": "Within 30 days of delivery, returns are accepted.",
            },
        )
        assert _structured(note)["written"] is (change == "retire"), note.content
    finally:
        await app.aclose()


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_person_who_dropped_a_change_is_not_asked_again(stores, change) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools()[change])
    try:
        await _session(app, script, "told", [_SEARCH, _call(change)])
        await _workflow(knowledge).reject(
            knowledge_correction_id(WINDOW, change),
            expected_revision=1,
            operation_id="drop-1",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )
        _, again = await _session(app, script, "later", [_SEARCH, _call(change)])
        assert again.is_error and _structured(again)["outcome"] == "dropped"
    finally:
        await app.aclose()


async def test_another_text_for_the_same_revision_is_not_added(stores) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools()["revise"])
    try:
        _, _, other, same = await _session(
            app,
            script,
            "told",
            [
                _SEARCH,
                _call("revise"),
                _call("revise", text="Returns: 90 days."),
                _call("revise", text=_OLD),
            ],
        )
        assert _structured(other)["outcome"] == "already_proposed" and other.is_error
        assert _structured(same)["outcome"] == "already_proposed"
        proposal = await _current(knowledge, knowledge_correction_id(WINDOW, "revise"))
        assert proposal.text == _NEW
    finally:
        await app.aclose()


_PAGE = {"kind": "document", "reference": "returns-page", "fingerprint": "v2"}
_MAIL = {"kind": "document", "reference": "returns-mail"}


@pytest.mark.parametrize("direct", [False, True])
async def test_a_repeat_with_other_sources_is_another_change(stores, direct) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools(Policy() if direct else None)["revise"])
    try:
        for sources, others in (([_PAGE, _MAIL], [[_MAIL], None]), (None, [[_PAGE]])):
            entry_id = "sourced" if sources else "unsourced"
            await knowledge.create_entry(
                KnowledgeEntry(
                    id=entry_id,
                    namespace=NAMESPACE,
                    text=f"The returns window of {entry_id} orders is 30 days.",
                    basis=[
                        KnowledgeBasisItem(observed_at=datetime(2026, 1, 1, tzinfo=UTC), **_MAIL)
                    ],
                ),
                access_scope=SCOPE,
            )

            def call(basis, entry_id=entry_id):
                return _call(
                    "revise", entry_id=entry_id, **({} if basis is None else {"basis": basis})
                )

            repeated = list(reversed(sources)) if sources else sources
            _, first, again, *rest = await _session(
                app,
                script,
                f"told-{entry_id}",
                [_SEARCH, call(sources), call(repeated), *(call(other) for other in others)],
            )
            assert _structured(first)["replayed"] is False, first.content
            assert _structured(again)["replayed"] is True, again.content
            for other in rest:
                assert other.is_error
                said = _structured(other)
                assert (said.get("error") if direct else said["outcome"]) == (
                    "not_current" if direct else "already_proposed"
                )
    finally:
        await app.aclose()


async def test_a_repeat_says_again_that_a_person_confirmed_the_revision(stores) -> None:
    knowledge, notices = stores
    await _confirm(knowledge, notices)
    script = Script()
    app = _app(knowledge, notices, script, _tools()["revise"])
    try:
        _, first, again = await _session(
            app, script, "told", [_SEARCH, _call("revise"), _call("revise")]
        )
        assert _structured(again)["replayed"] is True
        assert [_structured(r)["person_confirmed"] for r in (first, again)] == [True, True]
        assert again.content == first.content
    finally:
        await app.aclose()


@pytest.mark.parametrize(
    "policy",
    [
        {"default_namespace": "elsewhere"},
        {"require_labels": {"team": "returns"}},
        {"allowed_kinds": ("lesson",), "default_kind": "lesson"},
    ],
)
@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_only_what_the_policy_lets_a_model_write_can_change(policy, change) -> None:
    from cayu.notices import InMemoryNoticeStore
    from cayu.storage.memory import InMemoryKnowledgeStore

    knowledge, notices, script, rule = (
        InMemoryKnowledgeStore(),
        InMemoryNoticeStore(),
        Script(),
        (Policy()),
    )
    await knowledge.create_entry(
        KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, title="Returns window", text=_OLD),
        access_scope=SCOPE,
    )
    app = _app(knowledge, notices, script, _tools(rule, **policy)[change])
    try:
        unshown = await _session(app, script, "unshown", [_call(change)])
        assert _structured(unshown[0])["error"] == "not_shown"
        _, result = await _session(app, script, "told", [_SEARCH, _call(change)])
        assert _structured(result)["error"] == "outside_policy"
        assert rule.requests == [] and (await _current(knowledge)).revision == 1
    finally:
        await app.aclose()


async def test_new_text_is_no_surer_than_the_replaced_one_was_allowed_and_rests_on_its_basis(
    stores,
) -> None:
    knowledge, notices = stores
    await knowledge.create_entry(
        KnowledgeEntry(
            id="capped",
            namespace=NAMESPACE,
            text="Returns window for shoes is 30 days.",
            confidence=0.4,
            metadata={KNOWLEDGE_CONFIDENCE_METADATA_KEY: {"requested": 0.9}},
        ),
        access_scope=SCOPE,
    )
    script = Script()
    app = _app(knowledge, notices, script, _tools(Policy())["revise"])
    basis = [{"kind": "document", "reference": "returns-page", "fingerprint": "v2"}]
    try:
        _, made = await _session(
            app,
            script,
            "told",
            [_SEARCH, _call("revise", entry_id="capped", title="Shoes", basis=basis)],
        )
        assert _structured(made)["outcome"] == "applied"
        entry = await _current(knowledge, "capped")
        # Dropping the confidence would let a model reword its way out of a low one.
        assert (entry.title, entry.confidence) == ("Shoes", 0.4)
        assert entry.metadata[KNOWLEDGE_CONFIDENCE_METADATA_KEY]["requested"] == 0.9
        assert [(b.reference, b.fingerprint) for b in entry.basis] == [("returns-page", "v2")]
    finally:
        await app.aclose()


async def test_a_policy_that_requires_a_basis_requires_it_of_new_text(stores) -> None:
    knowledge, notices = stores
    script = Script()
    app = _app(knowledge, notices, script, _tools(require_basis=True)["revise"])
    try:
        _, bare = await _session(app, script, "told", [_SEARCH, _call("revise")])
        assert _structured(bare)["error"] == "basis_required"
    finally:
        await app.aclose()


async def test_a_change_answers_a_rechecks_question_through_the_application(monkeypatch) -> None:
    from cayu.knowledge.flags import knowledge_flag_key
    from cayu.notices import InMemoryNoticeStore
    from cayu.storage.memory import InMemoryKnowledgeStore

    for change in ("revise", "retire"):
        knowledge, notices, script = InMemoryKnowledgeStore(), InMemoryNoticeStore(), Script()
        await knowledge.create_entry(
            KnowledgeEntry(id=WINDOW.entry_id, namespace=NAMESPACE, text=_OLD), access_scope=SCOPE
        )
        await raise_knowledge_flag(notices, WINDOW, RECHECK_CANNOT_TELL_REASON, "Asked")
        checks = KnowledgeChecks(ask_on_cannot_tell=True)
        app = _app(knowledge, notices, script, _tools(Policy())[change], knowledge_checks=checks)
        resolved, resolve = [], app.resolve_notice

        async def through_app(key, resolved=resolved, resolve=resolve):
            resolved.append(key)
            return await resolve(key)

        monkeypatch.setattr(app, "resolve_notice", through_app)
        try:
            _, made = await _session(app, script, "told", [_SEARCH, _call(change)])
            assert _structured(made)["outcome"] == "applied"
            assert knowledge_flag_key(WINDOW, RECHECK_CANNOT_TELL_REASON) in resolved
        finally:
            await app.aclose()


def test_a_rule_and_its_governance_come_together() -> None:
    for tool in (ReviseKnowledgeTool, RetireKnowledgeTool):
        assert set(tool.spec.input_schema["required"]) >= {"entry_id", "revision", "reason"}
        with pytest.raises(ValueError, match="Reviewed governance"):
            tool(activation_policy=Policy())
        with pytest.raises(ValueError, match="require activation_policy"):
            tool(policy=_tools(Policy())["revise"]._policy)
        with pytest.raises(TypeError, match="decide_activation"):
            tool(activation_policy=object())


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_personal_session_cannot_change_shared_knowledge(stores, change):
    knowledge, _ = stores
    rule = Policy()
    tool = _tools(rule, refuse_session_labels={"sharing": "personal"})[change]
    before = await knowledge.newest_change_sequence()
    result = await tool.run(
        ToolContext(
            session_id="private",
            session_labels={"sharing": "personal"},
            knowledge_access_scope=SCOPE,
            knowledge_store=knowledge,
            idempotency_key="private-change",
        ),
        _call(change)[1],
    )
    assert result.is_error and "shared knowledge" in result.content
    assert not rule.requests
    assert await knowledge.newest_change_sequence() == before
