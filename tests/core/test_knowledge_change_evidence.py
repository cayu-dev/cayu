"""What a model's change of a kept entry rests on, and what the old text's evidence still does."""

from __future__ import annotations

from typing import Any

import pytest
from tests.core.test_knowledge_change_tools import Policy, _keep, _tools, _workflow
from tests.core.test_knowledge_flag_tool import (
    NAMESPACE,
    SCOPE,
    Script,
    _app,
    _current,
    _session,
    stores,
)

from cayu.cli.knowledge import _applied_correction_rows, _correction_rows
from cayu.knowledge._change_evidence import evidence_of
from cayu.knowledge._flag_settlement import revise_knowledge_entry
from cayu.knowledge.corrections import knowledge_correction_id
from cayu.knowledge.evidence_confidence import EvidenceConfidence
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.scopes import knowledge_review_scope
from cayu.server._inbox_routes import _knowledge_item
from cayu.tools import FlagKnowledgeTool, RememberKnowledgeTool, ReviseKnowledgeTool
from cayu.tools.base import ToolContext

__all__ = ["stores"]

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_RULE = EvidenceConfidence(levels=(0.4, 0.6, 0.9), contradicted=0.2)
_TEXT = "Returns window for boots is 90 days."
_NEWER = "Returns window for boots is 45 days."
_NEWEST = "Returns window for boots is 40 days."
_MAIL = {"kind": "document", "reference": "mail", "fingerprint": "v1"}
_PAGE = {"kind": "document", "reference": "page", "fingerprint": "v1"}
_REVIEW = knowledge_review_scope(SCOPE)
_ASK = ("search_knowledge", {"query": "returns window boots"})


class Notes:
    """One note, and an agent that changes it."""

    def __init__(self, stores, **policy: Any) -> None:
        self.knowledge, notices = stores
        self.rule = Policy()
        policy.setdefault("evidence_confidence", _RULE)
        self.tools = _tools(self.rule, **policy)
        self.reviewed = _tools(**policy)
        self.stores = (self.knowledge, notices)
        self.entry_id = ""
        self._sessions = 0

    async def remember(self, **cited: Any) -> KnowledgeEntry:
        # Written under the rule, whatever policy the changes have.
        policy = _tools(self.rule, evidence_confidence=_RULE)["revise"]._policy
        made = await RememberKnowledgeTool(policy=policy, activation_policy=Policy()).run(
            ToolContext(
                session_id="writer",
                agent_name="support",
                knowledge_store=self.knowledge,
                knowledge_access_scope=SCOPE,
            ),
            {"text": _TEXT, **cited},
        )
        assert made.structured and made.structured["status"] == "active", made.content
        self.entry_id = made.structured["entry"]["entry_id"]
        return await _current(self.knowledge, self.entry_id)

    async def change(self, tool: Any, revision: int = 1, *, times: int = 1, **args: Any):
        script = Script()
        app = _app(*self.stores, script, tool)
        call = (
            tool.spec.name,
            {"entry_id": self.entry_id, "revision": revision, "reason": "Tidier.", **args},
        )
        self._sessions += 1
        try:
            results = await _session(app, script, f"s{self._sessions}", [_ASK, *[call] * times])
        finally:
            await app.aclose()
        return results[1] if times == 1 else results[1:]

    async def revise(self, text: str = _NEWER, revision: int = 1, **args: Any):
        return await self.change(self.tools["revise"], revision, text=text, **args)

    async def state(self, entry_id: str | None = None) -> tuple[Any, list[tuple[str, str]]]:
        entry = await _current(self.knowledge, entry_id or self.entry_id)
        rows = await evidence_of(self.knowledge, entry, access_scope=SCOPE)
        return entry.confidence, sorted(
            (row.role.value, row.source_id or row.source_uri or "") for row in rows
        )

    @property
    def proposal_id(self) -> str:
        ref = KnowledgeRevisionRef(entry_id=self.entry_id, revision=1)
        return knowledge_correction_id(ref, "revise")


@pytest.mark.parametrize(
    ("old", "new", "confidence", "evidence"),
    [
        # Nobody rated the old text.
        ({}, {}, None, []),
        ({}, {"supporting": [_PAGE]}, None, [("supporting", "page")]),
        ({}, {"confidence": 0.9}, 0.4, []),
        # Rated, and not contradicted: weighed again by what the call cites.
        ({"confidence": 0.3}, {}, 0.3, []),
        ({"confidence": 0.9, "supporting": [_PAGE]}, {}, 0.4, []),
        ({"confidence": 0.9}, {"contradicting": [_MAIL]}, 0.2, [("contradicting", "mail")]),
        # Contradicted: that stays until the call answers it, whatever else it cites.
        ({"confidence": 0.9, "contradicting": [_MAIL]}, {}, 0.2, [("contradicting", "mail")]),
        (
            {"confidence": 0.9, "contradicting": [_MAIL]},
            {"confidence": 0.9, "supporting": [_PAGE]},
            0.2,
            [("contradicting", "mail"), ("supporting", "page")],
        ),
        (
            {"confidence": 0.9, "contradicting": [_MAIL]},
            {"contradicting": [_PAGE]},
            0.2,
            [("contradicting", "mail"), ("contradicting", "page")],
        ),
        (
            {"confidence": 0.9, "contradicting": [_MAIL]},
            {"supporting": [{**_MAIL, "fingerprint": "v2"}]},
            0.4,
            [("supporting", "mail")],
        ),
        (
            {"confidence": 0.9, "contradicting": [_MAIL]},
            {"supporting": [_PAGE], "contradicting": [_MAIL]},
            0.2,
            [("contradicting", "mail"), ("supporting", "page")],
        ),
        # Contradicted and never rated: a confidence stated later is limited too.
        ({"contradicting": [_MAIL]}, {"confidence": 0.9}, 0.2, [("contradicting", "mail")]),
    ],
)
@pytest.mark.parametrize("kept_by", ["rule", "person"])
async def test_new_text_is_as_sure_as_its_evidence_and_an_open_contradiction_allow(
    stores, old, new, confidence, evidence, kept_by
) -> None:
    notes = Notes(stores)
    await notes.remember(**old)
    if kept_by == "rule":
        made = await notes.revise(**new)
        assert made.structured["outcome"] == "applied", made.content
        [asked] = notes.rule.requests
        seen = [*asked.evidence, *asked.candidate_contradicting]
        assert sorted((row.role.value, row.source_uri) for row in seen) == evidence
        assert asked.candidate_entry.confidence == confidence
    else:
        made = await notes.change(notes.reviewed["revise"], text=_NEWER, **new)
        assert made.structured["outcome"] == "proposed", made.content
        # What the person decides on is what they get.
        assert await notes.state(notes.proposal_id) == (confidence, evidence)
        await _keep(notes.knowledge, notes.proposal_id)
    assert (await _current(notes.knowledge, notes.entry_id)).text == _NEWER
    assert await notes.state() == (confidence, evidence)


async def test_a_second_revision_does_not_lose_the_contradiction_either(stores) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, contradicting=[_MAIL])
    await notes.revise()
    await notes.revise(_NEWEST, 2, supporting=[_PAGE], confidence=0.9)
    assert await notes.state() == (0.2, [("contradicting", "mail"), ("supporting", "page")])
    # Support belongs to the text it was cited for.
    answered = await notes.revise(_NEWER, 3, supporting=[_MAIL])
    assert answered.structured["outcome"] == "applied"
    assert await notes.state() == (0.4, [("supporting", "mail")])


@pytest.mark.parametrize("cites", [{}, {"supporting": [_PAGE]}])
async def test_without_a_rule_a_limited_confidence_stays_at_most_what_it_was(stores, cites) -> None:
    notes = Notes(stores, evidence_confidence=None)
    await notes.remember(confidence=0.9, contradicting=[_MAIL])
    assert "confidence" not in notes.tools["revise"].spec.input_schema["properties"]
    await notes.revise(**cites)
    confidence, evidence = await notes.state()
    assert confidence == 0.2 and ("contradicting", "mail") in evidence


async def test_a_confidence_the_application_set_is_not_the_models_to_change(stores) -> None:
    notes = Notes(stores)
    notes.entry_id = "set"
    await notes.knowledge.create_entry(
        KnowledgeEntry(id="set", namespace=NAMESPACE, text=_TEXT, confidence=0.3),
        access_scope=SCOPE,
    )
    await notes.revise(confidence=0.9)
    assert await notes.state() == (0.3, [])


async def test_only_kept_entries_at_their_revision_that_the_application_counts_support_it(
    stores,
) -> None:
    notes = Notes(stores)
    knowledge = notes.knowledge
    for name in ("one", "two", "moves"):
        await knowledge.create_entry(
            KnowledgeEntry(id=name, namespace=NAMESPACE, text=f"Seen in {name}."),
            access_scope=SCOPE,
        )

    async def counts(entry: KnowledgeEntry) -> bool:
        if entry.id == "two":
            # Another entry said yes to moves on while this one is looked at.
            await knowledge.append_entry_revision(
                (await _current(knowledge, "moves")).model_copy(
                    update={"revision": 2, "text": "Moved."}
                ),
                expected_revision=1,
                access_scope=SCOPE,
            )
        return True

    tool = ReviseKnowledgeTool(
        policy=notes.tools["revise"]._policy,
        activation_policy=notes.rule,
        counts_as_evidence=counts,
    )
    await notes.remember(confidence=0.9)
    cited = [{"entry_id": name, "revision": 1} for name in ("moves", "one", "two")]
    made = await notes.change(tool, text=_NEWER, supporting=cited[:1] + cited[2:])
    assert made.structured["outcome"] == "applied", made.content
    assert (await notes.state())[0] == 0.6

    # One entry can't be named twice, by the same or another revision.
    for twice in (cited[1:2] * 2, [cited[1], {"entry_id": "one", "revision": 2}]):
        refused = await notes.revise(_NEWEST, 2, supporting=twice)
        assert refused.is_error and "names the same source again" in refused.content
    for source, code in (
        ({"entry_id": "nowhere", "revision": 1}, "cited_entry"),
        ({"entry_id": notes.entry_id, "revision": 1}, "cited_itself"),
    ):
        refused = await notes.revise(_NEWEST, 2, contradicting=[source])
        assert refused.structured["error"] == code
    assert (await _current(knowledge, notes.entry_id)).revision == 2


@pytest.mark.parametrize("direct", [True, False])
async def test_the_same_call_again_is_one_change_and_other_evidence_another(stores, direct) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, contradicting=[_MAIL])
    tool = (notes.tools if direct else notes.reviewed)["revise"]
    again = await notes.change(tool, text=_NEWER, supporting=[_PAGE], times=2)
    outcome = "applied" if direct else "proposed"
    assert [item.structured["outcome"] for item in again] == [outcome] * 2
    assert [item.structured["replayed"] for item in again] == [False, True]
    for other in ({"supporting": []}, {"supporting": [_PAGE], "confidence": 0.1}):
        results = await notes.change(tool, text=_NEWER, times=2, **{"supporting": [_PAGE], **other})
        if direct:
            assert results[0].structured["error"] in ("not_current", "not_shown")
        else:
            assert results[0].structured["outcome"] == "already_proposed"


class _App:
    def redact_json(self, value: Any) -> Any:
        return value


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_a_reviewer_reads_what_spoke_for_and_against_the_old_text(stores, change) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, supporting=[_PAGE], contradicting=[_MAIL])
    more = {"text": _NEWER} if change == "revise" else {"contradicting": [_PAGE]}
    made = await notes.change(notes.reviewed[change], **more)
    said = {
        "revise": (
            "The old text had 1 source for it and 1 source against it (confidence 0.2); the new "
            "text has 1 source against it (confidence 0.2). What the change didn't answer still "
            "speaks against it: 1 source against the old text."
        ),
        "retire": (
            "The entry has 1 source for it and 1 source against it (confidence 0.2). The agent "
            "cites 1 source against it."
        ),
    }[change]
    assert said in made.content
    proposal = await _current(notes.knowledge, made.structured["proposal_id"])
    assert said in str(_knowledge_item(proposal, _App()).detail)
    rows = {row["field"]: row["value"] for row in _correction_rows(proposal.metadata)}
    assert rows["evidence_change"] == said


async def test_a_change_made_at_once_says_it_on_the_revision(stores) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, contradicting=[_MAIL])
    await notes.revise()
    entry = await _current(notes.knowledge, notes.entry_id)
    rows = _applied_correction_rows(entry.metadata, entry.revision)
    [said] = [row["value"] for row in rows if row["field"] == "evidence_change"]
    assert "1 source against it (confidence 0.2)" in said


async def test_a_text_proposed_with_a_flag_keeps_the_contradiction_too(stores) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, contradicting=[_MAIL])
    made = await notes.change(FlagKnowledgeTool(), source="user", corrected_text=_NEWER)
    proposal_id = made.structured["proposal_id"]
    proposal = await _current(notes.knowledge, proposal_id)
    assert "the new text has 1 source against it (confidence 0.2)" in str(
        _knowledge_item(proposal, _App()).detail
    )
    await _keep(notes.knowledge, proposal_id)
    assert (await _current(notes.knowledge, notes.entry_id)).text == _NEWER
    assert await notes.state() == (0.2, [("contradicting", "mail")])


@pytest.mark.parametrize("kept_by", ["rule", "person"])
async def test_the_archive_names_what_the_agent_cited_against_the_entry(stores, kept_by) -> None:
    notes = Notes(stores)
    await notes.remember()
    tools = notes.tools if kept_by == "rule" else notes.reviewed
    made = await notes.change(tools["retire"], contradicting=[_MAIL])
    if kept_by == "rule":
        assert made.structured["outcome"] == "applied", made.content
        [asked] = notes.rule.requests
        assert [row.source_uri for row in asked.candidate_contradicting] == ["mail"]
    else:
        await _keep(notes.knowledge, made.structured["proposal_id"])
    archived = await _workflow(notes.knowledge).get_archived(notes.entry_id)
    assert archived is not None and archived.status is KnowledgeStatus.ARCHIVED
    [recorded] = [
        value["annotations"]
        for value in archived.metadata.values()
        if isinstance(value, dict) and "annotations" in value
    ]
    assert recorded["contradicted_by"] == [
        {"kind": "document", "reference": "mail", "version": "v1"}
    ]


@pytest.mark.parametrize("change", ["revise", "retire"])
async def test_an_application_can_require_evidence_for_a_change(stores, change) -> None:
    notes = Notes(stores, require_change_evidence=True)
    await notes.remember()
    text = {"text": _NEWER} if change == "revise" else {}
    refused = await notes.change(notes.tools[change], **text)
    assert refused.structured.get("error") == "evidence_required", refused
    made = await notes.change(notes.tools[change], contradicting=[_MAIL], **text)
    assert made.structured["outcome"] == "applied", made.content


async def test_a_persons_own_text_settles_the_contradiction_and_another_title_does_not(
    stores,
) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, contradicting=[_MAIL])
    limited = (0.2, [("contradicting", "mail")])
    for revision, edit, left in (
        (1, {"title": "Boots"}, limited),
        (2, {"text": _TEXT, "title": "Shoes"}, limited),
        (3, {"text": _NEWER}, (None, [])),
    ):
        await revise_knowledge_entry(
            notes.knowledge,
            await _current(notes.knowledge, notes.entry_id),
            expected_revision=revision,
            by="maria",
            access_scope=SCOPE,
            **edit,
        )
        assert await notes.state() == left


async def test_a_retirement_that_cites_a_known_source_again_still_asks_the_rule(stores) -> None:
    notes = Notes(stores)
    await notes.remember(confidence=0.9, contradicting=[_MAIL, _PAGE])
    made = await notes.change(
        notes.tools["retire"], contradicting=[{**_MAIL, "fingerprint": "v2"}], times=2
    )
    assert [item.structured["outcome"] for item in made] == ["applied"] * 2, made[0].content
    [asked] = notes.rule.requests
    assert sorted(
        (row.source_uri, row.source_revision) for row in asked.candidate_contradicting
    ) == [
        ("mail", "v2"),
        ("page", "v1"),
    ]
    other = await notes.change(notes.tools["retire"], contradicting=[_PAGE], times=1)
    assert other.structured.get("outcome") != "applied"


async def test_another_retirement_is_not_taken_for_the_one_that_was_made(stores) -> None:
    notes = Notes(stores)
    await notes.remember()
    tool, script = notes.tools["retire"], Script()
    app = _app(*notes.stores, script, tool)
    call = {"entry_id": notes.entry_id, "revision": 1, "reason": "Gone."}
    cited = ([_PAGE], [_PAGE], [_MAIL], [{**_PAGE, "fingerprint": "v2"}], [])
    try:
        _, *made = await _session(
            app,
            script,
            "s",
            [_ASK, *((tool.spec.name, {**call, "contradicting": each}) for each in cited)],
        )
    finally:
        await app.aclose()
    assert [item.structured.get("outcome") for item in made] == ["applied"] * 2 + [None] * 3
    assert [item.structured.get("error") for item in made[2:]] == ["not_current"] * 3


@pytest.mark.parametrize("kept_by", ["rule", "person"])
async def test_without_a_rule_support_does_not_leave_its_confidence_to_another_text(
    stores, kept_by
) -> None:
    notes = Notes(stores, evidence_confidence=None)
    for name in ("one", "two"):
        await notes.knowledge.create_entry(
            KnowledgeEntry(id=name, namespace=NAMESPACE, text=f"Seen in {name}."),
            access_scope=SCOPE,
        )
    cited = [{"entry_id": name, "revision": 1} for name in ("one", "two")]
    assert (await notes.remember(confidence=0.9, supporting=cited)).confidence == 0.9
    tool = (notes.tools if kept_by == "rule" else notes.reviewed)["revise"]
    made = await notes.change(tool, text=_NEWER, times=2)
    assert [item.structured["replayed"] for item in made] == [False, True]
    if kept_by == "person":
        await _keep(notes.knowledge, notes.proposal_id)
    assert (await _current(notes.knowledge, notes.entry_id)).text == _NEWER
    assert await notes.state() == (None, [])


async def test_a_reviewer_reads_every_confidence_a_keep_publishes(stores) -> None:
    capped = Notes(stores)
    await capped.remember()
    made = await capped.change(capped.reviewed["revise"], text=_NEWER, confidence=0.9)
    said = "The old text had no evidence for or against it; the new text has none (confidence 0.4)."
    proposal = await _current(capped.knowledge, made.structured["proposal_id"])
    assert said in made.content and said in str(_knowledge_item(proposal, _App()).detail)

    await capped.knowledge.create_entry(
        KnowledgeEntry(id="set", namespace=NAMESPACE, text=_TEXT, confidence=0.3),
        access_scope=SCOPE,
    )
    capped.entry_id = "set"
    made = await capped.change(capped.reviewed["revise"], text=_NEWER, confidence=0.9)
    proposal = await _current(capped.knowledge, made.structured["proposal_id"])
    assert proposal.confidence == 0.3
    assert "the new text has none (confidence 0.3)" in str(_knowledge_item(proposal, _App()).detail)
    await _keep(capped.knowledge, proposal.id)
    assert (await _current(capped.knowledge, "set")).confidence == 0.3


async def test_what_a_change_cites_is_dated_when_it_was_cited(stores) -> None:
    notes = Notes(stores)
    old = await notes.remember(contradicting=[_MAIL])
    await notes.revise(supporting=[_PAGE])
    entry = await _current(notes.knowledge, notes.entry_id)
    dates = {
        row.source_uri: row.created_at
        for row in await evidence_of(notes.knowledge, entry, access_scope=SCOPE)
    }
    assert dates["mail"] <= old.updated_at < dates["page"]


_STARTS: dict[str, dict[str, Any]] = {
    "unrated": {},
    "unlimited": {"confidence": 0.3},
    "supported": {"confidence": 0.5, "supporting": [{"entry_id": "one", "revision": 1}]},
    "contradicted": {"confidence": 0.9, "contradicting": [_MAIL]},
    "set by the application": {},
}
_CITES: list[dict[str, Any]] = [
    {},
    {"contradicting": [{**_MAIL, "fingerprint": "v2"}]},
    {"contradicting": [_MAIL, _PAGE]},
]
_WAYS = [
    *(
        (change, by, cites)
        for change in ("revise", "retire")
        for by in ("rule", "person")
        for cites in _CITES
    ),
    ("flag", "person", {}),
]


def _rows(rows) -> list[tuple[str, str | None, str | None]]:
    return sorted(
        (row.role.value, row.source_id or row.source_uri, row.source_revision) for row in rows
    )


# The rules are the same on every store; the tests above run on each.
@pytest.mark.parametrize("stores", ["memory"], indirect=True)
@pytest.mark.parametrize("weighs", [True, False])
@pytest.mark.parametrize("start", _STARTS)
@pytest.mark.parametrize(("change", "by", "cites"), _WAYS)
async def test_what_was_shown_for_the_decision_is_what_is_published(
    stores, change, by, cites, start, weighs
) -> None:
    notes = Notes(stores, **({} if weighs else {"evidence_confidence": None}))
    knowledge = notes.knowledge
    await knowledge.create_entry(
        KnowledgeEntry(id="one", namespace=NAMESPACE, text="Seen in one."), access_scope=SCOPE
    )
    if start == "set by the application":
        notes.entry_id = "set"
        await knowledge.create_entry(
            KnowledgeEntry(id="set", namespace=NAMESPACE, text=_TEXT, confidence=0.7),
            access_scope=SCOPE,
        )
    else:
        await notes.remember(**_STARTS[start])
    old = await _current(knowledge, notes.entry_id)
    held = _rows(await evidence_of(knowledge, old, access_scope=SCOPE))

    text = {"revise": {"text": _NEWER}, "retire": {}}
    if change == "flag":
        made = await notes.change(FlagKnowledgeTool(), source="user", corrected_text=_NEWER)
    else:
        tool = (notes.tools if by == "rule" else notes.reviewed)[change]
        made = await notes.change(tool, **text[change], **cites)
    if by == "rule":
        # Asked, never quietly left to a person.
        assert made.structured["outcome"] == "applied", made.content
        [asked] = notes.rule.requests
        shown = asked.candidate_entry
        seen = _rows([*asked.evidence, *asked.candidate_contradicting])
    else:
        shown = await _current(knowledge, made.structured["proposal_id"])
        seen = _rows(await evidence_of(knowledge, shown, access_scope=SCOPE))
        after = shown.metadata["cayu:correction"]["evidence_change"]["after"]
        if change != "retire":
            assert after.get("confidence") == shown.confidence
        await _keep(knowledge, shown.id)

    if change == "retire":
        archived = await _workflow(knowledge).get_archived(notes.entry_id)
        assert archived is not None and archived.confidence == old.confidence
        left = _rows(await evidence_of(knowledge, archived, access_scope=_REVIEW))
        assert left == held
        cited = {
            (source["reference"], source["fingerprint"])
            for source in cites.get("contradicting", [])
        }
        [recorded] = [
            value["annotations"].get("contradicted_by", [])
            for value in archived.metadata.values()
            if isinstance(value, dict) and "annotations" in value
        ]
        assert {(item["reference"], item["version"]) for item in recorded} == cited
        assert cited == {
            (source, version)
            for role, source, version in seen
            if (role, source, version) not in held
        } | {item for item in cited if ("contradicting", *item) in held}
        return
    published = await _current(knowledge, notes.entry_id)
    key = "cayu:confidence"
    assert published.text == _NEWER
    assert _rows(await evidence_of(knowledge, published, access_scope=SCOPE)) == seen
    assert published.confidence == shown.confidence
    assert published.metadata.get(key) == shown.metadata.get(key)
    # Nothing that spoke against the old text went without being named.
    assert {row[1] for row in held if row[0] == "contradicting"} <= {row[1] for row in seen}
    if start == "set by the application":
        assert published.confidence == 0.7 and key not in published.metadata
    elif start == "contradicted":
        assert published.confidence == 0.2
