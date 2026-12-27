"""An activation policy is shown what a note rests on, and its answer reaches the model."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationAuthority,
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeActivationRequest,
    KnowledgeActivationSource,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
    copy_knowledge_activation_request,
    prepare_knowledge_activation_request,
)
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeChunk, KnowledgeEntry
from cayu.messages import ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.sessions.event_queries import EventQuery
from cayu.storage import migrations as schema
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools import GuardedToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.tools.knowledge import RememberKnowledgePolicy, RememberKnowledgeTool
from cayu.tools.policy import AllowAllToolPolicy

pytestmark = pytest.mark.anyio

_SCOPE = KnowledgeAccessScope.privileged()
_PAGES = {"returns.md": "Returns are accepted within 30 days of delivery."}
_UNTIL = datetime(2099, 1, 1, tzinfo=UTC)
_GOVERNANCE = KnowledgeGovernanceConfig(
    mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
    policy_identity="example-quotes",
    policy_version="1",
)


class QuoteCheck:
    """Keeps a note whose text is in the page its basis names."""

    def __init__(self) -> None:
        self.requests: list[KnowledgeActivationRequest] = []

    async def decide_activation(self, request: KnowledgeActivationRequest):
        self.requests.append(request)
        assert request.candidate_validity is not None
        pages = [_PAGES.get(item.reference, "") for item in request.candidate_validity.basis]
        found = any(request.candidate_entry.text in page for page in pages)
        return KnowledgeActivationDecision(
            request_sha256=request.fingerprint,
            disposition="activate" if found else "reject",
            policy_identity="example-quotes",
            policy_version="1",
            code="quote_found" if found else "quote_not_in_source",
        )


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def knowledge(request, tmp_path):
    if request.param == "memory":
        store: Any = InMemoryKnowledgeStore()
    elif request.param == "sqlite":
        from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore

        store = SQLiteKnowledgeStore(tmp_path / "cayu.sqlite")
    else:
        from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

        store = PostgresKnowledgeStore(
            request.getfixturevalue("postgres_test_dsn"),
            min_size=1,
            max_size=4,
            schema_mode=schema.SchemaMode.CREATE,
        )
    try:
        yield store
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            await close()


async def _remember(knowledge, tool, notes, *, tool_policy=None):
    """Each note proposed in turn by a model in one session; what it read, and the events."""

    requests: list[Any] = []

    def script(request):
        requests.append(request)
        step = len(requests) - 1
        if step == len(notes):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        return [
            ModelStreamEvent.tool_call(
                id=f"call-{step}", name="remember_knowledge", arguments=notes[step]
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider(response_factory=script), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"),
            knowledge_store=knowledge,
            knowledge_access_scope=_SCOPE,
        ),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="support", model="scripted"), tools=[tool], tool_policy=tool_policy
    )
    try:
        async for _ in app.run(
            RunRequest(
                agent_name="support", session_id="told", messages=[Message.text("user", "Note.")]
            )
        ):
            pass
        events = await app.session_store.query_events(EventQuery(session_id="told"))
    finally:
        await app.aclose()
    results = [
        part
        for message in requests[-1].messages
        for part in message.content
        if isinstance(part, ToolResultPart)
    ]
    return results, events


def _note(text: str, reference: str = "returns.md") -> dict[str, Any]:
    return {
        "text": text,
        "basis": [{"kind": "page", "reference": reference}],
        "valid_until": _UNTIL.isoformat(),
    }


@pytest.mark.store_semantics
async def test_a_quote_check_reads_the_notes_source_and_its_code_reaches_the_model(
    knowledge,
) -> None:
    check = QuoteCheck()
    tool = RememberKnowledgeTool(
        policy=RememberKnowledgePolicy(governance=_GOVERNANCE), activation_policy=check
    )
    quote = "accepted within 30 days"
    (refused, elsewhere, kept), _ = await _remember(
        knowledge,
        tool,
        [_note("accepted within 90 days"), _note(quote, "other.md"), _note(quote)],
    )

    for result in (refused, elsewhere):
        assert not result.is_error
        assert "Its code: quote_not_in_source." in result.content
        assert (result.structured or {})["activation_code"] == "quote_not_in_source"
    assert (kept.structured or {})["status"] == "active"
    assert [r.candidate_validity.valid_until for r in check.requests] == [_UNTIL] * 3

    request = check.requests[-1]
    entry = await knowledge.get_entry(request.candidate_entry.id, access_scope=_SCOPE)
    assert [item.reference for item in entry.basis] == ["returns.md"]
    # The stored request has the shape an earlier release reads: neither field is in it.
    receipt = await knowledge.load_activation_receipt(request.operation_id, access_scope=_SCOPE)
    stored = receipt.authority.request
    assert stored.candidate_validity is None
    assert stored.fingerprint == request.fingerprint
    dumped = stored.model_dump(mode="json")
    assert "candidate_validity" not in dumped
    assert not {"basis", "valid_until"} & set(dumped["candidate_entry"])


async def test_note_refusal_reaches_the_model_where_a_guards_reason_does_not() -> None:
    class Guard:
        async def check(self, request):
            return ToolPolicyResult(
                decision=ToolPolicyDecision.DENY, reason="Quote returns.md exactly."
            )

    note = _note("accepted within 90 days")
    [withheld], _ = await _remember(
        InMemoryKnowledgeStore(),
        RememberKnowledgeTool(),
        [note],
        tool_policy=GuardedToolPolicy(guards=(Guard(),), then=AllowAllToolPolicy()),
    )
    assert withheld.content == "Tool call denied by policy."

    [told], events = await _remember(
        InMemoryKnowledgeStore(),
        RememberKnowledgeTool(note_refusal=lambda entry: f"Quote {entry.basis[0].reference}."),
        [note],
    )
    assert told.content == "Not stored: Quote returns.md."
    assert any("Quote returns.md." in str(record) for record in events)


def _request(**entry: Any) -> KnowledgeActivationRequest:
    note = KnowledgeEntry(id="note", text="A fact.", status="pending", **entry)
    return prepare_knowledge_activation_request(
        note,
        [KnowledgeChunk(id="chunk", entry_id="note", chunk_index=0, text="A fact.")],
        access_scope=_SCOPE,
        operation_id="operation",
        governance_mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
        source=KnowledgeActivationSource.MODEL_TOOL,
    )


def test_the_validity_is_in_neither_the_request_document_nor_an_authority() -> None:
    at = datetime(2026, 3, 1, tzinfo=UTC)
    plain = _request(created_at=at, updated_at=at)
    rests = _request(
        created_at=at,
        updated_at=at,
        basis=[KnowledgeBasisItem(kind="page", reference="returns.md", observed_at=at)],
        valid_until=_UNTIL,
    )
    assert plain.candidate_validity is not None and plain.candidate_validity.basis == []
    assert rests.model_dump(mode="json") == plain.model_dump(mode="json")
    assert rests.fingerprint == plain.fingerprint

    copied = copy_knowledge_activation_request(rests)
    assert copied == rests
    assert copied.candidate_validity is not None and rests.candidate_validity is not None
    assert copied.candidate_validity.basis is not rests.candidate_validity.basis

    authority = KnowledgeActivationAuthority(
        request=rests,
        decision=KnowledgeActivationDecision(
            request_sha256=rests.fingerprint,
            disposition=KnowledgeActivationDisposition.ACTIVATE,
            policy_identity="example-quotes",
            policy_version="1",
            code="quote_found",
        ),
    )
    assert authority.request.candidate_validity is None
    assert rests.candidate_validity is not None
    assert KnowledgeActivationAuthority.model_validate_json(authority.model_dump_json()) == (
        authority
    )

    with pytest.raises(ValidationError, match="candidate revision's own"):
        KnowledgeActivationRequest.model_validate(
            {
                **rests.model_dump(),
                "candidate_validity": rests.candidate_validity.model_copy(
                    update={"entry_id": "another"}
                ),
            }
        )
