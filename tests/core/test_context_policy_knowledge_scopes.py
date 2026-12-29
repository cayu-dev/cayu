"""Custom ContextPolicy subclasses receive the same knowledge flag and check scopes."""

from __future__ import annotations

import asyncio
from typing import Literal

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.context import ContextPolicy, ContextRequest
from cayu.context.base import ContextBuildResult, RuntimeManagedContextPolicy
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.at_use import (
    KNOWLEDGE_WRONG_PREFIX,
    KNOWLEDGE_WRONG_WITHHELD_SUFFIX,
    current_knowledge_flag_store,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    current_knowledge_checks,
)
from cayu.knowledge.flags import raise_knowledge_flag
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.messages import MessageRole, TextPart
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelStreamEvent
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore

_SCOPE = KnowledgeAccessScope.privileged()
_REF = KnowledgeRevisionRef(entry_id="returns", revision=1)
_ENTRY_TEXT = "SKU 4411 can be returned for 30 days."
_FLAG_TITLE = "Names a discontinued product"


async def _messages_with_facts(request: ContextRequest) -> list[Message]:
    store = request.reported_knowledge_store()
    assert store is not None
    entry = await store.get_entry("returns", access_scope=_SCOPE)
    notes = await knowledge_use_notes(
        [_REF],
        flags=current_knowledge_flag_store(),
        knowledge=store,
        session_id=request.session.id,
        reader_scope=_SCOPE,
    )
    lines = notes.check_lines(_REF) + [
        f"May be out of date: {flag.title}" for flag in notes.flags_for(_REF)
    ]
    text = "(text withheld)" if _REF in notes.withheld else entry.text
    return [Message.text("system", " | ".join(["FACT: " + text, *lines])), *request.messages]


class _PlainPolicy(ContextPolicy):
    async def build(self, request: ContextRequest) -> list[Message]:
        return await _messages_with_facts(request)


class _ManagedPolicy(RuntimeManagedContextPolicy):
    async def build_with_checkpoint(
        self, request: ContextRequest, *, checkpoint: dict | None
    ) -> ContextBuildResult:
        return ContextBuildResult(messages=await _messages_with_facts(request))


async def _run_with_policy(
    policy: ContextPolicy,
    *,
    session_id: str,
    notice_store: InMemoryNoticeStore | None = None,
    knowledge_checks: KnowledgeChecks | None = None,
    show_knowledge_flags: bool = True,
) -> tuple[list[Message], list]:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    await store.create_entry(KnowledgeEntry(id="returns", text=_ENTRY_TEXT))
    sessions = InMemorySessionStore()
    provider = ScriptedModelProvider(
        [[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed({"finish_reason": "stop"})]]
    )
    app = CayuApp(
        session_store=sessions,
        notice_store=notice_store,
        knowledge_checks=knowledge_checks,
        show_knowledge_flags=show_knowledge_flags,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"),
            knowledge_store=store,
            knowledge_access_scope=_SCOPE,
        ),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="returns-agent", model="model"),
        context_policy=policy,
    )
    try:
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="returns-agent",
                    session_id=session_id,
                    messages=[Message.text("user", "Can I return SKU 4411?")],
                )
            )
        ]
    finally:
        await app.aclose()
    sent = provider.requests[0].messages if provider.requests else []
    return sent, events


def _fact_line(messages: list[Message]) -> str:
    matches = [
        part.text
        for message in messages
        if message.role == MessageRole.SYSTEM
        for part in message.content
        if isinstance(part, TextPart) and part.text.startswith("FACT: ")
    ]
    assert len(matches) == 1
    return matches[0]


def test_plain_and_runtime_managed_context_policies_run_checks_and_withhold_wrong_entries() -> None:
    async def run_case(
        policy_cls: type[ContextPolicy], *, wrong: Literal["propose", "withhold"]
    ) -> tuple[str, int]:
        calls = 0

        async def check_fn(_subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            nonlocal calls
            calls += 1
            return KnowledgeCheckVerdict.wrong(
                "row_removed",
                KnowledgeContradictionEvidence(
                    source="catalog", summary="SKU 4411 is discontinued."
                ),
                title=_FLAG_TITLE,
            )

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-check",
                    reasons=frozenset({"row_removed"}),
                    run=check_fn,
                    without_basis=True,
                )
            ],
            wrong=wrong,
        )
        sent, events = await _run_with_policy(
            policy_cls(),
            session_id=f"{policy_cls.__name__}-{wrong}",
            notice_store=InMemoryNoticeStore(),
            knowledge_checks=checks,
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
        return _fact_line(sent), calls

    async def scenario() -> None:
        managed_propose, managed_propose_calls = await run_case(_ManagedPolicy, wrong="propose")
        plain_propose, plain_propose_calls = await run_case(_PlainPolicy, wrong="propose")
        assert managed_propose_calls == 1
        assert plain_propose_calls == 1
        assert plain_propose == managed_propose
        assert _ENTRY_TEXT in plain_propose
        assert f"May be out of date: {_FLAG_TITLE}" in plain_propose

        managed_withhold, managed_withhold_calls = await run_case(_ManagedPolicy, wrong="withhold")
        plain_withhold, plain_withhold_calls = await run_case(_PlainPolicy, wrong="withhold")
        assert managed_withhold_calls == 1
        assert plain_withhold_calls == 1
        assert plain_withhold == managed_withhold
        assert _ENTRY_TEXT not in plain_withhold
        assert "FACT: (text withheld)" in plain_withhold
        assert (
            f"{KNOWLEDGE_WRONG_PREFIX}{_FLAG_TITLE}{KNOWLEDGE_WRONG_WITHHELD_SUFFIX}"
            in plain_withhold
        )
        assert f"May be out of date: {_FLAG_TITLE}" in plain_withhold

    asyncio.run(scenario())


def test_plain_context_policy_marks_preexisting_flags_from_notice_store() -> None:
    async def scenario() -> None:
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, _REF, "row_removed", _FLAG_TITLE)
        sent, events = await _run_with_policy(
            _PlainPolicy(),
            session_id="plain-existing-flag",
            notice_store=notices,
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
        line = _fact_line(sent)
        assert _ENTRY_TEXT in line
        assert f"May be out of date: {_FLAG_TITLE}" in line

    asyncio.run(scenario())


def test_plain_context_policy_messages_are_unchanged_without_checks_or_flags() -> None:
    async def scenario() -> None:
        sent_without_stores, events_without = await _run_with_policy(
            _PlainPolicy(),
            session_id="plain-no-stores",
        )
        sent_with_empty_stores, events_empty = await _run_with_policy(
            _PlainPolicy(),
            session_id="plain-empty-stores",
            notice_store=InMemoryNoticeStore(),
            knowledge_checks=KnowledgeChecks(),
        )
        assert events_without[-1].type is EventType.SESSION_COMPLETED
        assert events_empty[-1].type is EventType.SESSION_COMPLETED
        assert sent_with_empty_stores == sent_without_stores
        assert _fact_line(sent_with_empty_stores) == f"FACT: {_ENTRY_TEXT}"
        assert current_knowledge_flag_store() is None
        assert current_knowledge_checks() is None

    asyncio.run(scenario())


def test_plain_context_policy_respects_show_knowledge_flags_false_and_resets_scopes_on_error() -> (
    None
):
    class _FailingPolicy(ContextPolicy):
        def __init__(self) -> None:
            self.saw_flags = False
            self.saw_checks = False

        async def build(self, request: ContextRequest) -> list[Message]:
            self.saw_flags = current_knowledge_flag_store() is not None
            self.saw_checks = current_knowledge_checks() is not None
            raise RuntimeError("context policy failed")

    async def scenario() -> None:
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(notices, _REF, "row_removed", _FLAG_TITLE)
        sent, events = await _run_with_policy(
            _PlainPolicy(),
            session_id="plain-flags-disabled",
            notice_store=notices,
            show_knowledge_flags=False,
        )
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert _fact_line(sent) == f"FACT: {_ENTRY_TEXT}"

        failing = _FailingPolicy()
        _, failed_events = await _run_with_policy(
            failing,
            session_id="plain-error-reset",
            notice_store=notices,
            knowledge_checks=KnowledgeChecks(),
        )
        assert failing.saw_flags is True
        assert failing.saw_checks is True
        assert failed_events[-1].type is EventType.SESSION_FAILED
        assert current_knowledge_flag_store() is None
        assert current_knowledge_checks() is None

    asyncio.run(scenario())
