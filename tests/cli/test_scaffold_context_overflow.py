"""Generated agents rebuild a request that overflows the model's context window."""

from __future__ import annotations

import asyncio
import importlib
import warnings
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from tests.cli.test_scaffold_coding_reviewer import _git_repository, _write_project

from cayu import EventType, Message, RunRequest
from cayu.budgets.pricing import default_model_catalog
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.base import InputTokenCountResult, ModelContextOverflowError
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.storage import InMemoryKnowledgeStore
from cayu.tasks import InMemoryTaskStore

_SUMMARY = "Summary of the earlier exchanges."
# A catalog model, so the generated policy can budget its window.
_CATALOG_PROVIDER = "anthropic"
_MODEL = "claude-sonnet-4-6"
# About 600,000 estimated tokens of ordinary history: more than the recent
# context the model's budget keeps on a rebuild.
_HISTORY = [
    message
    for turn in range(200)
    for message in (
        Message.text("user", f"Earlier question {turn}."),
        Message.text("assistant", f"Earlier answer {turn}: " + "x" * 12_000),
    )
]


@pytest.fixture(autouse=True)
def _local_database(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_REQUIRE_POSTGRES", "CAYU_DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    # The agent preset's automatic memory needs a key; a test value is enough.
    monkeypatch.setenv("CAYU_MEMORY_EVIDENCE_KEY", "test-memory-key-" + "k" * 32)
    monkeypatch.setenv("CAYU_MODEL", _MODEL)


def _message_text(message: Message) -> str:
    return "".join(getattr(part, "text", "") or "" for part in message.content)


def _text(request: ModelRequest) -> str:
    return "\n".join(_message_text(message) for message in request.messages)


class _OverflowOnceProvider(ModelProvider):
    """Reports a context overflow for the first request, summarizes, then answers.

    Its count says every request fits, so the ordinary compaction leaves the
    history alone and only the overflow rebuilds it: a provider whose real limit
    is below the window the model catalog lists.
    """

    name = "scaffold-overflow-test"
    billing_provider_name = _CATALOG_PROVIDER

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests.scaffold_overflow_provider",
            behavior_version="1",
            implementation_version="1",
        )

    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []
        self.summaries = 0

    async def count_input_tokens(self, request: ModelRequest) -> InputTokenCountResult:
        return InputTokenCountResult(input_tokens=1_000, method="official", confidence="high")

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        if any(
            message.role.value == "system" and "summarize" in _message_text(message)
            for message in request.messages
        ):
            self.summaries += 1
            yield ModelStreamEvent.text_delta(_SUMMARY)
            yield ModelStreamEvent.completed({"finish_reason": "stop"})
            return
        self.requests.append(request)
        if len(self.requests) == 1:
            raise ModelContextOverflowError("prompt is too long", provider=self.name)
        yield ModelStreamEvent.text_delta("Answered after the rebuild.")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_a_generated_agent_recovers_from_a_context_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    name = f"overflow-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    provider = _OverflowOnceProvider()
    workspace: dict[str, Path] = {}
    with project_context(project):
        if preset == "coding":
            operations = importlib.import_module("operations.coding")
            monkeypatch.setattr(operations, "_verify_coding_dependencies", lambda root: None)
            workspace["workspace_root"] = _git_repository(tmp_path / "source")

        def build():
            return importlib.import_module("app").build_app(
                provider=provider,
                session_store=InMemorySessionStore(),
                task_store=InMemoryTaskStore(),
                knowledge_store=InMemoryKnowledgeStore(),
                **workspace,
            )

        async def scenario():
            app = build()
            try:
                policy = app._agents[name].context_overflow_policy
                events = [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name=name,
                            session_id="overflow",
                            messages=[*_HISTORY, Message.text("user", "Answer the new question.")],
                        )
                    )
                ]
            finally:
                await app.aclose()
            return policy, events

        policy, events = asyncio.run(scenario())

    assert isinstance(policy, CheckpointCompactionContextPolicy)
    assert isinstance(policy.compactor, ModelCompactor)
    types = [event.type for event in events]
    assert EventType.CONTEXT_OVERFLOW_DETECTED in types
    assert EventType.CONTEXT_OVERFLOW_RECOVERING in types
    assert EventType.CONTEXT_OVERFLOW_FAILED not in types
    assert types[-1] is EventType.SESSION_COMPLETED, events[-1].payload
    assert len(provider.requests) == 2
    # The rebuilt request is a model-written summary plus the recent history the
    # model's budget keeps, not the history that overflowed.
    assert provider.summaries >= 1
    rebuilt = _text(provider.requests[1])
    assert _SUMMARY in rebuilt
    assert "Answer the new question." in rebuilt
    assert "Earlier answer 1: " not in rebuilt
    assert len(rebuilt) < len(_text(provider.requests[0]))


def _overflow_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str, provider: ModelProvider
) -> object:
    name = f"overflow-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    workspace: dict[str, Path] = {}
    with project_context(project):
        if preset == "coding":
            operations = importlib.import_module("operations.coding")
            monkeypatch.setattr(operations, "_verify_coding_dependencies", lambda root: None)
            workspace["workspace_root"] = _git_repository(tmp_path / "source")
        app = importlib.import_module("app").build_app(
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            knowledge_store=InMemoryKnowledgeStore(),
            **workspace,
        )
        try:
            return app._agents[name].context_overflow_policy
        finally:
            asyncio.run(app.aclose())


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_the_generated_overflow_policy_is_budgeted_from_the_model_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    policy = _overflow_policy(tmp_path, monkeypatch, preset, _OverflowOnceProvider())

    info = default_model_catalog().resolve(provider_name=_CATALOG_PROVIDER, model=_MODEL)
    assert info is not None and info.max_output_tokens is not None
    # The window less the reply and the agent's own model's summary, both at the
    # model's output limit; at most half of that is kept verbatim.
    reply = summary = info.max_output_tokens
    trigger = info.context_window - reply - summary
    assert isinstance(policy, CheckpointCompactionContextPolicy)
    assert policy.compact_after_estimated_context_tokens == trigger + reply
    assert policy.max_recent_context_tokens == trigger // 2
    assert policy.reserved_output_tokens == reply


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_the_generated_overflow_policy_is_off_for_a_model_the_catalog_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    monkeypatch.setenv("CAYU_MODEL", "model-the-catalog-lacks")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        policy = _overflow_policy(tmp_path, monkeypatch, preset, _OverflowOnceProvider())

    assert policy is None
    messages = [str(warning.message) for warning in caught]
    assert any(
        "does not recover from a context overflow" in message
        and "model-the-catalog-lacks" in message
        for message in messages
    ), messages


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_the_generated_overflow_policy_carries_no_fixed_token_figures(preset: str) -> None:
    files = project_files("overflow-figures", preset=preset)
    source = next(text for text in files.values() if "def build_context_overflow_policy" in text)
    builder = source[source.index("def build_context_overflow_policy") :]
    builder = builder[: builder.index("\ndef ", 1)]
    assert "resolve_agent_budget(agent, provider)" in builder
    assert "checkpoint_policy(budget)" in builder
    assert "compact_after_estimated_context_tokens" not in builder
    assert "max_recent_context_tokens" not in builder
