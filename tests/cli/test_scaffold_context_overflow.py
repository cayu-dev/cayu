"""Generated agents rebuild a request that overflows the model's context window."""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from tests.cli.test_scaffold_coding_reviewer import _git_repository, _write_project

from cayu import EventType, Message, RunRequest
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.base import ModelContextOverflowError
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.storage import InMemoryKnowledgeStore
from cayu.tasks import InMemoryTaskStore

_SUMMARY = "Summary of the earlier exchanges."
# About 150,000 estimated tokens of ordinary history, far past the rebuild target.
_HISTORY = [
    message
    for turn in range(120)
    for message in (
        Message.text("user", f"Earlier question {turn}."),
        Message.text("assistant", f"Earlier answer {turn}: " + "x" * 5_000),
    )
]


@pytest.fixture(autouse=True)
def _local_database(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_REQUIRE_POSTGRES", "CAYU_DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    # The agent preset's automatic memory needs a key; a test value is enough.
    monkeypatch.setenv("CAYU_MEMORY_EVIDENCE_KEY", "test-memory-key-" + "k" * 32)


def _message_text(message: Message) -> str:
    return "".join(getattr(part, "text", "") or "" for part in message.content)


def _text(request: ModelRequest) -> str:
    return "\n".join(_message_text(message) for message in request.messages)


class _OverflowOnceProvider(ModelProvider):
    """Reports a context overflow for the first request, summarizes, then answers."""

    name = "scaffold-overflow-test"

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
    # The rebuilt request is a model-written summary plus recent history within
    # the 48,000-token target, not the history that overflowed.
    assert provider.summaries >= 1
    rebuilt = _text(provider.requests[1])
    assert _SUMMARY in rebuilt
    assert "Answer the new question." in rebuilt
    assert len(rebuilt) < len(_text(provider.requests[0])) // 2
