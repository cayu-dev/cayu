"""Generated agents compact a long session sized to the model's own context window.

`policies/context.py` gives the primary agent `AdaptiveCompactionContextPolicy`,
with automatic recall around it when memory is selected. A model the policy can't
budget gets no compaction and a warning, never a picked window.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from tests.cli.test_scaffold_coding_reviewer import _git_repository, _write_project
from tests.core.test_model_slots import FakeBroker

import cayu.context.adaptive
from cayu import EventType, Message, RunRequest
from cayu.budgets import ModelCatalog, default_model_catalog
from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.connections import ModelSlots
from cayu.context import AdaptiveCompactionContextPolicy, DefaultContextPolicy, ModelCompactor
from cayu.evals import ScriptedModelProvider
from cayu.memory import AutomaticRecallContextPolicy
from cayu.providers import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.sessions.outcomes import run_to_completion
from cayu.storage import InMemoryKnowledgeStore
from cayu.tasks import InMemoryTaskStore

# A model the bundled catalog lists, so the test follows the catalog.
KNOWN = next(info for info in default_model_catalog().models if info.provider_name == "anthropic")
SUMMARY = "Summary of the earlier exchanges."


@pytest.fixture(autouse=True)
def _local_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_REQUIRE_POSTGRES", "CAYU_DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    # The agent preset's automatic memory needs a key; a test value is enough.
    monkeypatch.setenv("CAYU_MEMORY_EVIDENCE_KEY", "test-memory-key-" + "k" * 32)
    monkeypatch.setenv("CAYU_PROVIDER", "anthropic")
    monkeypatch.setenv("CAYU_MODEL", KNOWN.model)


def _text(message: Message) -> str:
    return "".join(getattr(part, "text", "") or "" for part in message.content)


class _Provider(ModelProvider):
    """Answers every request; a request asking for a summary gets one."""

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests.scaffold_compaction_provider",
            behavior_version="1",
            implementation_version="1",
        )

    def __init__(self, name: str) -> None:
        self.name = name
        self.requests: list[ModelRequest] = []
        self.summaries = 0
        self.summary_models: list[str] = []

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        if any(
            message.role.value == "system" and "summarize" in _text(message)
            for message in request.messages
        ):
            self.summaries += 1
            self.summary_models.append(request.model)
            yield ModelStreamEvent.text_delta(SUMMARY)
        else:
            self.requests.append(request)
            yield ModelStreamEvent.text_delta("Answered.")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _build(preset: str, provider: ModelProvider, tmp_path: Path, monkeypatch):
    workspace: dict[str, Path] = {}
    if preset == "coding":
        operations = importlib.import_module("operations.coding")
        monkeypatch.setattr(operations, "_verify_coding_dependencies", lambda root: None)
        workspace["workspace_root"] = _git_repository(tmp_path / "source")
    return importlib.import_module("app").build_app(
        provider=provider,
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        **workspace,
        **({"knowledge_store": InMemoryKnowledgeStore()} if preset in ("agent", "coding") else {}),
    )


def _compaction(policy):
    """The compaction policy under automatic recall, if recall wraps it."""

    return policy.base_policy if isinstance(policy, AutomaticRecallContextPolicy) else policy


@pytest.mark.parametrize("preset", ["agent", "service", "coding"])
def test_every_preset_compacts_for_a_model_the_catalog_knows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    name = f"compact-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    with project_context(project):
        app = _build(preset, _Provider("anthropic"), tmp_path, monkeypatch)
        try:
            policy = app._agents[name].context_policy
        finally:
            asyncio.run(app.aclose())

    assert isinstance(policy, AutomaticRecallContextPolicy) is (preset == "agent")
    compaction = _compaction(policy)
    assert isinstance(compaction, AdaptiveCompactionContextPolicy)
    assert isinstance(compaction.compactor, ModelCompactor)
    assert compaction.compactor.model == KNOWN.model
    # The default prompt, so the compaction identity survives a restart.
    default_prompt = inspect.signature(ModelCompactor).parameters["system_prompt"].default
    assert compaction.compactor.system_prompt == default_prompt


def test_b2b_registers_compaction_without_recall() -> None:
    registration = project_files("compact-b2b", preset="b2b")["agents/registration.py"]

    assert "memory.context" not in registration
    assert "        context_policy=build_compaction_policy(\n" in registration


def _small_catalog(window: int, output: int) -> ModelCatalog:
    return ModelCatalog(
        catalog_version="test",
        generated_at="2026-01-01",
        models=(KNOWN.model_copy(update={"context_window": window, "max_output_tokens": output}),),
    )


@pytest.mark.parametrize("preset", ["agent", "coding"])
@pytest.mark.parametrize(
    ("case", "reason"),
    [("unlisted", "model-the-catalog-does-not-list"), ("too-small", "too small")],
)
def test_a_model_the_policy_cannot_budget_gets_no_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str, case: str, reason: str
) -> None:
    name = f"unbudgeted-{preset}"
    if case == "unlisted":
        monkeypatch.setenv("CAYU_MODEL", "model-the-catalog-does-not-list")
    else:
        # The window can't hold the output limit twice (reply and summary) plus
        # recent context, so every request would fail to be budgeted.
        small = _small_catalog(200_000, 64_000)
        monkeypatch.setattr(cayu.context.adaptive, "default_model_catalog", lambda: small)
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    with project_context(project):
        with pytest.warns(UserWarning, match=f"does not compact its history.*{reason}"):
            app = _build(preset, _Provider("anthropic"), tmp_path, monkeypatch)
        try:
            policy = app._agents[name].context_policy
        finally:
            asyncio.run(app.aclose())

    # The whole history, under recall in the agent preset.
    assert isinstance(_compaction(policy), DefaultContextPolicy)


def test_a_scripted_provider_turns_compaction_off_without_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    # Generated tests, and a project with no provider set up yet, use one.
    monkeypatch.setenv("CAYU_MODEL", "model-the-catalog-does-not-list")
    project = _write_project(tmp_path / "consumer", project_files("scripted", preset="agent"))
    with project_context(project):
        app = _build("agent", ScriptedModelProvider([]), tmp_path, monkeypatch)
        try:
            policy = app._agents["scripted"].context_policy
        finally:
            asyncio.run(app.aclose())

    assert isinstance(_compaction(policy), DefaultContextPolicy)
    assert not [item for item in recwarn if "does not compact" in str(item.message)]


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_a_long_session_compacts_before_the_request_and_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    # A catalog where the configured model has a 60,000-token window and a
    # 500-token output limit: the trigger is 60,000 - 500 - 500 = 59,000 input
    # tokens. The test provider can't count tokens, so the first request is
    # judged by its JSON size, which this history (about 120,000 bytes) passes.
    small = _small_catalog(60_000, 500)
    monkeypatch.setattr(cayu.context.adaptive, "default_model_catalog", lambda: small)
    history = [
        message
        for turn in range(20)
        for message in (
            Message.text("user", f"Earlier question {turn}."),
            Message.text("assistant", f"Earlier answer {turn}: " + "word " * 1_200),
        )
    ]
    name = f"long-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    provider = _Provider("anthropic")
    with project_context(project):
        app = _build(preset, provider, tmp_path, monkeypatch)

        async def run():
            try:
                return [
                    event
                    async for event in app.run(
                        RunRequest(
                            agent_name=name,
                            session_id="long",
                            messages=[*history, Message.text("user", "Answer the new question.")],
                        )
                    )
                ]
            finally:
                await app.aclose()

        events = asyncio.run(run())

    types = [event.type for event in events]
    assert types[-1] is EventType.SESSION_COMPLETED, events[-1].payload
    assert EventType.CONTEXT_COMPACTION_COMPLETED in types
    # Compaction ran before the model was asked, so overflow recovery never did.
    assert EventType.CONTEXT_OVERFLOW_DETECTED not in types
    assert provider.summaries >= 1 and len(provider.requests) == 1
    sent = "\n".join(_text(message) for message in provider.requests[0].messages)
    assert SUMMARY in sent and "Answer the new question." in sent
    assert len(sent.encode("utf-8")) < 59_000


@pytest.mark.parametrize("preset", ["agent", "coding"])
def test_a_generated_project_summarizes_with_the_model_bound_to_its_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    """Its compactor names the agent's own model, which is only the slot's default."""

    bound = KNOWN.model_copy(
        update={"model": "bound-model", "context_window": 60_000, "max_output_tokens": 500}
    )
    catalog = ModelCatalog(catalog_version="test", generated_at="2026-01-01", models=(KNOWN, bound))
    monkeypatch.setattr(cayu.context.adaptive, "default_model_catalog", lambda: catalog)
    broker = FakeBroker()
    broker.bind("primary", bound.model)
    name = f"bound-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    provider = _Provider("anthropic")
    history = [
        message
        for turn in range(20)
        for message in (
            Message.text("user", f"Earlier question {turn}."),
            Message.text("assistant", "word " * 1_200),
        )
    ]
    with project_context(project):
        app = _build(preset, provider, tmp_path, monkeypatch)
        app._bind_model_slots(ModelSlots(broker))

        async def run():
            try:
                await app.start_model_slots()
                return await run_to_completion(
                    app,
                    RunRequest(agent_name=name, messages=[*history, Message.text("user", "Go.")]),
                )
            finally:
                await app.aclose()

        outcome = asyncio.run(run())

    assert outcome.ok, outcome.error
    assert {request.model for request in provider.requests} == {bound.model}
    assert set(provider.summary_models) == {bound.model}


UNLISTED = "model-the-catalog-does-not-list"


class _ServingProvider(_Provider):
    """A provider that serves its models' limits, as the Gateway does."""

    serves_model_limits = True

    def __init__(self, name: str, served: ModelCatalog | None) -> None:
        super().__init__(name)
        self.served = served
        self.reads = 0

    async def served_model_catalog(self) -> ModelCatalog | None:
        self.reads += 1
        return self.served


def _served(window: int, output: int) -> ModelCatalog:
    return ModelCatalog(
        catalog_version="served",
        generated_at="unspecified",
        models=(
            KNOWN.model_copy(
                update={"model": UNLISTED, "context_window": window, "max_output_tokens": output}
            ),
        ),
    )


@pytest.mark.parametrize("preset", ["agent", "coding"])
@pytest.mark.parametrize(
    ("case", "served", "reason"),
    [
        # As in the long-session test: a 59,000-token trigger the history passes.
        ("sized", _served(60_000, 500), None),
        ("unlisted", None, "no context window"),
        # The window can't hold the output limit twice (reply and summary) plus
        # recent context.
        ("too-small", _served(200_000, 64_000), "too small"),
    ],
)
def test_a_provider_serving_limits_is_sized_on_the_first_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    preset: str,
    case: str,
    served: ModelCatalog | None,
    reason: str | None,
) -> None:
    monkeypatch.setenv("CAYU_MODEL", UNLISTED)
    history = [
        message
        for turn in range(20)
        for message in (
            Message.text("user", f"Earlier question {turn}."),
            Message.text("assistant", f"Earlier answer {turn}: " + "word " * 1_200),
        )
    ]
    name = f"served-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    provider = _ServingProvider("anthropic", served)
    with project_context(project):
        app = _build(preset, provider, tmp_path, monkeypatch)
        compaction = _compaction(app._agents[name].context_policy)
        # Built for the provider without reading its limits.
        assert isinstance(compaction, AdaptiveCompactionContextPolicy)
        assert compaction.uncompacted_if_unsized and provider.reads == 0

        async def run(session_id: str, messages: list[Message]):
            return [
                event
                async for event in app.run(
                    RunRequest(agent_name=name, session_id=session_id, messages=messages)
                )
            ]

        async def runs():
            try:
                first = await run(
                    "first", [*history, Message.text("user", "Answer the new question.")]
                )
                second = await run("second", [Message.text("user", "Another question.")])
                return first, second
            finally:
                await app.aclose()

        with caplog.at_level(logging.WARNING, logger="cayu.context.adaptive"):
            first, second = asyncio.run(runs())

    for events in (first, second):
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload
    compacted = EventType.CONTEXT_COMPACTION_COMPLETED in [event.type for event in first]
    warnings_logged = [
        record.getMessage() for record in caplog.records if "without compaction" in record.message
    ]
    if reason is None:
        assert compacted and warnings_logged == []
    else:
        # The whole history went to the model, and one warning covers both sessions.
        assert not compacted and provider.summaries == 0
        assert len(provider.requests[0].messages) > len(history)
        [warning] = warnings_logged
        assert f"anthropic/{UNLISTED} runs without compaction" in warning and reason in warning
