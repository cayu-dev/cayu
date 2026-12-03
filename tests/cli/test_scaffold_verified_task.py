"""Generated projects start with one task that a deterministic verifier must accept.

`operations/completion.py` holds the cited-reply work contract with its verifier,
result resolver and handler, `app.py` registers them, `operations/tasks.py`
creates the task, and an ordinary task worker runs it. `--without tasks` leaves
all of it out.
"""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import pytest
from tests.cli.test_scaffold_coding_reviewer import _write_project

from cayu.cli.project import project_context
from cayu.cli.scaffold import project_files
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import InMemoryKnowledgeStore
from cayu.tasks import (
    CompletionContinuationPolicy,
    InMemoryTaskStore,
    TaskStatus,
    run_task_worker,
)

_REGISTRATION = "        register_verified_work(app)\n"


@pytest.fixture(autouse=True)
def _local_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAYU_DATABASE_URL", "CAYU_REQUIRE_POSTGRES", "CAYU_DATABASE_DIRECT_URL"):
        monkeypatch.delenv(name, raising=False)
    # The agent preset's automatic memory needs a key; a test value is enough.
    monkeypatch.setenv("CAYU_MEMORY_EVIDENCE_KEY", "test-memory-key-" + "k" * 32)


def _reply(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


async def _no_ordinary_task(app, task, worker_id) -> None:
    raise AssertionError(f"Only the cited-reply task was queued, not {task.id}.")


def _settle(tmp_path: Path, preset: str, replies: list[str]):
    """Run one cited-reply task in a fresh project; return the task and the provider."""

    name = f"verified-{preset}"
    project = _write_project(tmp_path / "consumer", project_files(name, preset=preset))
    provider = ScriptedModelProvider([_reply(text) for text in replies])
    with project_context(project):
        tasks = importlib.import_module("operations.tasks")
        app = importlib.import_module("app").build_app(
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
            **({"knowledge_store": InMemoryKnowledgeStore()} if preset == "agent" else {}),
        )

        async def run():
            async with app:
                task = await tasks.create_cited_reply_task(
                    app, task_id="question", request="When does it ship?", reference="REF-7"
                )
                # The ordinary task worker runs it.
                await run_task_worker(
                    app, app.task_store, _no_ordinary_task, worker_id="worker", max_tasks=1
                )
                return await app.task_store.load_task(task.id)

        return asyncio.run(run()), provider


@pytest.mark.parametrize("preset", ["agent", "service", "long-running"])
def test_a_rejected_reply_goes_back_to_the_agent_and_the_fixed_one_completes(
    tmp_path: Path, preset: str
) -> None:
    task, provider = _settle(tmp_path, preset, ["It ships Monday.", "REF-7 ships Monday."])

    assert task.status is TaskStatus.COMPLETED
    assert task.result == {"reply": "REF-7 ships Monday."}
    assert len(provider.requests) == 2
    assert "reply.missing_reference" in provider.requests[1].messages[-1].content[0].text


def test_a_reply_that_never_cites_its_reference_never_completes(tmp_path: Path) -> None:
    attempts = CompletionContinuationPolicy().max_attempts
    task, provider = _settle(tmp_path, "agent", ["It ships Monday."] * attempts)

    # The library's attempt and repeated-gap ceilings stop the task, never a success.
    assert task.status is TaskStatus.NEEDS_ATTENTION
    assert task.status_reason in {
        "work_contract_attempt_limit",
        "work_contract_repeated_gap_limit",
    }
    assert task.result is None
    assert len(provider.requests) <= attempts


@pytest.mark.parametrize("preset", ["agent", "service", "long-running", "b2b"])
def test_every_preset_with_tasks_registers_the_verifier(preset: str) -> None:
    files = project_files(f"verified-{preset}", preset=preset)

    assert _REGISTRATION in files["app.py"]
    assert "def cited_reply_contract()" in files["operations/completion.py"]
    assert "tests/test_verified_task.py" in files


@pytest.mark.parametrize(("preset", "without"), [("agent", ("tasks",)), ("coding", ())])
def test_without_tasks_and_in_the_coding_preset_the_seams_stay_empty(
    preset: str, without: tuple[str, ...]
) -> None:
    files = project_files("plain", preset=preset, without_capabilities=without)

    assert "register_verified_work" not in files.get("app.py", "")
    assert files["operations/completion.py"] == (
        '"""Completion verification and result resolution boundaries."""\n'
    )
    assert "tests/test_verified_task.py" not in files
