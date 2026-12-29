"""`cayu guide external-agents#the-process-died-after-the-answer` runs on SQLite stores."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import pytest

from cayu import CayuApp, Message, RunRequest
from cayu.cli import main
from cayu.deadlines import ExecutionDeadline
from cayu.events import EventType
from cayu.external_agents import ExternalAgentError, ExternalAgentEvent, run_external_agent
from cayu.sessions import EventQuery, SessionIdentity, SessionQuery, SessionStatus
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore


def _load_section(capsys: pytest.CaptureFixture[str]) -> tuple[str, dict[str, Any]]:
    assert main(["guide", "external-agents"]) == 0
    full_guide = capsys.readouterr().out
    assert "### The process died after the answer" in full_guide
    assert full_guide.index("## Sessions, tasks and deadlines") < full_guide.index(
        "### The process died after the answer"
    )
    assert full_guide.index("### The process died after the answer") < full_guide.index(
        "### Go on with a run after a restart"
    )

    assert main(["guide", "external-agents#the-process-died-after-the-answer"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("### The process died after the answer")
    assert "cayu guide lost-worker" in section
    assert "task.invocation.access_labels" in section
    assert "restart_abandoned_task" in section
    assert "recover_external_agent_run" in section
    assert "concurrency_key" in section
    assert "session.interrupted" in section

    snippets = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(snippets) == 1
    namespace: dict[str, Any] = {}
    exec(
        compile(snippets[0], "external-agents#the-process-died-after-the-answer", "exec"), namespace
    )
    return section, namespace


def _open_app(tmp_path: Path) -> CayuApp:
    return CayuApp(
        session_store=SQLiteSessionStore(tmp_path / "sessions.db"),
        task_store=SQLiteTaskStore(tmp_path / "tasks.db"),
        enable_logging=False,
    )


def test_finished_run_collects_answer_after_caller_crash_without_restarting_adapter(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _, namespace = _load_section(capsys)
    finished_run = namespace["finished_run"]
    run_or_collect = namespace["run_or_collect"]

    expected_output = {"summary": "Three risks found.", "count": 3}

    class CountingAdapter:
        name = "scripted-external"
        provider_name = "scripted"
        model = "scripted-model"

        def __init__(self) -> None:
            self.starts = 0

        async def stream(self, context: Any):
            self.starts += 1
            yield ExternalAgentEvent(
                "usage", {"input_tokens": 100, "output_tokens": 25}, "usage-1", self.model
            )
            yield ExternalAgentEvent("result", {"output": expected_output}, "result-1")

    adapter = CountingAdapter()

    async def scenario() -> None:
        # Process 1: the run finishes inside Cayu, then the caller dies before saving its own state.
        app1 = _open_app(tmp_path)
        try:
            with pytest.raises(RuntimeError, match="caller died"):
                await run_or_collect(
                    app1,
                    adapter,
                    "job-alpha",
                    "Review the checkout.",
                    labels={"team": "platform"},
                )
                raise RuntimeError("caller died before saving its summary")
        finally:
            await app1.aclose()

        assert adapter.starts == 1

        # Process 2: a fresh application on the same SQLite files reads the answer back by label.
        app2 = _open_app(tmp_path)
        try:
            collected = await finished_run(app2, "job-alpha")
            assert collected == expected_output

            again = await run_or_collect(
                app2,
                adapter,
                "job-alpha",
                "Review the checkout.",
                labels={"team": "platform"},
            )
            assert again == expected_output
            assert adapter.starts == 1

            # The extra task/caller labels were kept alongside the run_id label.
            page = await app2.session_store.list_sessions(
                SessionQuery(labels={"team": "platform", "run_id": "job-alpha"}, limit=1)
            )
            assert len(page.sessions) == 1
            assert page.sessions[0].status is SessionStatus.COMPLETED
        finally:
            await app2.aclose()

    asyncio.run(scenario())


def test_finished_run_returns_none_for_failed_run_even_with_result_event(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _, namespace = _load_section(capsys)
    finished_run = namespace["finished_run"]

    class FailAfterResultAdapter:
        name = "scripted-external"
        provider_name = "scripted"
        model = "scripted-model"

        def __init__(self) -> None:
            self.starts = 0

        async def stream(self, context: Any):
            self.starts += 1
            yield ExternalAgentEvent("result", {"output": "stale draft"}, "result-1")
            raise ExternalAgentError("adapter failed after emitting a result")

    class FailWithoutResultAdapter:
        name = "scripted-external"
        provider_name = "scripted"
        model = "scripted-model"

        def __init__(self) -> None:
            self.starts = 0

        async def stream(self, context: Any):
            self.starts += 1
            yield ExternalAgentEvent("text", {"text": "starting"}, "text-1")
            raise ExternalAgentError("adapter crashed before answering")

    after_result = FailAfterResultAdapter()
    before_result = FailWithoutResultAdapter()

    async def scenario() -> None:
        app1 = _open_app(tmp_path)
        try:
            for run_id, adapter in (
                ("job-failed-after-result", after_result),
                ("job-failed-before-result", before_result),
            ):
                with pytest.raises(ExternalAgentError):
                    await run_external_agent(
                        app1,
                        RunRequest(
                            agent_name="vendor-review",
                            messages=[Message.text("user", "Review the checkout.")],
                            labels={"run_id": run_id},
                            execution_deadline=ExecutionDeadline.after(600),
                        ),
                        adapter,
                        prompt="Review the checkout.",
                    )
        finally:
            await app1.aclose()

        assert after_result.starts == 1
        assert before_result.starts == 1

        app2 = _open_app(tmp_path)
        try:
            assert await finished_run(app2, "job-failed-after-result") is None
            assert await finished_run(app2, "job-failed-before-result") is None

            # Confirm the failed session actually recorded both the result and session.failed.
            page = await app2.session_store.list_sessions(
                SessionQuery(labels={"run_id": "job-failed-after-result"}, limit=1)
            )
            assert len(page.sessions) == 1
            failed_session = page.sessions[0]
            assert failed_session.status is SessionStatus.FAILED

            result_events = await app2.session_store.query_events(
                EventQuery(
                    session_id=failed_session.id,
                    event_type="custom.external_agent.result",
                    limit=1,
                )
            )
            assert len(result_events) == 1
            failed_events = await app2.session_store.query_events(
                EventQuery(
                    session_id=failed_session.id,
                    event_type=EventType.SESSION_FAILED,
                    limit=1,
                )
            )
            assert len(failed_events) == 1
        finally:
            await app2.aclose()

    asyncio.run(scenario())


def test_run_or_collect_refuses_to_start_when_session_is_still_running(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, namespace = _load_section(capsys)
    finished_run = namespace["finished_run"]
    run_or_collect = namespace["run_or_collect"]

    class NeverStartAdapter:
        name = "scripted-external"
        provider_name = "scripted"
        model = "scripted-model"

        def __init__(self) -> None:
            self.starts = 0

        async def stream(self, context: Any):
            self.starts += 1
            yield ExternalAgentEvent("result", {"output": "should not run"}, "result-1")

    adapter = NeverStartAdapter()

    async def scenario() -> None:
        app = _open_app(tmp_path)
        try:
            session = await app.session_store.create(
                RunRequest(
                    agent_name="vendor-review",
                    messages=[Message.text("user", "Review the checkout.")],
                    labels={"run_id": "job-live"},
                    execution_deadline=ExecutionDeadline.after(600),
                ),
                identity=SessionIdentity(
                    provider_name="scripted",
                    model="scripted-model",
                    runtime_name="external_agent",
                ),
            )
            await app.session_store.transition_status(
                session.id,
                from_statuses={SessionStatus.PENDING},
                to_status=SessionStatus.RUNNING,
            )

            assert await finished_run(app, "job-live") is None
            queries: list[SessionQuery | None] = []
            real_list_sessions = app.session_store.list_sessions

            async def spy_list_sessions(query: SessionQuery | None = None):
                queries.append(query)
                return await real_list_sessions(query)

            monkeypatch.setattr(app.session_store, "list_sessions", spy_list_sessions)
            with pytest.raises(RuntimeError, match="still running"):
                await run_or_collect(app, adapter, "job-live", "Review the checkout.")
            assert adapter.starts == 0
            # One unfiltered snapshot query prevents a running->completed transition from slipping between queries.
            assert len(queries) == 1
            assert queries[0] is not None
            assert queries[0].status is None
            assert queries[0].labels == {"run_id": "job-live"}
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_interrupted_run_returns_none_from_finished_run_and_blocks_restart(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _, namespace = _load_section(capsys)
    finished_run = namespace["finished_run"]
    run_or_collect = namespace["run_or_collect"]

    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAdapter:
        name = "scripted-external"
        provider_name = "scripted"
        model = "scripted-model"

        def __init__(self) -> None:
            self.starts = 0

        async def stream(self, context: Any):
            self.starts += 1
            started.set()
            await release.wait()
            yield ExternalAgentEvent("result", {"output": "never reached"}, "result-1")

    adapter = BlockingAdapter()

    async def scenario() -> None:
        app1 = _open_app(tmp_path)
        try:
            running = asyncio.create_task(
                run_external_agent(
                    app1,
                    RunRequest(
                        agent_name="vendor-review",
                        messages=[Message.text("user", "Review the checkout.")],
                        labels={"run_id": "job-cancelled"},
                        execution_deadline=ExecutionDeadline.after(600),
                    ),
                    adapter,
                    prompt="Review the checkout.",
                )
            )
            await started.wait()
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        finally:
            await app1.aclose()

        assert adapter.starts == 1

        app2 = _open_app(tmp_path)
        try:
            page = await app2.session_store.list_sessions(
                SessionQuery(labels={"run_id": "job-cancelled"}, limit=1)
            )
            assert len(page.sessions) == 1
            interrupted_session = page.sessions[0]
            assert interrupted_session.status is SessionStatus.INTERRUPTED

            interrupted_events = await app2.session_store.query_events(
                EventQuery(
                    session_id=interrupted_session.id,
                    event_type=EventType.SESSION_INTERRUPTED,
                    limit=1,
                )
            )
            assert len(interrupted_events) == 1

            assert await finished_run(app2, "job-cancelled") is None
            with pytest.raises(RuntimeError, match="was interrupted"):
                await run_or_collect(app2, adapter, "job-cancelled", "Review the checkout.")
            assert adapter.starts == 1
        finally:
            await app2.aclose()

    asyncio.run(scenario())
