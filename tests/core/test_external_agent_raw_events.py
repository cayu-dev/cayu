"""Adapters can record the CLI's own events, its chosen model and why a run failed."""

from __future__ import annotations

import asyncio
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest
from tests.external_agent_sdk import require_or_skip_codex_sdk, require_or_skip_vendor_sdk

from cayu import CayuApp, RunRequest
from cayu.budgets import BudgetLimit
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import (
    ClaudeAgentAdapter,
    CodexAgentAdapter,
    ExternalAgentError,
    local_agent_launch,
    run_external_agent,
    runner_agent_launch,
)
from cayu.external_agents.base import used_up_quota
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore, TaskQuery
from cayu.testing import FakeSandboxBroker

_FIXTURE = Path(__file__).parents[1] / "fixtures/external_cli_events.py"

# Its quote and backslash are escaped inside JSON text.
HELD = "held-" + 'value"for\\this-test'


def _run(tmp_path, vendor, *, failure="", unstorable="", deltas=0, budget_limits=(), **options):
    """Run the fake CLI; return (raised error, session, task, events)."""

    require_or_skip_vendor_sdk(vendor)
    cli = tmp_path / vendor
    fixture = Path(__file__).parents[1] / "fixtures/external_cli_events.py"
    cli.write_text(
        f"#!/bin/sh\nexport CLI_FAILURE={failure} CLI_UNSTORABLE={unstorable} CLI_DELTAS={deltas}\n"
        f'exec {shlex.quote(sys.executable)} {shlex.quote(str(fixture))} "$@"\n'
    )
    cli.chmod(0o755)

    async def scenario():
        def launch(_context):
            return local_agent_launch(
                cli=str(cli), cwd=str(tmp_path), environment={"HELD_TOKEN": HELD}
            )

        adapter_class = ClaudeAgentAdapter if vendor == "claude" else CodexAgentAdapter
        adapter = adapter_class(launch=launch, **options)
        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        error = None
        try:
            try:
                await run_external_agent(
                    app,
                    RunRequest(
                        agent_name="external",
                        messages=[],
                        execution_deadline=ExecutionDeadline.after(60),
                        budget_limits=budget_limits,
                    ),
                    adapter,
                    prompt="test",
                )
            except ExternalAgentError as exc:
                error = exc
            [task] = await app.task_store.list_tasks(TaskQuery())
            session = await app.session_store.load(task.session_id)
            return error, session, task, await app.session_store.load_events(task.session_id)
        finally:
            await app.aclose()

    return asyncio.run(scenario())


def _assert_nothing_held(events):
    """No stored event holds the token, whole, escaped, or the half after a split."""

    stored = "".join(event.model_dump_json() for event in events)
    assert "for" + "\\" not in stored and "this-test" not in stored


def _raw(events):
    return [e.payload["event"] for e in events if e.type == "custom.external_agent.raw"]


@pytest.mark.parametrize("vendor", ["claude", "codex"])
def test_default_model_is_recorded_with_the_run_and_its_usage(tmp_path, vendor):
    error, session, _task, events = _run(tmp_path, vendor, model=None)
    assert error is None
    assert session.model == "cli-default"
    [reported] = [e for e in events if e.type == "custom.external_agent.model"]
    assert reported.payload["model"] == "chosen-model"
    usage = [e for e in events if e.type == "model.completed"]
    assert usage and {e.payload["model"] for e in usage} == {"chosen-model"}
    assert events[-1].payload["model"] == "chosen-model"
    assert _raw(events) == []


@pytest.mark.parametrize("vendor", ["claude", "codex"])
def test_raw_events_are_the_clis_own_with_secrets_redacted(tmp_path, vendor):
    error, _session, _task, events = _run(tmp_path, vendor, model="named", raw_events=True)
    assert error is None
    raw = _raw(events)
    if vendor == "claude":
        # The SDK skips the type it doesn't know; the raw record keeps it.
        assert [event["type"] for event in raw] == [
            "system",
            "rate_limit_event",
            "newer_than_the_sdk",
            "result",
        ]
        assert raw[0]["tools"] == ["Read"]
        assert raw[1]["rate_limit_info"]["utilization"] == 0.25
        assert raw[2]["note"].startswith("holds ")
    else:
        assert raw[0]["result"]["userAgent"] == "codex/1.2.3"
        [search] = [
            event["params"]["item"]
            for event in raw
            if event.get("params", {}).get("item", {}).get("type") == "webSearch"
        ]
        assert search["query"].startswith("about ")
        assert raw[-1]["method"] == "turn/completed"
        assert not any("delta" in event.get("method", "") for event in raw)
    _assert_nothing_held(events)
    assert not [e for e in events if e.type == "custom.external_agent.model"]


@pytest.mark.parametrize(
    "vendor,failure,codes",
    [
        (
            "claude",
            "error_max_turns",
            {
                "subtype": "error_max_turns",
                "terminal_reason": "max_turns",
                "api_error_status": 529,
            },
        ),
        (
            "codex",
            "failed",
            {"status": "failed", "error_info": "httpConnectionFailed", "http_status_code": 502},
        ),
    ],
)
@pytest.mark.parametrize("raw_events", [False, True])
def test_a_failed_run_says_why(tmp_path, vendor, failure, codes, raw_events):
    error, _session, task, events = _run(
        tmp_path, vendor, failure=failure, model="named", raw_events=raw_events
    )
    assert error is not None and error.codes == codes
    assert task.error["codes"] == codes
    assert events[-1].type == "session.failed" and events[-1].payload["codes"] == codes
    _assert_nothing_held(events)
    assert "this-test" not in str(task.error)
    # The CLI's own words are content, so only the opted-in record has them.
    assert "why it failed" not in str(error)
    assert ("why it failed" in "".join(e.model_dump_json() for e in events)) is raw_events


def test_raw_events_before_a_crash_are_kept(tmp_path):
    error, _session, task, events = _run(
        tmp_path, "codex", failure="crash", model="named", raw_events=True
    )
    assert error is not None and error.codes == {}
    assert "codes" not in task.error
    assert _raw(events)[-1]["method"] == "thread/tokenUsage/updated"


def test_raw_events_before_a_rejected_start_are_kept(tmp_path):
    error, _session, _task, events = _run(
        tmp_path, "codex", failure="rejected", model="named", raw_events=True
    )
    assert error is not None
    version, refusal = _raw(events)
    assert version["result"]["userAgent"] == "codex/1.2.3"
    assert refusal["error"]["message"].startswith("why it failed with ")
    _assert_nothing_held(events)


@pytest.mark.parametrize("vendor,failure", [("claude", "error_max_turns"), ("codex", "failed")])
def test_a_spend_cap_does_not_hide_why_a_run_without_usage_failed(tmp_path, vendor, failure):
    model = "claude-sonnet-5-5" if vendor == "claude" else "gpt-6-sol"
    error, _session, task, _events = _run(
        tmp_path, vendor, failure=failure, model=model, budget_limits=(BudgetLimit.usd(1),)
    )
    assert type(error) is ExternalAgentError and error.codes
    assert task.error["codes"] == error.codes


@pytest.mark.parametrize("vendor", ["claude", "codex"])
def test_an_event_that_cannot_be_stored_is_noted_and_the_run_goes_on(tmp_path, vendor):
    error, _session, _task, events = _run(
        tmp_path, vendor, unstorable="1", model="named", raw_events=True
    )
    assert error is None
    raw = [e.payload for e in events if e.type == "custom.external_agent.raw"]
    omitted = [payload["omitted"] for payload in raw if "omitted" in payload]
    # A NUL byte for both; only Codex's SDK passes a frame over the stored event's limit.
    assert len(omitted) == (1 if vendor == "claude" else 2)
    assert all(note["reason"] and note["bytes"] for note in omitted)
    assert len(raw) > len(omitted)


@pytest.mark.parametrize("raw_events", [False, True])
def test_streamed_pieces_nobody_keeps_do_not_end_the_run(tmp_path, raw_events):
    error, _session, task, events = _run(
        tmp_path, "codex", deltas=2_000, model="named", raw_events=raw_events
    )
    assert error is None and task.status.value == "completed"
    assert len(events) < 100


def test_prose_in_a_failure_code_is_dropped(tmp_path):
    error, *_ = _run(tmp_path, "claude", failure="'not a code'", model="named")
    assert error is not None and "subtype" not in error.codes


def test_a_spend_cap_needs_a_named_model(tmp_path):
    with pytest.raises(ValueError, match="known price"):
        _run(tmp_path, "claude", model=None, budget_limits=(BudgetLimit.usd(1),))


@pytest.mark.parametrize(
    "vendor,codes",
    [
        (
            "claude",
            {
                "subtype": "quota",
                "terminal_reason": "max_turns",
                "api_error_status": 529,
                "quota_window": "seven_day",
                "quota_resets_at": 1_900_000_000,
            },
        ),
        (
            "codex",
            {
                "status": "failed",
                "error_info": "usageLimitExceeded",
                "quota_window": "primary",
                "quota_resets_at": 1_900_000_000,
            },
        ),
    ],
)
def test_a_used_up_quota_says_when_to_try_again(tmp_path, vendor, codes):
    error, _session, task, events = _run(tmp_path, vendor, failure="quota", model="named")
    assert error is not None and error.codes == codes
    assert error.retry_at == datetime.fromtimestamp(1_900_000_000, UTC)
    # The record says it too, so a worker that died after the run can still defer.
    assert task.error["codes"]["quota_resets_at"] == 1_900_000_000
    assert events[-1].payload["codes"] == codes


@pytest.mark.parametrize(
    "vendor,failure,window",
    [
        ("claude", "quota_exit", "seven_day"),
        ("codex", "quota_exit", "primary"),
        # It ended part-way through a frame.
        ("codex", "quota_cut", "primary"),
    ],
)
def test_a_cli_that_died_after_its_quota_was_used_up_says_when_to_try_again(
    tmp_path, vendor, failure, window
):
    error, _session, task, _events = _run(tmp_path, vendor, failure=failure, model="named")
    codes = {"quota_window": window, "quota_resets_at": 1_900_000_000}
    assert error is not None and error.codes == codes
    assert error.retry_at == datetime.fromtimestamp(1_900_000_000, UTC)
    assert task.error["codes"] == codes


@pytest.mark.parametrize(
    "vendor,failure",
    # A login that goes on past its window at extra cost, and a full window that isn't why.
    # Then a CLI that died with quota left, and one still running that the adapter can't read.
    [
        ("claude", "error_max_turns"),
        ("claude", "overage"),
        ("codex", "failed"),
        ("claude", "exit"),
        ("codex", "crash"),
        ("claude", "quota_garbled"),
    ],
)
def test_a_failure_the_quota_did_not_cause_has_no_retry_time(tmp_path, vendor, failure):
    error, *_ = _run(tmp_path, vendor, failure=failure, model="named")
    assert error is not None and error.retry_at is None
    assert "quota_resets_at" not in error.codes


def test_used_up_quota_waits_for_the_last_window_to_reset():
    # A CLI writes these, so a time that isn't one is passed over.
    windows = [("a", 5), ("b", 9), ("d", "soon"), ("e", 10**30), ("f", None), ("g", True)]
    assert used_up_quota(windows) == {"quota_window": "b", "quota_resets_at": 9}
    assert used_up_quota([]) == {}
    assert ExternalAgentError(codes={"quota_resets_at": -1}).retry_at is None


def test_raw_events_are_stored_while_the_sdk_waits_with_one_executor_thread(tmp_path):
    """A store that needs the loop's executor isn't kept waiting by the SDK's own call."""

    require_or_skip_codex_sdk()
    cli = tmp_path / "codex"
    cli.write_text(
        f'#!/bin/sh\nexport CLI_FAILURE=quota\nexec {shlex.quote(sys.executable)} {shlex.quote(str(_FIXTURE))} "$@"\n'
    )
    cli.chmod(0o755)

    async def scenario():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))
        adapter = CodexAgentAdapter(
            model="named",
            raw_events=True,
            launch=lambda _context: local_agent_launch(cli=str(cli), cwd=str(tmp_path)),
        )
        app = CayuApp(
            session_store=SQLiteSessionStore(tmp_path / "sessions.sqlite"),
            task_store=InMemoryTaskStore(),
            enable_logging=False,
        )
        try:
            request = RunRequest(
                agent_name="external", messages=[], execution_deadline=ExecutionDeadline.after(20)
            )
            with pytest.raises(ExternalAgentError) as caught:
                await run_external_agent(app, request, adapter, prompt="test")
            assert caught.value.codes["error_info"] == "usageLimitExceeded"
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_run_whose_deadline_passes_while_codex_writes_on_still_ends(tmp_path):
    require_or_skip_codex_sdk()
    cli = tmp_path / "codex"
    cli.write_text(
        f'#!/bin/sh\nexport CLI_FAILURE=flood\nexec {shlex.quote(sys.executable)} {shlex.quote(str(_FIXTURE))} "$@"\n'
    )
    cli.chmod(0o755)

    async def scenario():
        broker = FakeSandboxBroker(tmp_path / "cloud")
        runner = await broker.runner()
        adapter = CodexAgentAdapter(
            model="named",
            launch=lambda _context: runner_agent_launch(
                runner=runner, cli=str(cli), environment={}
            ),
        )
        app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
        try:
            request = RunRequest(
                agent_name="external", messages=[], execution_deadline=ExecutionDeadline.after(4)
            )
            with pytest.raises(Exception, match=r"(?i)deadline|time"):
                async with asyncio.timeout(60):
                    await run_external_agent(app, request, adapter, prompt="test")
        finally:
            await app.aclose()
            await runner.close()

    asyncio.run(scenario())
