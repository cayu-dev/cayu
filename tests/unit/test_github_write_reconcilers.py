"""A merge, branch update or rerun a restart left unknown: the toolkit's reconcilers read the
state the call's own arguments name, and never write."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.connector_broker_support import context

from cayu.connectors import github
from cayu.connectors.github import _write_reconcilers as reconcilers
from cayu.connectors.github import client as client_module
from cayu.connectors.github._write_reconcilers import WriteLookupIncomplete
from cayu.connectors.github.testing import Call, FakeGitHub, PullRequest, reply
from cayu.runtime._tool_effect_reconciliation import (
    register_tool_effect_reconciler,
    validate_reconciliation_result,
)
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationResult,
    tool_effect_arguments_digest,
)
from cayu.tools import Tool, ToolEffect
from cayu.vaults.redaction import SecretRedactor

KEY = "call-key"
BOT = "my-agent[bot]"
REPO = "acme/widgets"
DISPATCHED = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
NEW_HEAD = "c" * 40
BASE_TIP = "d" * 40


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the client's retry waits."""

    async def skip_wait(seconds: float) -> None:
        pass

    monkeypatch.setattr(client_module, "_sleep", skip_wait)


def _fake() -> FakeGitHub:
    fake = FakeGitHub(login=BOT)
    fake.add_repository(REPO)
    fake.add_pull(REPO, 7, behind_by=2)
    return fake


def _pull(fake: FakeGitHub) -> PullRequest:
    pull = fake.repository(REPO).issues[7]
    assert isinstance(pull, PullRequest)
    return pull


def _tool(fake: FakeGitHub, name: str, **settings: Any) -> Tool:
    [tool] = [t for t in github.tools(fake, include_writes=True, **settings) if t.name == name]
    return tool


def _reconcile(
    fake: FakeGitHub,
    name: str,
    arguments: dict[str, Any] | None,
    receipt: ToolEffectReceipt | None = None,
    dispatched_at: datetime | None = DISPATCHED,
    **settings: Any,
) -> ToolEffectReconciliationResult:
    registration = _tool(fake, name, **settings).tool_effect_reconciler
    assert registration is not None
    registered = register_tool_effect_reconciler(
        registration, effect=ToolEffect.EXTERNAL, redactor=SecretRedactor()
    )
    call_context = ToolEffectReconciliationContext(
        session_id="session-1",
        session_instance_id="instance-1",
        tool_round_id="round-1",
        tool_call_id="call-1",
        tool_name=name,
        idempotency_key=KEY,
        intent_digest="a" * 64,
        arguments_digest=tool_effect_arguments_digest(arguments or {}),
        record_revision=1,
        arguments=arguments,
        dispatched_at=dispatched_at,
    )
    result = asyncio.run(registered.operation(context=call_context, receipt=receipt))
    # What the runtime itself checks against the registered contract before settling.
    return validate_reconciliation_result(result, registered=registered, context=call_context)


def _receipt(name: str, schema: str, **structured: Any) -> ToolEffectReceipt:
    return ToolEffectReceipt(
        receipt_id="named-by-a-person",
        receipt_schema=schema,
        receipt_schema_version=1,
        tool_call_id="call-1",
        idempotency_key=KEY,
        tool_name=name,
        outcome="completed",
        message="Found it.",
        structured=structured,
        observed_at=DISPATCHED,
        source="operator",
    )


def _unknown(result: ToolEffectReconciliationResult) -> str:
    assert result.observation == "outcome_unknown" and result.receipt is None
    return result.outcome


def _completed(result: ToolEffectReconciliationResult) -> dict[str, Any]:
    assert (result.outcome, result.observation) == ("completed", "sent")
    assert result.receipt is not None and result.receipt.structured is not None
    return dict(result.receipt.structured)


def test_every_github_write_carries_a_reconciler_that_looks_up() -> None:
    for name in ("github_rerun_failed_jobs", "github_update_branch", "github_merge_pull"):
        registration = _tool(_fake(), name).tool_effect_reconciler
        assert registration is not None and registration.spec.supports_lookup


def _merge_arguments(fake: FakeGitHub) -> dict[str, Any]:
    head = _pull(fake).head_sha
    return {"repository": REPO, "number": 7, "head_sha": head}


def test_a_merge_is_found_by_the_tools_login_at_the_calls_head() -> None:
    fake = _fake()
    _pull(fake).behind_by = 0
    arguments = _merge_arguments(fake)
    assert _unknown(_reconcile(fake, "github_merge_pull", arguments)) == "not_found"

    answer = asyncio.run(_tool(fake, "github_merge_pull").run(context(), arguments))
    writes = len(fake.writes())
    found = _completed(_reconcile(fake, "github_merge_pull", arguments))

    # The same answer the tool gave, and nothing written to find it.
    assert (
        found
        == answer.structured
        == {
            "repository": REPO,
            "number": 7,
            "merged": True,
            "sha": found["sha"],
        }
    )
    assert len(fake.writes()) == writes and not fake.unanswered


def test_a_merge_by_someone_else_or_at_another_head_isnt_the_calls() -> None:
    fake = _fake()
    pull = _pull(fake)
    arguments = _merge_arguments(fake)
    pull.state, pull.merged, pull.merged_by = "closed", True, "octocat"
    pull.merge_commit_sha = "e" * 40
    assert _unknown(_reconcile(fake, "github_merge_pull", arguments)) == "conflict"

    pull.merged_by = BOT
    moved = {**arguments, "head_sha": "f" * 40}
    assert _unknown(_reconcile(fake, "github_merge_pull", moved)) == "conflict"


def test_a_merge_receipt_is_checked_against_the_merge_commit() -> None:
    fake = _fake()
    pull = _pull(fake)
    arguments = _merge_arguments(fake)
    pull.state, pull.merged, pull.merged_by = "closed", True, BOT
    pull.merge_commit_sha = "e" * 40
    named = {"repository": REPO, "number": 7, "merged": True}

    def receipt(sha: str) -> ToolEffectReceipt:
        return _receipt("github_merge_pull", "cayu.github.merge_pull", **named, sha=sha)

    found = _completed(_reconcile(fake, "github_merge_pull", arguments, receipt("e" * 40)))
    assert found["sha"] == "e" * 40
    # Without the arguments the receipt alone names the pull.
    assert _completed(_reconcile(fake, "github_merge_pull", None, receipt("e" * 40)))
    assert _unknown(_reconcile(fake, "github_merge_pull", arguments, receipt("1" * 40))) == (
        "conflict"
    )
    other = _receipt("github_merge_pull", "cayu.github.merge_pull", **{**named, "number": 8})
    assert _unknown(_reconcile(fake, "github_merge_pull", arguments, other)) == "conflict"


def test_a_lookup_without_the_calls_arguments_or_outside_its_repositories_is_unsupported() -> None:
    fake = _fake()
    for name in ("github_rerun_failed_jobs", "github_update_branch", "github_merge_pull"):
        assert _unknown(_reconcile(fake, name, None)) == "unsupported"
    arguments = _merge_arguments(fake)
    scoped = _reconcile(fake, "github_merge_pull", arguments, repositories=["acme/gadgets"])
    assert _unknown(scoped) == "unsupported"
    assert not fake.requests


def _merge_commit(first_parent: str, author: str) -> dict[str, Any]:
    return {
        "sha": NEW_HEAD,
        "parents": [{"sha": first_parent}, {"sha": BASE_TIP}],
        "author": {"login": author},
    }


def _compare(fake: FakeGitHub, commits: list[dict[str, Any]], total: int | None = None) -> None:
    def answer(call: Call, groups: tuple[str, ...]) -> Any:
        return reply(200, {"commits": commits, "total_commits": total or len(commits)})

    fake.route("GET", r"compare/(.+)\.\.\.(.+)", answer)


def test_a_branch_update_is_found_as_the_tools_merge_commit_on_the_calls_head() -> None:
    fake = _fake()
    arguments = _merge_arguments(fake)
    before = arguments["head_sha"]

    # GitHub hasn't merged the base in yet: ask again later.
    waiting = _reconcile(fake, "github_update_branch", arguments)
    assert _unknown(waiting) == "not_found" and waiting.retryable

    _pull(fake).head_sha = NEW_HEAD
    _compare(fake, [_merge_commit(before, BOT)])
    found = _completed(_reconcile(fake, "github_update_branch", arguments))
    assert found == {"repository": REPO, "number": 7, "head_sha": before, "accepted": True}
    receipt = _receipt("github_update_branch", "cayu.github.update_branch", **found)
    assert _completed(_reconcile(fake, "github_update_branch", arguments, receipt)) == found
    assert not fake.writes() and not fake.unanswered


def test_the_fakes_own_finished_branch_update_is_found() -> None:
    fake = _fake()
    arguments = _merge_arguments(fake)

    fake.finish_update(REPO, 7)

    found = _completed(_reconcile(fake, "github_update_branch", arguments))
    assert found == {
        "repository": REPO,
        "number": 7,
        "head_sha": arguments["head_sha"],
        "accepted": True,
    }


def test_a_head_moved_by_anything_else_leaves_the_branch_update_unknown() -> None:
    fake = _fake()
    arguments = _merge_arguments(fake)
    before = arguments["head_sha"]
    _pull(fake).head_sha = NEW_HEAD
    # A person's merge of the base, and a plain commit on the head by the tool's login.
    _compare(
        fake,
        [_merge_commit(before, "octocat"), {**_merge_commit(before, BOT), "parents": [before]}],
    )
    assert _unknown(_reconcile(fake, "github_update_branch", arguments)) == "not_found"

    # GitHub listed only part of the commits since the head: the merge may be among the rest.
    _compare(fake, [_merge_commit(before, "octocat")], total=300)
    with pytest.raises(WriteLookupIncomplete, match="1 of the 300"):
        _reconcile(fake, "github_update_branch", arguments)


def _run_with_attempts(fake: FakeGitHub, attempts: list[tuple[datetime, str]]) -> int:
    run = fake.add_workflow_run(REPO, "a" * 40, run_attempt=len(attempts))

    def answer(call: Call, groups: tuple[str, ...]) -> Any:
        started, actor = attempts[int(groups[1]) - 1]
        return reply(
            200,
            {
                "id": run.id,
                "run_attempt": int(groups[1]),
                "run_started_at": started.isoformat().replace("+00:00", "Z"),
                "triggering_actor": {"login": actor},
            },
        )

    fake.route("GET", r"actions/runs/(\d+)/attempts/(\d+)", answer)
    return run.id


def test_a_rerun_is_an_attempt_the_tools_login_started_after_the_call_was_dispatched() -> None:
    fake = _fake()
    run_id = _run_with_attempts(
        fake,
        [
            (DISPATCHED - timedelta(hours=2), "octocat"),
            (DISPATCHED + timedelta(seconds=1), BOT),
            (DISPATCHED + timedelta(minutes=9), "octocat"),
        ],
    )
    arguments = {"repository": REPO, "run_id": run_id, "head_sha": "a" * 40}

    found = _completed(_reconcile(fake, "github_rerun_failed_jobs", arguments))
    assert found == {"repository": REPO, "run_id": run_id, "head_sha": "a" * 40, "rerun": True}
    assert not fake.writes() and not fake.unanswered

    # GitHub gives whole seconds: an attempt started in the dispatch's own second is found.
    same_second = _reconcile(
        fake,
        "github_rerun_failed_jobs",
        arguments,
        dispatched_at=DISPATCHED + timedelta(seconds=1, microseconds=400_000),
    )
    assert _completed(same_second) == found

    # The run is of another commit than the call named: the tool would have refused it.
    other = {**arguments, "head_sha": "b" * 40}
    assert _unknown(_reconcile(fake, "github_rerun_failed_jobs", other)) == "conflict"


def test_a_rerun_before_the_dispatch_or_by_someone_else_isnt_the_calls() -> None:
    fake = _fake()
    run_id = _run_with_attempts(
        fake,
        [
            (DISPATCHED - timedelta(hours=2), "octocat"),
            (DISPATCHED - timedelta(minutes=30), BOT),
            (DISPATCHED + timedelta(minutes=1), "octocat"),
        ],
    )
    arguments = {"repository": REPO, "run_id": run_id}

    assert _unknown(_reconcile(fake, "github_rerun_failed_jobs", arguments)) == "not_found"
    # The attempt before the dispatch ended the reads: earlier ones were never asked for.
    asked = [call.path.rsplit("/", 1)[-1] for call in fake.requests if "attempts" in call.path]
    assert asked == ["3", "2"]
    # Without a dispatch time nothing tells this call's attempt from an earlier one. Records
    # carry none until the next minor release, so every rerun lookup answers this until then.
    undated = _reconcile(fake, "github_rerun_failed_jobs", arguments, dispatched_at=None)
    assert _unknown(undated) == "unsupported"


def test_a_lookup_stops_itself_when_its_wait_runs_out(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake()
    monkeypatch.setattr(reconcilers, "LOOKUP_TIMEOUT_SECONDS", 0)
    with pytest.raises(WriteLookupIncomplete, match="ran out"):
        _reconcile(fake, "github_merge_pull", _merge_arguments(fake))
