"""Execute the Findings route from `cayu guide app-ui#add-an-area` against SQLite stores."""

from __future__ import annotations

import asyncio
import re
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from cayu import AgentSpec, CayuApp
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolCallProposalOutcome,
)
from cayu.cli import main
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.storage import SQLiteSessionStore, SQLiteTaskStepStore, SQLiteTaskStore
from cayu.tasks import TaskCreate, TaskQuery, TaskStatus, complete_managed_task, task_steps
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec


class _ApplyChange(Tool):
    spec = ToolSpec(
        name="apply_change",
        description="Apply one approved change.",
        input_schema={
            "type": "object",
            "properties": {"finding_id": {"type": "string"}},
            "required": ["finding_id"],
        },
        effect=ToolEffect.EXTERNAL,
        max_terminal_payload_bytes=64 * 1024,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:app-ui-guide:apply-change",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content=f"Applied {args['finding_id']}.")


async def _drain(stream: Any) -> list[Any]:
    async with aclosing(stream):
        return [event async for event in stream]


def _resolution(
    outcome: ToolCallProposalOutcome, decision: ToolApprovalDecision
) -> ToolApprovalRequest:
    assert outcome.approval_id and outcome.tool_round_id and outcome.tool_call_id
    return ToolApprovalRequest(
        session_id=outcome.session_id,
        approval_id=outcome.approval_id,
        tool_round_id=outcome.tool_round_id,
        tool_call_id=outcome.tool_call_id,
        decision=decision,
    )


async def _record_finding_task(
    store: SQLiteTaskStore,
    finding_id: str,
    title: str,
    proposal_session_id: str | None,
) -> None:
    created = await store.create_task(TaskCreate(type="finding", input={"finding_id": finding_id}))
    claimed = await store.claim_task("guide-worker", TaskQuery(type="finding"))
    assert claimed is not None and claimed.id == created.id
    await complete_managed_task(
        store,
        claimed,
        "guide-worker",
        {
            "id": finding_id,
            "title": title,
            "proposal_session_id": proposal_session_id,
        },
    )


def test_app_ui_add_an_area_route_reads_live_proposals_and_deliveries(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["guide", "app-ui#add-an-area"]) == 0
    section = capsys.readouterr().out
    assert section.startswith("### Add an area\n")
    assert "operator apps" in section
    assert "cayu guide b2b" in section

    py_blocks = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    assert len(py_blocks) == 1
    namespace: dict[str, Any] = {}
    exec(compile(py_blocks[0], "app-ui#add-an-area", "exec"), namespace)

    findings_router = namespace["findings_router"]
    steps_id = namespace["STEPS_ID"]

    tsx_blocks = re.findall(r"```tsx\n(.*?)```", section, re.DOTALL)
    assert tsx_blocks
    page_tsx = tsx_blocks[0]
    for expected in (
        "proposal_status",
        "delivery",
        '"sent"',
        '"unsettled"',
        '"not_attempted"',
        "not confirmed yet",
    ):
        assert expected in page_tsx, expected
    assert "failed" not in page_tsx

    db_path = tmp_path / "app.sqlite3"
    session_store = SQLiteSessionStore(db_path)
    task_store = SQLiteTaskStore(db_path)
    step_store = SQLiteTaskStepStore(db_path)
    app = CayuApp(
        session_store=session_store,
        task_store=task_store,
        task_step_store=step_store,
        enable_logging=False,
    )
    app.register_agent(
        AgentSpec(name="monitor", model="unconfigured-model"),
        tools=[_ApplyChange()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["apply_change"]),
    )

    send_calls: list[str] = []

    async def seed() -> None:
        steps = task_steps(step_store, steps_id)

        # 1. Sent with act_once; proposal approved and completed.
        approved_proposal = await app.propose_tool_call(
            "monitor", "apply_change", {"finding_id": "disk"}
        )
        await _drain(
            app.resolve_tool_approval(_resolution(approved_proposal, ToolApprovalDecision.APPROVE))
        )
        await _record_finding_task(
            task_store,
            "disk",
            "The disk is almost full",
            approved_proposal.session_id,
        )

        async def send_disk(claim: Any) -> dict[str, str]:
            send_calls.append(f"disk:{claim.token}")
            return {"message_id": "msg-disk"}

        await steps.act_once("send:disk", send_disk)

        # 2. act raised after claiming; proposal still waiting for approval.
        pending_proposal = await app.propose_tool_call(
            "monitor", "apply_change", {"finding_id": "cert"}
        )
        await _record_finding_task(
            task_store,
            "cert",
            "Certificate expires soon",
            pending_proposal.session_id,
        )

        async def send_cert_fails(claim: Any) -> dict[str, str]:
            send_calls.append(f"cert:{claim.token}")
            raise RuntimeError("transport dropped before acknowledgement")

        with pytest.raises(RuntimeError, match="transport dropped"):
            await steps.act_once("send:cert", send_cert_fails)

        # 3. Never sent; proposal denied.
        denied_proposal = await app.propose_tool_call(
            "monitor", "apply_change", {"finding_id": "dns"}
        )
        await _drain(
            app.resolve_tool_approval(_resolution(denied_proposal, ToolApprovalDecision.DENY))
        )
        await _record_finding_task(
            task_store,
            "dns",
            "Unused DNS record",
            denied_proposal.session_id,
        )

        # Task results hold only the finding and proposal session id, never delivery state.
        stored_tasks = await task_store.list_tasks(
            TaskQuery(type="finding", status=TaskStatus.COMPLETED)
        )
        assert len(stored_tasks) == 3
        for task in stored_tasks:
            assert isinstance(task.result, dict)
            assert set(task.result) == {"id", "title", "proposal_session_id"}
            assert "delivery" not in task.result
            assert "sent" not in task.result

    asyncio.run(seed())

    def signed_in_operator() -> dict[str, str]:
        return {"subject": "operator@example.test"}

    web = FastAPI()
    web.include_router(findings_router(app, person=signed_in_operator), prefix="/app")

    try:
        with TestClient(web) as client:
            first = client.get("/app/findings")
            assert first.status_code == 200
            etag = first.headers["etag"]
            assert etag.startswith('W/"')
            assert first.headers["cache-control"] == "private, no-cache"

            rows_by_id = {row["id"]: row for row in first.json()}
            assert rows_by_id == {
                "disk": {
                    "id": "disk",
                    "title": "The disk is almost full",
                    "proposal_status": "completed",
                    "delivery": "sent",
                },
                "cert": {
                    "id": "cert",
                    "title": "Certificate expires soon",
                    "proposal_status": "pending_approval",
                    "delivery": "unsettled",
                },
                "dns": {
                    "id": "dns",
                    "title": "Unused DNS record",
                    "proposal_status": "denied",
                    "delivery": "not_attempted",
                },
            }

            # Unchanged read answers 304 and does not send or reconcile anything.
            unchanged = client.get("/app/findings", headers={"If-None-Match": etag})
            assert unchanged.status_code == 304
            assert unchanged.content == b""
            assert len(send_calls) == 2

            # Bounded by the task query's limit.
            bounded = client.get("/app/findings", params={"limit": 2})
            assert bounded.status_code == 200
            assert len(bounded.json()) == 2

            # The unsettled step is still claimed with no saved result after reading the route.
            async def check_and_reconcile() -> None:
                steps = task_steps(step_store, steps_id)
                assert await steps.load("send:cert") is None
                assert await steps.claim("send:cert") is not None
                await steps.reconcile("send:cert", lambda claim: {"message_id": "msg-cert"})

            asyncio.run(check_and_reconcile())

            # Once reconciled, the live read immediately reflects `sent` with a new ETag.
            after_reconcile = client.get("/app/findings", headers={"If-None-Match": etag})
            assert after_reconcile.status_code == 200
            assert after_reconcile.headers["etag"] != etag
            updated_by_id = {row["id"]: row for row in after_reconcile.json()}
            assert updated_by_id["cert"]["delivery"] == "sent"
    finally:
        asyncio.run(app.aclose())
        asyncio.run(step_store.close())
        asyncio.run(task_store.close())
        asyncio.run(session_store.close())
