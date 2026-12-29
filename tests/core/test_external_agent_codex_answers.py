"""What Codex is told about a command it asks for, and when it is told nothing."""

from __future__ import annotations

import asyncio
import shutil
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests.external_agent_sdk import require_or_skip_codex_sdk

from cayu import CayuApp, EventType, RunRequest
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.external_agents import (
    CodexAgentAdapter,
    ExternalAgentError,
    local_agent_launch,
    run_external_agent,
)
from cayu.tasks import InMemoryTaskStore

require_or_skip_codex_sdk()

SECRET = "a-secret-for-this-test"


class _Codex:
    """The scripted Codex of ``external_codex_steps.py``: each of its steps costs a dollar."""

    def __init__(self, root: Path, command: str = "") -> None:
        self.root = root
        script = root / "steps.py"
        shutil.copy(Path(__file__).parents[1] / "fixtures/external_codex_steps.py", script)
        self.cli = root / "codex"
        self.cli.write_text(
            f"#!/bin/sh\nexport CODEX_COMMAND={command}\nexec '{sys.executable}' '{script}'\n"
        )
        self.cli.chmod(0o755)
        self.app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)

    def lines(self, name: str) -> list[str]:
        path = self.root / name
        return path.read_text().splitlines() if path.exists() else []

    async def run(self, authorize: Any, *, cap: str | None = None, seconds: float = 300) -> None:
        price = ModelPrice.fixed(
            provider_name="openai",
            model="test",
            input_per_million=Decimal(0),
            output_per_million=Decimal(500_000),
        )
        limits = [] if cap is None else [BudgetLimit.usd(cap, pricing=PriceBook(prices=(price,)))]
        adapter = CodexAgentAdapter(
            model="test",
            launch=lambda _context: local_agent_launch(
                cli=str(self.cli), cwd=str(self.root), environment={"TEST_TOKEN": SECRET}
            ),
        )
        request = RunRequest(
            agent_name="external",
            messages=[],
            execution_deadline=ExecutionDeadline.after(seconds),
            budget_limits=tuple(limits),
        )
        await run_external_agent(self.app, request, adapter, prompt="Go.", authorize=authorize)


@pytest.mark.parametrize("why", ["the store is away", "the budget is used up"])
def test_a_request_gets_no_answer_once_the_usage_before_it_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """Declined, Codex would go on, and pay for its next step."""

    async def scenario() -> None:
        codex = _Codex(tmp_path)
        away = why == "the store is away"
        emit, asked = codex.app.emit_event, []

        async def authorize(name: str, _arguments: dict[str, Any], _call: str) -> bool:
            asked.append(name)
            return True

        async def stores(event: Any) -> Any:
            if event.type == EventType.MODEL_COMPLETED and "usage_outcome" not in event.payload:
                # Time for the request behind this usage to come as far as it can.
                await asyncio.sleep(1)
                if away:
                    raise OSError("The store is away.")
            return await emit(event)

        monkeypatch.setattr(codex.app, "emit_event", stores)
        with pytest.raises(ExternalAgentError):
            await asyncio.wait_for(codex.run(authorize, cap=None if away else "0.5"), 60)
        assert asked == [] and codex.lines("answers") == []
        assert codex.lines("steps") == ["1"]
        await codex.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("why", ["cancelled", "out of time"])
def test_a_request_gets_no_answer_when_the_run_ends_while_it_waits(
    tmp_path: Path, why: str
) -> None:
    async def scenario() -> None:
        codex = _Codex(tmp_path)
        asked = asyncio.Event()

        async def authorize(*_: Any) -> bool:
            asked.set()
            await asyncio.Event().wait()
            return True

        run = asyncio.create_task(codex.run(authorize, seconds=300 if why == "cancelled" else 15))
        waits = asyncio.create_task(asked.wait())
        # Whichever comes first: a run that ends without asking says why below.
        await asyncio.wait((run, waits), return_when=asyncio.FIRST_COMPLETED)
        waits.cancel()
        if why == "cancelled":
            run.cancel()
        with pytest.raises((asyncio.CancelledError, ExecutionDeadlineExceeded, TimeoutError)):
            await run
        assert codex.lines("answers") == []
        if asked.is_set() or why == "cancelled":  # On a slow machine the time may be up before.
            assert codex.lines("steps") == ["1"]
        await codex.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("why", ["refused", "a secret", "authorize fails"])
def test_a_refused_command_is_declined_and_codex_goes_on(tmp_path: Path, why: str) -> None:
    async def scenario() -> None:
        codex = _Codex(tmp_path, command=SECRET if why == "a secret" else "")

        async def authorize(*_: Any) -> bool:
            if why == "authorize fails":
                raise RuntimeError("Nobody to ask.")
            return why == "a secret"

        await asyncio.wait_for(codex.run(authorize), 60)
        assert codex.lines("answers") == ["decline"] * 3
        assert codex.lines("steps") == ["1", "2", "3"]
        await codex.app.aclose()

    asyncio.run(scenario())
