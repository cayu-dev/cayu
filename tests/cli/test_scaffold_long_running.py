"""The long-running preset generates a working, tested example of each pattern."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.cli.scaffold import project_files
from cayu.cli.scaffold_plan import ScaffoldPlanError, normalize_application_plan

_PATTERN_FILES = (
    "integrations/payments.py",
    "tools/payments.py",
    "policies/tools.py",
    "policies/budgets.py",
    "workflows/invoices.py",
    "operations/timers.py",
    "tests/test_restart.py",
    "tests/test_spend_cap.py",
    "evals/agent.py",
)


def _credential_free_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "CAYU_PROVIDER",
        "CAYU_MODEL",
        "CAYU_DATABASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        environment.pop(name, None)
    environment["PYTHONPATH"] = str(Path(__file__).parents[2] / "src")
    return environment


def _run(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=project,
        env=_credential_free_environment(),
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_long_running_project_passes_its_own_tests_eval_and_check(tmp_path: Path) -> None:
    assert main(["new", "invoices", "--preset", "long-running", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "invoices"
    for relative in _PATTERN_FILES:
        assert (project / relative).is_file(), relative

    pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["cayu"]["workers"] == {"timers": "operations.timers:run_timer_worker"}
    assert pyproject["tool"]["cayu"]["worker_processes"] == {"timers": 1}
    assert pyproject["tool"]["cayu"]["scaffold"]["preset"] == "long-running"
    agents = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Jobs that wait, approve, or spend" in agents
    assert "## Long-running patterns" in agents
    assert "cayu guide long-running" in agents
    # The example composes library parts rather than reimplementing them.
    assert "AlwaysRequireApprovalToolPolicy" in (project / "policies/tools.py").read_text()
    assert "TaskSchedulePolicy" in (project / "operations/timers.py").read_text()
    assert "execution_timeout_s=None" in (project / "operations/timers.py").read_text()
    assert "default_price_book" in (project / "policies/budgets.py").read_text()
    assert "RestartHarness" in (project / "tests/test_restart.py").read_text()

    tests = _run(project, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider")
    assert tests.returncode == 0, tests.stdout + tests.stderr
    # No test failed, skipped or errored (the exit status alone allows skips), and the web
    # app's task series tests are among those that passed. Not a count of every test: each
    # generated test added elsewhere would change it.
    summary = tests.stdout.strip().splitlines()[-1]
    assert " passed" in summary, summary
    assert not any(word in summary for word in ("failed", "skipped", "error", "xfail")), summary
    for name in (
        "test_task_series_show_their_next_and_last_runs",
        "test_a_changed_timetable_and_task_keep_the_last_run",
        "test_a_role_that_may_change_things_pauses_and_resumes_a_series",
    ):
        assert f"PASSED tests/test_web_app.py::{name}" in tests.stdout, name

    evaluation = _run(project, "-m", "cayu", "eval", "run")
    assert evaluation.returncode == 0, evaluation.stdout + evaluation.stderr
    assert json.loads(evaluation.stdout)["status"] == "passed"

    checked = _run(project, "-m", "cayu", "check", "--fail-on", "warning", "--json")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert json.loads(checked.stdout)["diagnostics"] == []


_SEED_TIMERS = """import asyncio
from datetime import UTC, datetime, timedelta

from cayu.tasks import TaskCreate, TaskSchedulePolicy

from app import build_app
from operations.timers import TIMER_TASK_TYPE


def timer(name, available_at):
    return TaskCreate(
        task_id=f"reminder-{name}",
        type=TIMER_TASK_TYPE,
        input={"session_id": f"session-{name}", "attention_id": name, "timer": "reminder"},
        available_at=available_at,
        schedule_policy=TaskSchedulePolicy(),
    )


async def main():
    app = build_app()
    try:
        await app.create_task(timer("due", datetime.now(UTC) - timedelta(seconds=1)))
        await app.create_task(timer("later", datetime(2099, 1, 1, tzinfo=UTC)))
    finally:
        await app.aclose()


asyncio.run(main())
"""


def test_timer_worker_runs_due_timers_until_idle(tmp_path: Path) -> None:
    assert main(["new", "invoices", "--preset", "long-running", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "invoices"
    (project / "seed_timers.py").write_text(_SEED_TIMERS, encoding="utf-8")
    seeded = _run(project, "seed_timers.py")
    assert seeded.returncode == 0, seeded.stdout + seeded.stderr

    worker = _run(project, "-m", "cayu", "worker", "timers", "--until-idle")

    assert worker.returncode == 0, worker.stdout + worker.stderr
    assert json.loads(worker.stdout) == {
        "handled": 1,
        "idle": True,
        "next_available_at": "2099-01-01T00:00:00Z",
        "next_expiry_at": None,
        "maintenance_required": False,
        "continuations_pending": False,
        "attention_required": False,
    }


_PAUSE = """import asyncio

from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.tasks import TaskQuery

from app import build_app
from operations.timers import TIMER_TASK_TYPE
from workflows.invoices import invoice_request

PAY = [
    ModelStreamEvent.tool_call(
        name="pay_invoice", arguments={"invoice_id": "INV-7", "amount_cents": 12500}
    ),
    ModelStreamEvent.completed(
        {"finish_reason": "tool_calls", "usage": {"input_tokens": 100, "output_tokens": 20}}
    ),
]


async def main():
    app = build_app(provider=ScriptedModelProvider([PAY]))
    try:
        async for _ in app.run(invoice_request("Pay INV-7 for $125.", session_id="paused")):
            pass
        tasks = await app.task_store.list_tasks(TaskQuery(type=TIMER_TASK_TYPE))
        print(sorted(task.input["timer"] for task in tasks))
    finally:
        await app.aclose()


asyncio.run(main())
"""


def test_a_pause_schedules_the_worker_run_until_idle(tmp_path: Path) -> None:
    assert main(["new", "invoices", "--preset", "long-running", "--dir", str(tmp_path)]) == 0
    project = tmp_path / "invoices"
    (project / "pause.py").write_text(_PAUSE, encoding="utf-8")

    # No timer worker ran: the pause created its timers itself.
    paused = _run(project, "pause.py")
    assert paused.returncode == 0, paused.stdout + paused.stderr
    assert paused.stdout.strip().splitlines()[-1] == "['deadline', 'reminder']"

    worker = _run(project, "-m", "cayu", "worker", "timers", "--until-idle")
    assert worker.returncode == 0, worker.stdout + worker.stderr
    result = json.loads(worker.stdout.strip().splitlines()[-1])
    # Nothing is due yet; Cloud starts the worker again when the reminder is.
    assert result["handled"] == 0 and result["idle"] is True
    assert result["next_available_at"] is not None


def test_long_running_preset_is_listed_and_requires_its_patterns(capsys) -> None:
    assert main(["new", "--list-presets", "--json"]) == 0
    presets = {entry["name"]: entry for entry in json.loads(capsys.readouterr().out)["presets"]}
    assert presets["long-running"]["supported_executions"] == ["none"]

    plan = normalize_application_plan(name="jobs", agent_name="jobs", preset="long-running")
    assert {"approvals", "human-input", "tasks", "evals"} <= set(plan.capabilities)
    assert "knowledge" not in plan.capabilities
    for capability in ("approvals", "human-input", "tasks"):
        with pytest.raises(ScaffoldPlanError) as excinfo:
            normalize_application_plan(
                name="jobs",
                agent_name="jobs",
                preset="long-running",
                without_capabilities=(capability,),
            )
        assert excinfo.value.code == "capability_required"
    with pytest.raises(ScaffoldPlanError) as excinfo:
        normalize_application_plan(
            name="jobs", agent_name="jobs", preset="long-running", execution="docker"
        )
    assert excinfo.value.code == "unsupported_adapter"


def test_optional_evals_can_be_left_out() -> None:
    files = project_files("jobs", preset="long-running", without_capabilities=("evals",))
    assert "evals/agent.py" not in files
    assert "tests/test_restart.py" in files


@pytest.mark.parametrize("preset", ["agent", "service", "coding"])
def test_every_preset_points_waiting_and_spending_jobs_to_the_guide(
    preset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if preset == "coding":
        from cayu.cli import scaffold

        monkeypatch.setattr(scaffold, "_preflight_coding_commands", lambda *, parent: ("", ""))
    agents = project_files("probe", preset=preset)["AGENTS.md"]
    assert "uv run --no-sync cayu guide long-running" in agents
    assert "`cayu guide long-running#timers`" in agents


def test_payment_tool_rejects_oversized_invoice_before_paying(tmp_path: Path) -> None:
    assert main(["new", "invoices", "--preset", "long-running", "--dir", str(tmp_path)]) == 0
    checked = _run(
        tmp_path / "invoices",
        "-c",
        """
import asyncio
from jsonschema import Draft202012Validator
from cayu import ToolContext
from cayu.tools._terminal_bounds import tool_result_payload_bytes
from integrations.payments import LocalPaymentService
from tools.payments import PayInvoiceTool

async def check():
    payments = LocalPaymentService()
    tool = PayInvoiceTool(payments)
    validator = Draft202012Validator(tool.spec.input_schema)
    oversized = {"invoice_id": "x" * 70000, "amount_cents": 1}
    assert list(validator.iter_errors(oversized))
    result = await tool.run(
        ToolContext(session_id="payment", idempotency_key="oversized"), oversized
    )
    assert result.is_error
    assert payments.payments == {}
    assert tool_result_payload_bytes(result) <= tool.spec.max_terminal_payload_bytes
    for index, invoice_id in enumerate(("x" * 256, "\\x01" * 256, "🌍" * 256)):
        arguments = {"invoice_id": invoice_id, "amount_cents": 1}
        validator.validate(arguments)
        key = f"payment-{index}"
        result = await tool.run(
            ToolContext(session_id="payment", idempotency_key=key), arguments
        )
        assert not result.is_error
        assert result.structured == {"payment_id": payments.payments[key].payment_id}
        assert tool_result_payload_bytes(result) <= tool.spec.max_terminal_payload_bytes
    assert len(payments.payments) == 3

asyncio.run(check())
""",
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr


_GATEWAY_SPEND_CAP = """
import asyncio
import json

import httpx

from cayu import EventType
from cayu.providers import GatewayPrices, GatewayProvider
from cayu.providers.gateway import HttpxGatewayTransport

from app import build_app
from configuration import configured_model
from policies.budgets import session_spend_cap
from workflows.invoices import continue_request, priced_invoice_request, recorded_gateway_prices

MODEL = configured_model()
CATALOG = {"nano_usd": 1000, "reads": 0}


def listed(identity):
    return {
        "id": identity,
        "object": "model",
        "cayu": {
            "schema_version": 1,
            "protocol": "chat_completions",
            "price_id": f"price-{CATALOG['nano_usd']}",
            "currency": "USD",
            "components": [
                {
                    "schema_version": 1,
                    "dimension": dimension,
                    "nano_usd": CATALOG["nano_usd"],
                    "per_units": 1,
                }
                for dimension in ("input_tokens", "output_tokens")
            ],
        },
    }


def handle(request):
    if request.method == "GET":
        CATALOG["reads"] += 1
        body = json.dumps({"data": [listed(MODEL)]})
        return httpx.Response(200, stream=httpx.ByteStream(body.encode()))
    chunks = [
        {"id": "g", "model": MODEL, "choices": [{"index": 0, "delta": {"content": "Done."}}]},
        {
            "id": "g",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        },
    ]
    body = "".join("data: " + json.dumps(c) + "\\n\\n" for c in chunks) + "data: [DONE]\\n\\n"
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=httpx.ByteStream(body.encode()),
    )


async def last_event(events):
    # The last before the hook events of PauseTimers, which runs on every interruption.
    return [event async for event in events if not event.type.startswith("hook.")][-1]


async def main():
    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    provider = GatewayProvider(
        base_url="https://gateway.example/v1", api_key="test-key", transport=transport
    )
    app = build_app(provider=provider)
    try:
        # The bundled book has no Gateway prices, so the default cap refuses the call.
        unpriced = await priced_invoice_request(app, "Pay INV-1.", session_id="unpriced")
        unpriced = unpriced.model_copy(update={"budget_limits": (session_spend_cap(),)})
        refused = await last_event(app.run(unpriced))
        assert refused.payload["limit"] == "estimated_cost", refused.payload
        assert "has no matching pricing" in refused.payload["message"]

        request = await priced_invoice_request(app, "Pay INV-2.", session_id="priced")
        (cap,) = request.budget_limits
        assert cap.pricing.prices[-1].provider_name == "cayu_gateway"
        priced = await last_event(app.run(request))
        assert priced.type is EventType.SESSION_COMPLETED, priced.payload
        assert CATALOG["reads"] == 1

        # The Gateway changes its price. A continuation restates the cap the session
        # started with, from its metadata, without reading the catalog again.
        CATALOG["nano_usd"] = 3000
        session = await app.session_store.load("priced")
        restated = continue_request("priced", gateway_prices=recorded_gateway_prices(session.metadata))
        assert restated.budget_limits == (cap,)
        continued = await last_event(app.resume(restated))
        assert continued.type is EventType.SESSION_COMPLETED, continued.payload
        assert CATALOG["reads"] == 1

        # A cap priced from the changed catalog isn't the session's cap.
        current = await GatewayPrices(provider).price_book()
        try:
            await last_event(app.resume(continue_request("priced", gateway_prices=current)))
        except Exception as refused:
            assert "profile" in str(refused).lower(), refused
        else:
            raise AssertionError("a cap with other prices was accepted")
    finally:
        await app.aclose()
        await provider.aclose()


asyncio.run(main())
"""


def test_a_gateway_project_prices_its_spend_cap_from_the_gateway_catalog(tmp_path: Path) -> None:
    assert (
        main(
            [
                "new",
                "invoices",
                "--preset",
                "long-running",
                "--provider",
                "cayu-gateway",
                "--without",
                "web-app",
                "--dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    project = tmp_path / "invoices"
    budgets = (project / "policies/budgets.py").read_text(encoding="utf-8")
    # The project composes the library's Gateway price source; it doesn't read the catalog itself.
    assert "GatewayPrices(provider)" in budgets
    assert "gateway_prices(provider).price_book()" in budgets
    assert "book.with_fallback(gateway_prices)" in budgets
    timers = (project / "operations/timers.py").read_text(encoding="utf-8")
    assert "gateway_prices=recorded_gateway_prices(session.metadata)" in timers
    (project / "gateway_spend_cap.py").write_text(_GATEWAY_SPEND_CAP, encoding="utf-8")

    checked = _run(project, "gateway_spend_cap.py")

    assert checked.returncode == 0, checked.stdout + checked.stderr
