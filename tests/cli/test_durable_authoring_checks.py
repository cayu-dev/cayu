from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cayu.cli.scaffold_check import check_declared_scaffold_source


def _check(root: Path, source: str, *, name: str = "jobs.py"):
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(source)
    return [(item.code, item.path) for item in check_declared_scaffold_source(root)]


_TIMEOUT = """
import asyncio
from cayu import RunRequest, run_to_completion
async def job(app, request):
    async with asyncio.timeout(60):
        {body}
"""


@pytest.mark.parametrize(
    "body",
    [
        "outcome = await run_to_completion(app, request)",
        "async for event in app.run(request):\n            pass",
        "async for event in self.app.resume(request):\n            pass",
        "async for event in engine.run(RunRequest(agent_name='a', messages=[])):\n            pass",
    ],
)
def test_asyncio_timeout_around_a_run_points_to_run_deadlines(tmp_path, body):
    assert _check(tmp_path, _TIMEOUT.format(body=body)) == [
        ("RUN_DEADLINE_ASYNCIO_TIMEOUT", "jobs.py:5")
    ]
    [finding] = check_declared_scaffold_source(tmp_path)
    assert finding.severity.value == "warning"
    assert "execution_deadline" in str(finding.hint)
    assert "max_elapsed_seconds" in str(finding.hint)
    assert finding.documentation_anchor == "cayu guide diagnostics#run-deadline-asyncio-timeout"


def test_wait_for_around_a_run_points_to_run_deadlines(tmp_path):
    source = (
        "import asyncio\nfrom cayu import send_turn\n"
        "async def job(app, turn):\n    return await asyncio.wait_for(send_turn(app, turn), 60)\n"
    )
    assert _check(tmp_path, source) == [("RUN_DEADLINE_ASYNCIO_TIMEOUT", "jobs.py:4")]


@pytest.mark.parametrize(
    "body",
    [
        "await stop.wait()",
        "await client.post(url)",
        "result = subprocess.run(['true'])",
        "async def later():\n            await run_to_completion(app, request)",
        "await tool.run(ctx, args)",
    ],
)
def test_asyncio_timeout_around_other_work_is_not_reported(tmp_path, body):
    assert _check(tmp_path, _TIMEOUT.format(body=body)) == []


def test_run_names_from_other_libraries_are_not_reported(tmp_path):
    source = (
        "import asyncio\nfrom other import run_to_completion\n"
        "async def job(app, request):\n"
        "    await asyncio.wait_for(run_to_completion(app, request), 60)\n"
        "    await asyncio.wait_for(stop.wait(), 5)\n"
    )
    assert _check(tmp_path, source) == []


def test_allow_unpriced_points_to_pricing_the_model(tmp_path):
    source = (
        "from cayu.budgets import BudgetLimit\n"
        "CAP = BudgetLimit.usd(5, allow_unpriced=True)\n"
        "SAFE = BudgetLimit.usd(5, allow_unpriced=False)\n"
    )
    assert _check(tmp_path, source) == [("BUDGET_UNPRICED_ALLOWED", "jobs.py:2")]
    [finding] = check_declared_scaffold_source(tmp_path)
    assert "with_prices" in str(finding.hint)
    assert 'scope="causal"' in str(finding.hint)


def test_allow_unpriced_outside_cayu_is_not_reported(tmp_path):
    source = "from billing import Limit\nCAP = Limit(allow_unpriced=True)\n"
    assert _check(tmp_path, source) == []


_APPROVAL = """
from cayu.approvals import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
async def settle(app, action, user):
    actor = {actor}
    await app.resolve_tool_approval(
        ToolApprovalRequest(
            session_id=action.session_id,
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision={decision},
            resolved_by=actor,
        )
    )
"""


@pytest.mark.parametrize(
    "actor",
    [
        'ResolutionActor(subject="worker", source=ResolutionActorSource.SYSTEM)',
        'ResolutionActor(subject=user.id, source="system")',
        'ResolutionActor(subject="jobs")',
    ],
)
def test_worker_approving_its_own_pause_points_to_authorization_grants(tmp_path, actor):
    source = _APPROVAL.format(actor=actor, decision="ToolApprovalDecision.APPROVE")
    assert _check(tmp_path, source) == [("APPROVAL_SELF_RESOLVED", "jobs.py:9")]
    [finding] = check_declared_scaffold_source(tmp_path)
    assert "PreauthorizedToolCallPolicy" in str(finding.hint)


@pytest.mark.parametrize(
    ("actor", "decision"),
    [
        # A person's own decision, relayed by the application.
        (
            "ResolutionActor(subject=user.id, source=ResolutionActorSource.HTTP_AUTH)",
            "ToolApprovalDecision.APPROVE",
        ),
        # A deadline that denies an unanswered approval.
        (
            'ResolutionActor(subject="timers", source=ResolutionActorSource.SYSTEM)',
            "ToolApprovalDecision.DENY",
        ),
        ('ResolutionActor(subject="timers")', "decision"),
    ],
)
def test_relayed_approvals_and_system_denials_are_not_reported(tmp_path, actor, decision):
    assert _check(tmp_path, _APPROVAL.format(actor=actor, decision=decision)) == []


def test_test_modules_are_not_scanned(tmp_path):
    source = "from cayu.budgets import BudgetLimit\nCAP = BudgetLimit.usd(5, allow_unpriced=True)\n"
    assert _check(tmp_path, source, name="tests/test_budget.py") == []


_TWO_PATHS = """
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
TIMERS = ResolutionActor(subject="timers", source=ResolutionActorSource.SYSTEM)
def _worker():
    return ResolutionActor(subject="worker", source=ResolutionActorSource.SYSTEM)
async def expire(app, ids):
    await app.resolve_tool_approval(
        ToolApprovalRequest(**ids, decision=ToolApprovalDecision.DENY, resolved_by=TIMERS)
    )
async def relay(app, ids, auth):
    actor = ResolutionActor(subject=auth.subject, source=ResolutionActorSource.HTTP_AUTH)
    await app.resolve_tool_approval(
        ToolApprovalRequest(**ids, decision=ToolApprovalDecision.APPROVE, resolved_by={actor})
    )
"""


def test_a_system_denial_beside_a_relayed_approval_is_not_reported(tmp_path):
    assert _check(tmp_path, _TWO_PATHS.format(actor="actor")) == []


@pytest.mark.parametrize(
    ("actor", "line"),
    [("TIMERS", 4), ("_worker()", 6)],
)
def test_the_actor_that_approves_is_followed_to_where_it_is_built(tmp_path, actor, line):
    assert _check(tmp_path, _TWO_PATHS.format(actor=actor)) == [
        ("APPROVAL_SELF_RESOLVED", f"jobs.py:{line}")
    ]


_RECURSIVE = """
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
{helpers}
async def settle(app, ids, event):
    await app.resolve_tool_approval(
        ToolApprovalRequest(**ids, decision=ToolApprovalDecision.APPROVE, resolved_by=first(event))
    )
"""
_SELF = """
def first(event):
    if event.parent is not None:
        return first(event.parent)
    return ResolutionActor(subject={subject})
"""
_MUTUAL = """
def first(event):
    if event.parent is not None:
        return second(event.parent)
    return ResolutionActor(subject={subject})
def second(event):
    return first(event)
"""


@pytest.mark.parametrize("helpers", [_SELF, _MUTUAL])
@pytest.mark.parametrize(("subject", "reported"), [("event.user_id", False), ('"jobs"', True)])
def test_recursive_actor_helpers_end_the_search(tmp_path, helpers, subject, reported):
    source = _RECURSIVE.format(helpers=helpers.format(subject=subject))
    expected = [("APPROVAL_SELF_RESOLVED", f"jobs.py:{_line(source, 'ResolutionActor(subject=')}")]
    assert _check(tmp_path, source) == (expected if reported else [])


def test_long_helper_chains_and_attribute_chains_do_not_exhaust_recursion(tmp_path):
    chain = "".join(f"def helper{n}():\n    return helper{n + 1}()\n" for n in range(1500))
    chain += 'def helper1500():\n    return ResolutionActor(subject="jobs")\n'
    chain += "def first(event):\n    return helper0()\n"
    chain += "DEEP = asyncio" + ".x" * 2000 + "\n"
    source = "import asyncio\n" + _RECURSIVE.format(helpers=chain)
    line = _line(source, 'ResolutionActor(subject="jobs")')
    assert _check(tmp_path, source) == [("APPROVAL_SELF_RESOLVED", f"jobs.py:{line}")]


def test_attribute_chain_above_parser_ceiling_reports_blocking_refusal(tmp_path):
    depth = 3000
    while True:
        try:
            ast.parse("DEEP = asyncio" + ".x" * depth + "\n")
        except RecursionError:
            break
        depth *= 2
    source = "import asyncio\nDEEP = asyncio" + ".x" * depth + "\n"
    path = tmp_path / "jobs.py"
    path.write_text(source, encoding="utf-8")
    diagnostics = check_declared_scaffold_source(tmp_path)
    assert len(diagnostics) == 1
    finding = diagnostics[0]
    assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert finding.path == "jobs.py"
    assert finding.severity.value == "error"
    assert finding.parameters == {"reason": "ast_too_deep", "error_type": "RecursionError"}
    assert "could not analyze jobs.py" in finding.message
    assert "(RecursionError)" in finding.message


def _line(source: str, text: str) -> int:
    return next(number for number, row in enumerate(source.splitlines(), 1) if text in row)


_IMPORT = "from cayu.approvals import ResolutionActor, ToolApprovalDecision, ToolApprovalRequest"
_RESOLVE = """await app.resolve_tool_approval(
    ToolApprovalRequest(
        **ids, decision=ToolApprovalDecision.APPROVE, resolved_by=ResolutionActor(subject="jobs")
    )
)"""


def _indent(text: str, depth: int) -> str:
    return "\n".join("    " * depth + row for row in text.splitlines())


_NESTED_IMPORTS = {
    "function": f"""
async def settle(app, ids):
{_indent(_IMPORT, 1)}
{_indent(_RESOLVE, 1)}
""",
    "method": f"""
class Approvals:
    async def settle(self, app, ids):
{_indent(_IMPORT, 2)}
{_indent(_RESOLVE, 2)}
""",
    "enclosing function": f"""
def make_settle():
{_indent(_IMPORT, 1)}
    async def settle(app, ids):
{_indent(_RESOLVE, 2)}
    return settle
""",
    "conditional in a function": f"""
async def settle(app, ids, approve):
    if approve:
{_indent(_IMPORT, 2)}
{_indent(_RESOLVE, 2)}
""",
    "conditional in the module": f"""
try:
{_indent(_IMPORT, 1)}
except ImportError:
    raise
async def settle(app, ids):
{_indent(_RESOLVE, 1)}
""",
    "module in a function": f"""
async def settle(app, ids):
    import cayu.approvals as approvals
{_indent(_RESOLVE.replace("Tool", "approvals.Tool").replace("Resolution", "approvals.Resolution"), 1)}
""",
}


@pytest.mark.parametrize("source", _NESTED_IMPORTS.values(), ids=_NESTED_IMPORTS.keys())
def test_approval_imports_inside_functions_are_read(tmp_path, source):
    line = _line(source, 'ResolutionActor(subject="jobs")')
    assert _check(tmp_path, source) == [("APPROVAL_SELF_RESOLVED", f"jobs.py:{line}")]


def test_an_actor_helper_with_its_own_import_is_followed(tmp_path):
    source = """
def worker():
    from cayu.approvals import ResolutionActor
    return ResolutionActor(subject="jobs")
async def settle(app, ids):
    from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
    await app.resolve_tool_approval(
        ToolApprovalRequest(**ids, decision=ToolApprovalDecision.APPROVE, resolved_by=worker())
    )
"""
    line = _line(source, 'ResolutionActor(subject="jobs")')
    assert _check(tmp_path, source) == [("APPROVAL_SELF_RESOLVED", f"jobs.py:{line}")]


_UNRELATED_IMPORTS = {
    "another package": f"""
async def settle(app, ids):
{_indent(_IMPORT.replace("cayu.approvals", "workflows.approvals"), 1)}
{_indent(_RESOLVE, 1)}
""",
    "a sibling function": f"""
def setup():
{_indent(_IMPORT, 1)}
async def settle(app, ids):
{_indent(_RESOLVE, 1)}
""",
    "a fallback import": f"""
async def settle(app, ids):
    try:
{_indent(_IMPORT, 2)}
    except ImportError:
{_indent(_IMPORT.replace("cayu.approvals", "workflows.approvals"), 2)}
{_indent(_RESOLVE, 1)}
""",
    "a fallback import hiding the module's": f"""
{_IMPORT}
async def settle(app, ids):
    try:
        from workflows.approvals import ResolutionActor
    except ImportError:
        from legacy.approvals import ResolutionActor
{_indent(_RESOLVE, 1)}
""",
}


@pytest.mark.parametrize("source", _UNRELATED_IMPORTS.values(), ids=_UNRELATED_IMPORTS.keys())
def test_approval_names_not_imported_from_cayu_in_scope_are_not_reported(tmp_path, source):
    assert _check(tmp_path, source) == []
