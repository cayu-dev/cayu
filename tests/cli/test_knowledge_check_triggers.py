"""`cayu check` warns about a registered knowledge check the project never starts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cayu.applications import CayuApp
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.cli import _knowledge_check_triggers as triggers
from cayu.cli import main
from cayu.knowledge.agent_checks import agent_knowledge_check
from cayu.knowledge.checks import KnowledgeCheck, KnowledgeChecks, valid_until_check
from cayu.runtime.checks import DiagnosticSeverity

_PYPROJECT = '[tool.cayu]\nfactory = "app:build_app"\n'


async def _run(subject: Any) -> Any:
    raise AssertionError("cayu check runs no knowledge check")


def _plain() -> KnowledgeCheck:
    return KnowledgeCheck(id="price-rows", reasons=frozenset({"price_changed"}), run=_run)


def _agent(**options: Any) -> KnowledgeCheck:
    return agent_knowledge_check(
        id="file-notes",
        reason="file_changed",
        app=CayuApp(enable_logging=False),
        agent_name="rechecker",
        budget="knowledge-rechecks",
        timeout_seconds=30,
        # A cap reserves each step's most; no run starts here, so any amount will do.
        cap=BudgetLimit.usd(
            1, reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=100)
        ),
        **options,
    )


def _codes(root: Path, checks: KnowledgeChecks) -> list[str]:
    app: Any = SimpleNamespace(knowledge_checks=checks)
    findings = triggers.knowledge_check_trigger_findings(root, app)
    assert all(item.code == "KNOWLEDGE_CHECK_NO_TRIGGER" for item in findings)
    assert all(item.severity is DiagnosticSeverity.WARNING for item in findings)
    return [str(item.parameters["check_id"]) for item in findings]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text(_PYPROJECT, encoding="utf-8")
    (tmp_path / "app.py").write_text("def build_app():\n    ...\n", encoding="utf-8")
    return tmp_path


def _write(root: Path, path: str, text: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def test_a_check_with_no_trigger_is_named_with_the_ways_to_give_it_one(root: Path) -> None:
    assert _codes(root, KnowledgeChecks([_agent(), valid_until_check(), _plain()])) == [
        "file-notes"
    ]
    app: Any = SimpleNamespace(knowledge_checks=KnowledgeChecks([_agent()]))
    (finding,) = triggers.knowledge_check_trigger_findings(root, app)
    hint = finding.hint or ""
    for way in ("at_use=", "knowledge_check_producer", "recheck_knowledge_on_change"):
        assert way in hint


def test_a_registry_off_at_use_leaves_every_check_without_one(root: Path) -> None:
    checks = KnowledgeChecks([_plain(), _agent(at_use="budget")], at_use=False)
    assert _codes(root, checks) == ["price-rows", "file-notes"]


def test_checks_that_run_at_use_need_no_other_trigger(root: Path) -> None:
    assert _codes(root, KnowledgeChecks([_plain(), _agent(at_use="budget")])) == []
    assert _codes(root, KnowledgeChecks()) == []


@pytest.mark.parametrize(
    ("path", "text"),
    [
        (
            "operations/workers.py",
            "from cayu.knowledge.checks import knowledge_check_producer as producer\n",
        ),
        (
            "hooks/push.py",
            "import cayu.knowledge.on_change as c\nc.recheck_knowledge_on_change()\n",
        ),
        ("data/jobs.py", "from cayu.knowledge.checks import knowledge_check_producer\n"),
        ("jobs/lookup.py", "run = getattr(module, 'knowledge_check_producer')\n"),
        ("jobs/cli.py", 'subprocess.run(["cayu", "knowledge", "changed", kind, name])\n'),
        (".github/workflows/changed.yml", "run: cayu knowledge changed file a.md\n"),
        ("web/src/upload.ts", 'await post("/api/knowledge/changed", body)\n'),
        ("web/src/agent/upload.tsx", 'await post("/api/knowledge/changed", body)\n'),
        ("jobs/shell.py", 'os.system("cayu --json knowledge changed file a.md")\n'),
        ("scripts/sync.sh", "cayu \\\n  knowledge changed file a.md\n"),
        # Can't be read for calls, so nothing is claimed.
        ("jobs/broken.py", "def knowledge_check_producer(:\n"),
    ],
)
def test_source_that_starts_checks_or_cannot_be_read_gives_no_warning(
    root: Path, path: str, text: str
) -> None:
    _write(root, path, text)
    assert _codes(root, KnowledgeChecks([_agent()])) == []


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("tests/test_checks.py", "from cayu.knowledge.checks import knowledge_check_producer\n"),
        (".venv/lib/pkg.py", "from cayu.knowledge.checks import knowledge_check_producer\n"),
        ("notes.py", "# TODO: run knowledge_check_producer in a worker\n"),
        ("todo.py", "# TODO: run cayu knowledge changed on upload\n"),
        ("doc.py", '"""Run `cayu knowledge changed` by hand."""\n'),
        ("log.py", 'logger.info("knowledge changed")\n'),
        ("scripts/todo.sh", "# cayu knowledge changed file a.md\n"),
        ("web/src/todo.ts", "// post to /api/knowledge/changed\n"),
    ],
)
def test_tests_packages_and_comments_start_nothing(root: Path, path: str, text: str) -> None:
    _write(root, path, text)
    assert _codes(root, KnowledgeChecks([_agent()])) == ["file-notes"]


def test_a_worker_in_another_package_gives_no_warning(root: Path) -> None:
    _write(root, "operations/workers.py", "async def run(app, stop):\n    ...\n")
    workers = '[tool.cayu.workers]\nnotes = "{}:run"\n'
    _write(root, "pyproject.toml", _PYPROJECT + workers.format("operations.workers"))
    assert _codes(root, KnowledgeChecks([_agent()])) == ["file-notes"]
    _write(root, "pyproject.toml", _PYPROJECT + workers.format("shared_workers.knowledge"))
    assert _codes(root, KnowledgeChecks([_agent()])) == []


@pytest.mark.parametrize(
    "source",
    [
        "from shared_workers.knowledge import run\n",
        "from shared_workers.knowledge import start as _start\nrun = _start\n",
        "run = functools.partial(start, every=60)\n",
    ],
)
def test_a_worker_the_project_only_hands_on_gives_no_warning(root: Path, source: str) -> None:
    _write(root, "operations/workers.py", source)
    _write(
        root,
        "pyproject.toml",
        _PYPROJECT + '[tool.cayu.workers]\nnotes = "operations.workers:run"\n',
    )
    assert _codes(root, KnowledgeChecks([_agent()])) == []


def test_the_hint_gives_every_step_to_run_at_use(root: Path) -> None:
    def hint(checks: KnowledgeChecks) -> str:
        app: Any = SimpleNamespace(knowledge_checks=checks)
        (finding,) = triggers.knowledge_check_trigger_findings(root, app)
        return finding.hint or ""

    both = hint(KnowledgeChecks([_agent()], at_use=False))
    assert "drop at_use=False" in both and 'at_use="budget"' in both
    assert 'at_use="budget"' not in hint(KnowledgeChecks([_plain()], at_use=False))
    assert "drop at_use=False" not in hint(KnowledgeChecks([_agent()]))


def test_more_source_than_is_read_gives_no_warning(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(triggers, "_MAX_SCANNED_FILES", 1)
    assert _codes(root, KnowledgeChecks([_agent()])) == []


def test_cayu_check_reports_it_as_a_warning(
    root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        root,
        "app.py",
        "from cayu.applications import CayuApp\n"
        "from cayu.knowledge.checks import KnowledgeChecks, valid_until_check\n\n\n"
        "def build_app():\n"
        "    checks = KnowledgeChecks([valid_until_check()], at_use=False)\n"
        "    return CayuApp(knowledge_checks=checks, enable_logging=False)\n",
    )
    monkeypatch.chdir(root)
    main(["check", "--json"])
    report = json.loads(capsys.readouterr().out)
    (finding,) = [
        item for item in report["diagnostics"] if item["code"] == "KNOWLEDGE_CHECK_NO_TRIGGER"
    ]
    assert finding["severity"] == "warning"
    assert finding["parameters"] == {"check_id": "cayu.valid-until"}
    main(["check", "--json", "--tag", "security"])
    report = json.loads(capsys.readouterr().out)
    assert "KNOWLEDGE_CHECK_NO_TRIGGER" not in {item["code"] for item in report["diagnostics"]}


def test_the_guide_sections_the_warning_points_to_exist(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for topic in ("diagnostics#knowledge-check-no-trigger", "knowledge-upkeep#when-checks-run"):
        assert main(["guide", topic]) == 0
        assert "recheck_knowledge_on_change" in capsys.readouterr().out
