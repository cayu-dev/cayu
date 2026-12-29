"""Public authoring imports stay small; specialized APIs have explicit owners."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest

import cayu
from cayu._exports import EXPORTS

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ROOT_IMPORT_PATTERN = re.compile(r"from cayu import (\(([^)]*)\)|([^\n(]+))", re.DOTALL)
_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
_LINE_WS = r"[ \t]*(?:\n[ \t]*)?"
_REQ_WS = r"(?:[ \t]*\n[ \t]*|[ \t]+)"
_FENCED_CODE_BLOCK_PATTERN = re.compile(r"(?ms)^[ \t]*(`{3,})[^\n]*\n.*?^[ \t]*\1[ \t]*$")
_BACKTICK_IDENTIFIER = rf"(?<!`)`{_IDENTIFIER}`(?!`)"
_GUIDE_FROM_IMPORT_PATTERN = re.compile(
    rf"({_BACKTICK_IDENTIFIER}"
    rf"(?:(?:{_LINE_WS},{_LINE_WS}(?:and|or){_REQ_WS}"
    rf"|{_LINE_WS},{_LINE_WS}"
    rf"|{_REQ_WS}(?:and|or){_REQ_WS}){_BACKTICK_IDENTIFIER})*)"
    rf"{_REQ_WS}from{_REQ_WS}(?<!`)`(cayu(?:\.{_IDENTIFIER})*)`(?!`)"
)
_BACKTICK_IDENTIFIER_CAPTURE = re.compile(rf"`({_IDENTIFIER})`")
_COMMON_NAMES = {
    "Agent",
    "AgentSpec",
    "CayuApp",
    "CayuConfig",
    "Event",
    "EventType",
    "Message",
    "ResumeRequest",
    "RunOutcome",
    "RunRequest",
    "SessionStatus",
    "StructuredOutputResult",
    "Tool",
    "ToolContext",
    "ToolEffect",
    "ToolResult",
    "ToolSpec",
    "run_to_completion",
    "send_turn",
    "TurnRequest",
}


def test_required_names_are_importable_from_top_level() -> None:
    assert set(EXPORTS) == _COMMON_NAMES | {"__version__"}
    for name, (module, symbol) in EXPORTS.items():
        assert getattr(cayu, name) is getattr(importlib.import_module(module), symbol)


def test_required_names_are_declared_in_dunder_all() -> None:
    assert set(cayu.__all__) == _COMMON_NAMES | {"__version__"}


@pytest.mark.parametrize("package_name", ["cayu", "cayu.runtime"])
def test_removed_imports_have_public_replacements(package_name: str) -> None:
    replacements = json.loads((_REPO_ROOT / "docs/public-api-imports.json").read_text())
    package = importlib.import_module(package_name)
    manifest = importlib.import_module(package_name + "._exports")
    relevant = {
        old: new for old, new in replacements.items() if old.rsplit(".", 1)[0] == package_name
    }
    assert relevant
    for old, new in relevant.items():
        old_name = old.rsplit(".", 1)[1]
        module, symbol = new.rsplit(".", 1)
        assert all(not part.startswith("_") for part in module.split("."))
        assert old_name not in manifest.EXPORTS
        assert old_name not in package.__all__
        with pytest.raises(ImportError, match=re.escape(new.rsplit(".", 1)[0])):
            getattr(package, old_name)
        owner = importlib.import_module(module)
        assert getattr(owner, symbol) is not None, new


def test_runtime_exports_belong_to_runtime() -> None:
    from cayu.runtime._exports import EXPORTS as runtime_exports

    assert runtime_exports
    assert all(module.startswith("cayu.runtime.") for module, _ in runtime_exports.values())


def test_application_store_selection_is_public_from_storage() -> None:
    from cayu import storage
    from cayu.storage import application, targets

    assert storage.ApplicationStores is application.ApplicationStores
    assert storage.open_application_stores is application.open_application_stores
    assert storage.configured_database_url is targets.configured_database_url
    for name in ("ApplicationStores", "open_application_stores", "configured_database_url"):
        assert name in storage.__all__


def test_durable_json_encoding_is_public_from_storage() -> None:
    from cayu import memory, storage

    assert "canonical_durable_json_bytes" in storage.__all__
    assert storage.canonical_durable_json_bytes is memory.canonical_durable_json_bytes
    # A number that JSONB stores under another spelling encodes the same way.
    assert storage.canonical_durable_json_bytes(
        {"b": 1e18, "a": [1.0, "x"]}, "value"
    ) == storage.canonical_durable_json_bytes({"a": [1, "x"], "b": 10**18}, "value")


def test_agent_readers_and_health_are_public_from_storage() -> None:
    from cayu import storage
    from cayu.storage import agent_health_summary, agent_readers

    for name in ("AgentReaders", "AgentStatusReader", "AgentReadError", "open_cloud_agent_readers"):
        assert getattr(storage, name) is getattr(agent_readers, name)
        assert name in storage.__all__
    for name in ("AgentHealth", "TaskTypeHealth", "agent_health"):
        assert getattr(storage, name) is getattr(agent_health_summary, name)
        assert name in storage.__all__
    assert callable(storage.agent_health)


def test_verified_task_worker_exports_share_the_canonical_owner() -> None:
    from cayu import verification
    from cayu.verification import verified_task_worker

    for name in (
        "VerifiedTaskHandler",
        "VerifiedTaskHandlerReport",
        "VerifiedTaskPreparationContext",
        "VerifiedTaskProposalContext",
        "VerifiedTaskWorker",
        "VerifiedTaskWorkerDraining",
    ):
        assert getattr(verification, name) is getattr(verified_task_worker, name)
        assert name in verification.__all__


def test_process_supervisor_and_event_loop_lag_are_public_parts() -> None:
    from cayu import observability, runtime
    from cayu.observability import event_loop_lag
    from cayu.runtime import _process_workers

    for name in (
        "ProcessWorkerCommand",
        "ProcessWorkerOutcome",
        "process_worker_environment",
        "supervise_process_workers",
        "supervisor_watchdog",
        "watch_supervisor",
    ):
        assert getattr(runtime, name) is getattr(_process_workers, name)
        assert name in runtime.__all__
    for name in ("EventLoopLagMonitor", "EventLoopLagSnapshot"):
        assert getattr(observability, name) is getattr(event_loop_lag, name)
        assert name in observability.__all__


def test_session_message_lifecycle_types_have_matching_public_exports() -> None:
    from cayu.sessions import messaging

    for name in (
        "SessionMessageAccessContext",
        "SessionMessageAccessDenied",
        "SessionMessageAccessPolicy",
        "SessionMessageActionRequest",
        "SessionMessageActionResult",
        "SessionMessageConditions",
        "SessionMessageConflict",
        "SessionMessageCursor",
        "SessionMessageInspection",
        "SessionMessageInspectionRecord",
        "SessionMessageQuery",
        "SessionMessageQueueStatus",
        "SessionMessageSource",
        "SessionMessageTarget",
    ):
        assert getattr(messaging, name).__module__ == "cayu.sessions.messaging"


def test_readme_recovery_snippet_imports_and_constructs() -> None:
    # The exact snippet printed in README.md (worker crash-recovery). It must run
    # verbatim as documented.
    from cayu.sessions.records import SessionStatus
    from cayu.sessions.recovery import IncompleteSessionsRecoveryRequest

    request = IncompleteSessionsRecoveryRequest(statuses={SessionStatus.INTERRUPTING})
    assert SessionStatus.INTERRUPTING in request.statuses


def test_every_documented_root_import_is_exported() -> None:
    # Explicit imports include optional-extra names that are intentionally absent
    # from __all__. Audit the complete declarations, then exercise lazy resolution
    # with the dev dependencies installed.
    documented: dict[str, Path] = {}
    paths = [_REPO_ROOT / "README.md"]
    for root in ("docs", "examples"):
        paths.extend(sorted((_REPO_ROOT / root).rglob("*")))
    paths.extend(sorted((_REPO_ROOT / "src" / "cayu" / "guides").glob("*.md")))
    for path in paths:
        if not path.is_file() or path.suffix not in {".md", ".py"}:
            continue
        source = path.read_text(errors="ignore")
        if path == _REPO_ROOT / "docs" / "release-notes.md":
            # Published notes describe their release's API and must stay intact.
            # Continue auditing any examples in the unreleased section.
            source = re.split(r"(?m)^## v\d+\.\d+\.\d+\b", source, maxsplit=1)[0]
        for match in _ROOT_IMPORT_PATTERN.finditer(source):
            blob = match.group(2) or match.group(3) or ""
            for name in blob.split(","):
                name = name.split("#")[0].strip()
                if name.isidentifier():
                    documented.setdefault(name, path)

    assert documented, "doc scan found no root imports — the scanner is broken"
    exported = set(EXPORTS)
    missing = {
        name: str(path.relative_to(_REPO_ROOT))
        for name, path in sorted(documented.items())
        if name not in exported
    }
    assert not missing, f"documented but not declared as a cayu export: {missing}"
    for name in documented:
        module_name, symbol = EXPORTS[name]
        assert name in dir(cayu), f"cayu.{name} is not discoverable"
        assert getattr(cayu, name) is getattr(importlib.import_module(module_name), symbol), name


def _extract_guide_from_imports(text: str) -> list[tuple[str, str]]:
    prose = _FENCED_CODE_BLOCK_PATTERN.sub("", text)
    found: list[tuple[str, str]] = []
    for match in _GUIDE_FROM_IMPORT_PATTERN.finditer(prose):
        module_name = match.group(2)
        for name in _BACKTICK_IDENTIFIER_CAPTURE.findall(match.group(1)):
            found.append((module_name, name))
    return found


def _missing_module_exports(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    missing: list[tuple[str, str]] = []
    for module_name, name in dict.fromkeys(items):
        try:
            module = importlib.import_module(module_name)
            getattr(module, name)
        except (AttributeError, ImportError):
            missing.append((module_name, name))
    return missing


def test_every_documented_guide_module_import_is_exported() -> None:
    documented: dict[tuple[str, str], Path] = {}
    for path in sorted((_REPO_ROOT / "src" / "cayu" / "guides").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for item in _extract_guide_from_imports(text):
            documented.setdefault(item, path)

    assert documented, (
        "guide scan found no `name` from `cayu.module` phrases — the scanner is broken"
    )
    missing = {
        f"{module_name}.{name}": str(documented[(module_name, name)].relative_to(_REPO_ROOT))
        for module_name, name in _missing_module_exports(sorted(documented))
    }
    assert not missing, f"documented in guide with `from` but not importable: {missing}"


def test_guide_module_import_scanner_checks_from_lists_and_ignores_in() -> None:
    sample = (
        "Use `a`, `b` and `c` from `cayu.runtime`,\n"
        "`d`, `e`, and `f`\nfrom `cayu.tools`,\n"
        "`g` or `h` from\n  `cayu.storage`,\n"
        "and `slack_post_message` in `cayu.connectors.slack`.\n"
        "```markdown\n"
        "`not_an_export` from `cayu.runtime`\n"
        "```\n"
    )
    assert _extract_guide_from_imports(sample) == [
        ("cayu.runtime", "a"),
        ("cayu.runtime", "b"),
        ("cayu.runtime", "c"),
        ("cayu.tools", "d"),
        ("cayu.tools", "e"),
        ("cayu.tools", "f"),
        ("cayu.storage", "g"),
        ("cayu.storage", "h"),
    ]
    for old_sentence, expected in (
        (
            "`slack_post_message` from `cayu.connectors.slack` carries one.",
            ("cayu.connectors.slack", "slack_post_message"),
        ),
        (
            "`email_send` from `cayu.connectors.email` carries one too.",
            ("cayu.connectors.email", "email_send"),
        ),
        (
            "`github_comment` from `cayu.connectors.github` carries one too.",
            ("cayu.connectors.github", "github_comment"),
        ),
        (
            "`snowflake_execute` from `cayu.connectors.snowflake` appends a marker naming",
            ("cayu.connectors.snowflake", "snowflake_execute"),
        ),
    ):
        assert _missing_module_exports(_extract_guide_from_imports(old_sentence)) == [expected]
