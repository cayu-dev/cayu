"""Read-only diagnostics for projects declaring the Cayu scaffold convention."""

from __future__ import annotations

import ast
import builtins
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, cast

from cayu._import_migration import import_replacement, removed_module, replacement_import
from cayu.cli._durable_authoring_checks import durable_authoring_diagnostics
from cayu.cli._import_helper_calls import (
    MAX_HELPER_DEPTH,
    HelperCallProver,
    HelperObstacle,
)
from cayu.cli._python_source import (
    source_recursion_hint,
    source_recursion_message,
)
from cayu.cli._release_check import (
    installed_release,
    project_requires_newer_cayu,
    project_update_hint,
)
from cayu.cli._scaffold_test_tools import extra_only_dev_requirements
from cayu.cli._task_retry_checks import task_retry_policy_diagnostics
from cayu.cli.scaffold_convention import local_database_path
from cayu.cli.scaffold_plan import (
    REMEMBERED_APPROVALS,
    REMOVED_PRESET_STEP,
    UNKNOWN_NAME_CODES,
    ApplicationPlan,
    ScaffoldPlanError,
    capability_spec,
    declared_plan,
    newer_cayu_may_own,
    newer_cayu_may_read,
    normalize_extension_declarations,
    removed_capability_files,
)
from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic
from cayu.runtime.manifest import AppManifest

_VERIFY = "cayu check --fail-on warning --json"
_DOCS = "cayu guide applications#convention"
_MAX_DECLARATION_MODULES = 1024
# How many blocking findings SCAFFOLD_APPLICATION_NOT_IMPORTED names in its message.
_NAMED_BLOCKING_FINDINGS = 3
_LEGACY_DATABASE_CHOICES = ("sqlite", "postgres")


class _DeclarationGraphLimit(Exception):
    pass


_IMPORT_SAFETY_TAGS = ("authoring", "configuration", "deploy", "providers", "security")
_INERT_GENERATED_COLLECTION_NAMES = frozenset({"_SYSTEM_PROMPT_PARTS", "_WORKFLOW_TOOL_NAMES"})
_COMPLETE_REQUIRED_PATHS = (
    "AGENTS.md",
    "CLAUDE.md",
    "README.md",
    "app.py",
    "run.py",
    "configuration/__init__.py",
    "configuration/settings.py",
    "configuration/providers.py",
    "configuration/storage.py",
    "configuration/runtime.py",
    "agents/__init__.py",
    "agents/agent.py",
    "agents/registration.py",
    "prompts/__init__.py",
    "prompts/agent.py",
    "tools/__init__.py",
    "tools/registration.py",
    "policies/__init__.py",
    "policies/tools.py",
    "policies/context.py",
    "policies/execution.py",
    "policies/egress.py",
    "policies/budgets.py",
    "policies/retries.py",
    "environments/__init__.py",
    "environments/registration.py",
    "environments/local.py",
    "workflows/__init__.py",
    "operations/__init__.py",
    "operations/tasks.py",
    "operations/workers.py",
    "operations/watchers.py",
    "operations/approvals.py",
    "operations/completion.py",
    "operations/recovery.py",
    "knowledge/__init__.py",
    "knowledge/retrieval.py",
    "knowledge/curation.py",
    "knowledge/maintenance.py",
    "knowledge/seeds",
    "memory/__init__.py",
    "memory/context.py",
    "memory/recall.py",
    "domain/__init__.py",
    "integrations/__init__.py",
    "integrations/mcp.py",
    "evals/__init__.py",
    "evals/agent.py",
    "observability/__init__.py",
    "observability/events.py",
    "observability/tracing.py",
    "tests/test_application.py",
    "tests/test_agent.py",
    "tests/test_architecture.py",
)
# Not `data/`: it holds local runtime state, is git-ignored, and is created when first
# written, so a fresh checkout such as a CI job doesn't have it.
_REQUIRED_DIRECTORY_PATHS = frozenset({"knowledge/seeds"})
_APPLICATION_SOURCE_DIRECTORIES = (
    "configuration",
    "agents",
    "prompts",
    "tools",
    "policies",
    "environments",
    "workflows",
    "operations",
    "knowledge",
    "memory",
    "domain",
    "integrations",
    "evals",
    "observability",
)


def check_declared_scaffold_source(
    root: Path,
    *,
    entry_targets: tuple[str, ...] = (),
    tags: frozenset[str] = frozenset(),
    deploy_only: bool = False,
) -> tuple[ProjectDiagnostic, ...]:
    """Check declared source structure without importing project code.

    *entry_targets* are the ``module:attribute`` targets the caller will load
    after this check, such as an explicit ``cayu check module:build_app``. The
    ``[tool.cayu]`` factory targets are always scanned; these are scanned too.
    """

    with _source_roots_scan_scope():
        diagnostics, _ = _source_diagnostics(root, entry_targets)
        too_deep = set(_too_deep_paths(diagnostics))
        all_modules = _application_module_paths(root, entry_targets)
        retry_findings = task_retry_policy_diagnostics(
            root,
            tuple(
                path for path in all_modules if path.relative_to(root).as_posix() not in too_deep
            ),
        )
        too_deep.update(_too_deep_paths(retry_findings))
        durable_findings = durable_authoring_diagnostics(
            root,
            tuple(
                path for path in all_modules if path.relative_to(root).as_posix() not in too_deep
            ),
        )
        diagnostics = (*diagnostics, *retry_findings, *durable_findings)
        return _filter(diagnostics, tags=tags, deploy_only=deploy_only)


def filter_findings(
    diagnostics: tuple[ProjectDiagnostic, ...],
    *,
    tags: frozenset[str] = frozenset(),
    deploy_only: bool = False,
) -> tuple[ProjectDiagnostic, ...]:
    """Select the findings a ``--tag``/``--deploy`` report shows."""

    return _filter(diagnostics, tags=tags, deploy_only=deploy_only)


# The recorded preset is not one this Cayu has. It fails `cayu check`, but the
# application is read, described and checked as it is.
UNKNOWN_PRESET_CODE = "SCAFFOLD_PRESET_UNKNOWN"

# Findings that mean importing the application could run unproven code: an
# import-safety failure, or a contract so invalid that the import-safety proof
# never ran. Every other source finding still lets `cayu check` load the app.
IMPORT_BLOCKING_CODES = frozenset(
    {
        "SCAFFOLD_CONTRACT_INVALID",
        "SCAFFOLD_CONTRACT_NEWER_CAYU",
        "SCAFFOLD_CONVENTION_UNSUPPORTED",
        "SCAFFOLD_IMPORT_SIDE_EFFECT",
        "SCAFFOLD_MODULE_SOURCE_INVALID",
        "SCAFFOLD_IMPORT_REMOVED",
    }
)


def import_blocking_findings(
    diagnostics: tuple[ProjectDiagnostic, ...],
) -> tuple[ProjectDiagnostic, ...]:
    """Return error findings that make importing the application unsafe."""

    return tuple(
        item
        for item in diagnostics
        if item.code in IMPORT_BLOCKING_CODES and item.severity is DiagnosticSeverity.ERROR
    )


def application_not_imported_diagnostic(
    blocking: tuple[ProjectDiagnostic, ...], *, outside_selection: int = 0
) -> ProjectDiagnostic:
    """Explain which checks did not run because the app was not imported, and why.

    *blocking* holds the findings that stopped the import; the message names
    them so a single finding cannot hide that every application check was
    skipped. *outside_selection* counts blocking findings outside the requested
    tags or ``--deploy``; the report lists them anyway, because they stopped
    the check.
    """

    count = len(blocking)
    locations = [f"{item.code} at {item.path}" for item in blocking]
    named = "; ".join(locations[:_NAMED_BLOCKING_FINDINGS])
    if count > _NAMED_BLOCKING_FINDINGS:
        named += f"; and {count - _NAMED_BLOCKING_FINDINGS} more"
    listed = (
        "every source finding is listed."
        if not outside_selection
        else (
            f"{outside_selection} of the blocking findings "
            f"{'is' if outside_selection == 1 else 'are'} outside the requested tags and "
            f"{'is' if outside_selection == 1 else 'are'} listed anyway, because "
            f"{'it' if outside_selection == 1 else 'they'} stopped the check."
        )
    )
    return _diagnostic(
        code="SCAFFOLD_APPLICATION_NOT_IMPORTED",
        path="app.py",
        message=(
            f"Cayu did not import the application because {count} "
            f"{'finding leaves' if count == 1 else 'findings leave'} importing it "
            f"unproven safe ({named}). "
            "Checks that need the loaded application (agents, tools, policies, "
            f"providers, capabilities) did not run; {listed}"
        ),
        hint=(
            "Fix the import-safety or scaffold-contract findings, then rerun "
            "`cayu check` to run the remaining checks."
        ),
        parameters={
            "blocking_findings": count,
            "blocking_findings_outside_selection": outside_selection,
            "blocking_locations": locations,
        },
        severity=DiagnosticSeverity.INFO,
    )


def application_load_failed_diagnostic(error: BaseException) -> ProjectDiagnostic:
    """Report an application that failed to load next to the source findings."""

    return _diagnostic(
        code="SCAFFOLD_APPLICATION_LOAD_FAILED",
        path="app.py",
        message=(
            f"The application factory failed ({type(error).__name__}), so checks that "
            "need the loaded application did not run."
        ),
        hint="Fix the source findings listed with this one; they often cause the failure.",
        parameters={"error_type": type(error).__name__},
        severity=DiagnosticSeverity.ERROR,
    )


def check_declared_scaffold(
    root: Path,
    manifest: AppManifest,
    *,
    entry_targets: tuple[str, ...] = (),
    tags: frozenset[str] = frozenset(),
    deploy_only: bool = False,
) -> tuple[ProjectDiagnostic, ...]:
    """Return convention findings, or nothing for a freeform project.

    *entry_targets* has the same meaning as in ``check_declared_scaffold_source``.
    """

    with _source_roots_scan_scope():
        source_diagnostics, declared = _source_diagnostics(root, entry_targets)
        diagnostics = list(source_diagnostics)
        too_deep = set(_too_deep_paths(source_diagnostics))
        all_modules = _application_module_paths(root, entry_targets)
        retry_findings = task_retry_policy_diagnostics(
            root,
            tuple(
                path for path in all_modules if path.relative_to(root).as_posix() not in too_deep
            ),
        )
        too_deep.update(_too_deep_paths(retry_findings))
        durable_findings = durable_authoring_diagnostics(
            root,
            tuple(
                path for path in all_modules if path.relative_to(root).as_posix() not in too_deep
            ),
        )
        diagnostics.extend(retry_findings)
        diagnostics.extend(durable_findings)
        if declared:
            diagnostics.extend(_check_registration_provenance(manifest))
            diagnostics.extend(
                item
                for item in check_scaffold_capabilities(root, manifest)
                # The source findings already hold it.
                if item.code != UNKNOWN_PRESET_CODE
            )
        return _filter(tuple(diagnostics), tags=tags, deploy_only=deploy_only)


def check_scaffold_capabilities(
    root: Path,
    manifest: AppManifest,
) -> tuple[ProjectDiagnostic, ...]:
    """Compare declared capabilities with the constructed, read-only graph.

    This is structural evidence, not authorization or live verification. Freeform
    projects have no scaffold contract to compare. Only a normalized plan can
    supply expected capability evidence.
    """

    try:
        document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return ()
    contract = _scaffold_contract(document)
    if contract is None or contract.get("convention") != 1:
        return ()
    try:
        plan = _normalized_declared_plan(contract)
        runtime_only = _runtime_only_capabilities(contract, plan)
    except ScaffoldPlanError as exc:
        return (_invalid_scaffold_contract(exc, root, document),)
    declared_extensions = frozenset(cast("list[str]", contract.get("extensions", [])))
    selected = frozenset(plan.capabilities)
    diagnostics: list[ProjectDiagnostic] = []

    def compare(
        capability: str,
        surface: str,
        observed: bool,
        *,
        model_facing: bool = False,
        missing_tools: tuple[str, ...] = (),
        present_tools: tuple[str, ...] = (),
        family_size: int = 0,
    ) -> None:
        expected = capability in selected
        if observed == expected:
            return
        # A runtime-only capability may leave its model-facing part out, or keep it.
        if model_facing and capability in runtime_only:
            return
        message, hint = _capability_drift_detail(
            contract=contract,
            plan=plan,
            declared_extensions=declared_extensions,
            capability=capability,
            surface=surface,
            expected=expected,
            model_facing=model_facing,
            missing_tools=missing_tools,
            present_tools=present_tools,
            family_size=family_size,
        )
        diagnostics.append(
            _diagnostic(
                code="SCAFFOLD_CAPABILITY_DRIFT",
                path=surface,
                message=message,
                hint=hint,
                parameters={"capability": capability, "expected": expected, "observed": observed},
                severity=DiagnosticSeverity.ERROR,
            )
        )

    compare("tasks", "stores.task", manifest.stores.task is not None)
    compare("knowledge", "stores.knowledge", manifest.stores.knowledge is not None)
    compare(
        "artifacts",
        "environments.artifact_store",
        any(env.artifact_store is not None for env in manifest.environments),
    )
    if "knowledge" not in selected and any(
        env.knowledge_store is not None for env in manifest.environments
    ):
        compare("knowledge", "environments.knowledge_store", True)
    compare(
        "memory",
        "agents.context_policy",
        any(agent.context_policy == "AutomaticRecallContextPolicy" for agent in manifest.agents),
        model_facing=True,
    )
    # Every project builds the OTLP sink when OTEL_EXPORTER_OTLP_ENDPOINT is set
    # (configuration/runtime.py): deployment configuration, not the capability.
    compare(
        "observability",
        "runtime.event_sinks",
        any(sink != "OpenTelemetryEventSink" for sink in manifest.runtime.event_sinks),
    )
    families = {
        "knowledge": {"list_knowledge", "search_knowledge", "read_knowledge", "remember_knowledge"},
        "artifacts": {"list_artifacts"},
        "delegation": {"subagent", "subagent_result"},
        "human-input": {"ask_user"},
    }
    inventories = [{tool.name for tool in agent.tools} for agent in manifest.agents]
    for capability, names in families.items():
        # A selected family must be usable by one agent; unrelated sibling
        # registrations cannot collectively satisfy its construction contract.
        if capability in selected:
            observed = any(names <= inventory for inventory in inventories)
            missing = (
                ()
                if observed
                else tuple(
                    min(
                        (sorted(names - inventory) for inventory in inventories),
                        key=lambda items: (len(items), items),
                        default=sorted(names),
                    )
                )
            )
            compare(
                capability,
                "agents.tools." + capability,
                observed,
                model_facing=True,
                missing_tools=missing,
                family_size=len(names),
            )
        else:
            present = tuple(
                sorted({tool for inventory in inventories for tool in (names & inventory)})
            )
            compare(
                capability,
                "agents.tools." + capability,
                bool(present),
                model_facing=True,
                present_tools=present,
                family_size=len(names),
            )
    return tuple(diagnostics)


_CAPABILITY_SURFACES: dict[str, tuple[str, str]] = {
    "stores.task": ("the task store", "the task store"),
    "stores.knowledge": ("the knowledge store", "the knowledge store"),
    "environments.artifact_store": (
        "an environment artifact store",
        "an artifact store on an environment",
    ),
    "environments.knowledge_store": (
        "an environment knowledge store",
        "a knowledge store on an environment",
    ),
    "runtime.event_sinks": (
        "a runtime event sink",
        "a non-OTLP runtime event sink",
    ),
}


def _can_remove_capability(
    contract: Mapping[str, object],
    capability: str,
    *,
    plan_field: Literal["capabilities", "extensions"],
) -> bool:
    """Whether removing *capability* alone from *plan_field* leaves a valid scaffold contract."""

    items = contract.get(plan_field, [])
    if not isinstance(items, list) or capability not in items:
        return False
    updated = dict(contract)
    updated[plan_field] = [item for item in items if item != capability]
    try:
        updated_plan = _normalized_declared_plan(updated)
        _runtime_only_capabilities(updated, updated_plan)
    except ScaffoldPlanError:
        return False
    return True


def _capabilities_to_add(
    contract: Mapping[str, object],
    plan: ApplicationPlan,
    capability: str,
) -> tuple[str, ...] | None:
    """Return sorted capabilities (including implied dependencies) that can be added to the plan."""

    needed: set[str] = set()
    pending = [capability]
    while pending:
        current = pending.pop()
        if current in plan.capabilities or current in needed:
            continue
        needed.add(current)
        pending.extend(capability_spec(current).implied)
    to_add = tuple(sorted(needed))
    declared_caps = contract.get("capabilities")
    if not to_add or not isinstance(declared_caps, list):
        return None
    updated = dict(contract)
    updated["capabilities"] = sorted({*cast("list[str]", declared_caps), *to_add})
    try:
        _normalized_declared_plan(updated)
    except ScaffoldPlanError:
        return None
    return to_add


def _join_quoted(items: tuple[str, ...]) -> str:
    quoted = [f'"{item}"' for item in items]
    if len(quoted) == 1:
        return quoted[0]
    if len(quoted) == 2:
        return f"{quoted[0]} and {quoted[1]}"
    return ", ".join(quoted[:-1]) + f", and {quoted[-1]}"


def _capability_drift_detail(
    *,
    contract: Mapping[str, object],
    plan: ApplicationPlan,
    declared_extensions: frozenset[str],
    capability: str,
    surface: str,
    expected: bool,
    model_facing: bool,
    missing_tools: tuple[str, ...],
    present_tools: tuple[str, ...],
    family_size: int,
) -> tuple[str, str]:
    if expected:
        if model_facing:
            if surface == "agents.context_policy":
                return (
                    f"No agent uses AutomaticRecallContextPolicy for the declared "
                    f"{capability} capability.",
                    (
                        f"If only the application uses {capability}, add it to `runtime_only` "
                        "in `[tool.cayu.scaffold]`; otherwise register "
                        "AutomaticRecallContextPolicy on an agent. "
                        "See `cayu guide applications#use-a-capability-without-its-model-facing-part`."
                    ),
                )
            noun = "tool" if family_size == 1 else "tools"
            missing_list = ", ".join(missing_tools)
            subject = (
                f"the {capability} tool" if family_size == 1 else f"all of the {capability} tools"
            )
            return (
                f"No agent registers {subject}; missing: {missing_list}.",
                (
                    f"If only the application uses {capability}, add it to `runtime_only` "
                    f"in `[tool.cayu.scaffold]`; otherwise register the {noun}. "
                    "See `cayu guide applications#use-a-capability-without-its-model-facing-part`."
                ),
            )
        surface_label, construct_target = _CAPABILITY_SURFACES[surface]
        plan_field: Literal["capabilities", "extensions"] = (
            "extensions" if capability in declared_extensions else "capabilities"
        )
        if _can_remove_capability(contract, capability, plan_field=plan_field):
            hint = (
                f'Construct {construct_target}, or remove "{capability}" from '
                f"[tool.cayu.scaffold].{plan_field}."
            )
        else:
            hint = f"Construct {construct_target}."
        return (
            f"Declared {capability} capability requires {surface_label} ({surface}), "
            "which is not constructed.",
            hint,
        )

    if surface == "agents.context_policy":
        message = (
            "An agent uses AutomaticRecallContextPolicy, "
            f"but {capability} is not selected in [tool.cayu.scaffold]."
        )
    elif present_tools:
        noun = "tool" if len(present_tools) == 1 else "tools"
        message = (
            f"The application registers {capability} {noun} ({', '.join(present_tools)}), "
            f"but {capability} is not selected in [tool.cayu.scaffold]."
        )
    else:
        surface_label, _ = _CAPABILITY_SURFACES[surface]
        message = (
            f"The application constructs {surface_label} ({surface}), "
            f"but {capability} is not selected in [tool.cayu.scaffold]."
        )

    spec = capability_spec(capability)
    if plan.preset in spec.extension_presets:
        hint = (
            f'Declare "{capability}" in [tool.cayu.scaffold].extensions '
            "(keeping capabilities unchanged), or remove the wiring. "
            "See `cayu guide applications#explicit-service-extensions`."
        )
    elif (to_add := _capabilities_to_add(contract, plan, capability)) is not None:
        hint = (
            f"Add {_join_quoted(to_add)} to `capabilities` in `[tool.cayu.scaffold]` "
            "(in sorted order), or remove the wiring."
        )
    else:
        hint = (
            f'Preset "{plan.preset}" does not support "{capability}" in '
            "`capabilities` in `[tool.cayu.scaffold]`; remove the wiring or switch "
            "to a preset that supports it."
        )
    return message, hint


# Capabilities with a part only the model uses: their tools, or automatic recall.
_RUNTIME_ONLY_CAPABILITIES = frozenset(
    {"artifacts", "delegation", "human-input", "knowledge", "memory"}
)


def _runtime_only_capabilities(
    contract: Mapping[str, object], plan: ApplicationPlan
) -> frozenset[str]:
    """Selected capabilities the project uses without their model-facing part.

    ``[tool.cayu.scaffold].runtime_only`` names them, sorted and unique. Each must
    be selected (a capability or an extension) and have a model-facing part.
    """

    declared = contract.get("runtime_only", [])
    if not isinstance(declared, list) or any(type(item) is not str for item in declared):
        raise ScaffoldPlanError("invalid_runtime_only", "runtime_only must be a list of strings")
    for name in declared:
        if name not in _RUNTIME_ONLY_CAPABILITIES:
            raise ScaffoldPlanError(
                "unsupported_runtime_only",
                f"capability {name!r} has no model-facing part to leave out",
            )
        if name not in plan.capabilities:
            raise ScaffoldPlanError(
                "runtime_only_not_selected",
                "runtime_only must name selected capabilities or extensions",
            )
    if declared != sorted(set(declared)):
        raise ScaffoldPlanError(
            "runtime_only_not_normalized", "runtime_only must be sorted and unique"
        )
    return frozenset(cast("list[str]", declared))


def _source_diagnostics(
    root: Path,
    entry_targets: tuple[str, ...] = (),
) -> tuple[tuple[ProjectDiagnostic, ...], bool | None]:
    """Return source-only findings and the presence of a valid convention."""

    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return (), None
    try:
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return (), None
    contract = _scaffold_contract(document)
    if contract is None:
        return (), None

    diagnostics: list[ProjectDiagnostic] = []
    convention = contract.get("convention")
    if convention != 1:
        newer = (
            project_requires_newer_cayu(root, document) if newer_cayu_may_own(convention) else None
        )
        message = f"Declared scaffold convention {convention!r} is not supported."
        hint = (
            "Use the installed Cayu version that owns this convention, or perform "
            "an explicit reviewed custom-layout migration."
        )
        parameters: dict[str, object] = {"observed_convention": convention}
        if newer is not None:
            message += f" {newer.describe()}"
            hint = newer.hint
            parameters.update(newer.parameters())
        diagnostics.append(
            _diagnostic(
                code="SCAFFOLD_CONVENTION_UNSUPPORTED",
                path="pyproject.toml:[tool.cayu.scaffold].convention",
                message=message,
                hint=hint,
                parameters=parameters,
                severity=DiagnosticSeverity.ERROR,
            )
        )
        return tuple(diagnostics), None

    try:
        plan = _normalized_declared_plan(contract)
    except ScaffoldPlanError as exc:
        finding = _invalid_scaffold_contract(exc, root, document)
        diagnostics.append(finding)
        if finding.code != UNKNOWN_PRESET_CODE:
            return tuple(diagnostics), None
        # A preset only decides what `cayu new` wrote. Without it there is no plan to
        # compare the source with, but every check that needs none still runs, the
        # import-safety proof included.
        inertness = _check_import_inertness(root, entry_targets)
        if "app.py" not in _too_deep_paths(inertness):
            diagnostics.extend(_check_composition_root(root))
        diagnostics.extend(_check_test_tool_layout(document))
        diagnostics.extend(inertness)
        return tuple(diagnostics), True

    # `--without` leaves out the files only a turned-off default capability uses.
    removed = removed_capability_files(plan)
    required = tuple(
        relative
        for relative in _COMPLETE_REQUIRED_PATHS
        if (relative != "evals/agent.py" or "evals" in plan.capabilities)
        and relative not in removed
        and f"{relative}/.gitkeep" not in removed
    )
    for relative in required:
        if not _required_path_is_present(root, relative):
            expected_kind = "directory" if relative in _REQUIRED_DIRECTORY_PATHS else "file"
            diagnostics.append(
                _diagnostic(
                    code="SCAFFOLD_LAYOUT_PATH_MISSING",
                    path=relative,
                    message=(
                        f"Declared scaffold {expected_kind} {relative!r} is missing or has "
                        "the wrong filesystem type."
                    ),
                    hint=(
                        "Restore the owning package or perform an explicit custom-layout "
                        "migration; do not delete the scaffold contract to hide drift."
                    ),
                    parameters={"missing_path": relative, "expected_kind": expected_kind},
                    severity=DiagnosticSeverity.ERROR,
                )
            )

    inertness = _check_import_inertness(root, entry_targets)
    too_deep = _too_deep_paths(inertness)
    plan_diagnostics = _check_selected_plan_source(root, document, plan)
    if too_deep:
        plan_diagnostics = tuple(
            item
            for item in plan_diagnostics
            if not (item.code == "SCAFFOLD_PLAN_DRIFT" and item.path in too_deep)
        )
    diagnostics.extend(plan_diagnostics)
    if "app.py" not in too_deep:
        diagnostics.extend(_check_composition_root(root))
    diagnostics.extend(_check_test_tool_layout(document))
    diagnostics.extend(inertness)
    return tuple(diagnostics), True


_RUNTIME_ONLY_ERROR_CODES = frozenset(
    {
        "invalid_runtime_only",
        "unsupported_runtime_only",
        "runtime_only_not_selected",
        "runtime_only_not_normalized",
    }
)


def _invalid_scaffold_contract(
    exc: ScaffoldPlanError, root: Path, document: Mapping[str, object]
) -> ProjectDiagnostic:
    newer = project_requires_newer_cayu(root, document) if newer_cayu_may_read(exc.code) else None
    if newer is not None:
        return _diagnostic(
            code="SCAFFOLD_CONTRACT_NEWER_CAYU",
            path="pyproject.toml:[tool.cayu.scaffold]",
            message=(
                f"{newer.describe()} This version can't read the project's scaffold plan "
                f"({exc.code}), and the newer one may: update cayu, then check again "
                "before changing the project."
            ),
            hint=newer.hint,
            parameters={"reason": exc.code, **newer.parameters()},
            severity=DiagnosticSeverity.ERROR,
        )
    code = "SCAFFOLD_CONTRACT_INVALID"
    message = f"The declared scaffold plan is invalid ({exc.code})."
    if exc.code in _RUNTIME_ONLY_ERROR_CODES:
        hint = (
            "List only selected capabilities or extensions with a model-facing part in "
            "[tool.cayu.scaffold].runtime_only (sorted and unique). "
            "See `cayu guide applications#use-a-capability-without-its-model-facing-part`."
        )
    else:
        hint = (
            "Restore generated capabilities from `cayu new --dry-run --json`; "
            "declare supported owning-module extensions separately in "
            "[tool.cayu.scaffold].extensions. "
            "See `cayu guide applications#explicit-service-extensions`."
        )
    if exc.code in UNKNOWN_NAME_CODES:
        message = (
            f"The declared scaffold plan names something cayu {installed_release()} doesn't "
            f"know ({exc.code}): a newer Cayu may have written it, an older one may have had "
            f"it, or it is misspelled: {exc}."
        )
        if exc.code == "unknown_preset":
            code = UNKNOWN_PRESET_CODE
            message += " The checks that compare the project with its preset did not run."
            hint = REMOVED_PRESET_STEP
        update = project_update_hint(root, document)
        if update is not None:
            hint = f"If a newer Cayu wrote it: {update} Otherwise: {hint}"
    return _diagnostic(
        code=code,
        path="pyproject.toml:[tool.cayu.scaffold]",
        message=message,
        hint=hint,
        parameters={"reason": exc.code},
        severity=DiagnosticSeverity.ERROR,
    )


def _normalized_declared_plan(contract: Mapping[str, object]) -> ApplicationPlan:
    # Projects generated before CAYU_DATABASE_URL selection record a retired
    # database choice. Accept either old value; storage drift is reported separately.
    if "database" in contract and contract["database"] not in _LEGACY_DATABASE_CHOICES:
        raise ScaffoldPlanError("invalid_database", 'database must be "sqlite" or "postgres"')
    plan = declared_plan(contract, name="declared-scaffold", agent_name="declared-agent")
    extensions = contract.get("extensions", [])
    if not isinstance(extensions, list) or any(type(item) is not str for item in extensions):
        raise ScaffoldPlanError("invalid_extensions", "extensions must be a list of strings")
    normalized_extensions = normalize_extension_declarations(
        plan, tuple(cast("list[str]", extensions))
    )
    # Only diagnostic expectations include extensions. Runtime construction and
    # generation never read these declarations to select collaborators.
    return replace(plan, capabilities=tuple(sorted((*plan.capabilities, *normalized_extensions))))


def _check_selected_plan_source(
    root: Path,
    document: object,
    plan: ApplicationPlan,
) -> tuple[ProjectDiagnostic, ...]:
    """Verify that every declared selection still matches generated source."""

    diagnostics: list[ProjectDiagnostic] = []

    def drift(
        field: str,
        expected: object,
        observed: object,
        path: str,
        *,
        hint: str = (
            "Restore the selected generated variant or perform an explicit reviewed "
            "plan migration; changing only scaffold metadata is not a migration."
        ),
    ) -> None:
        if observed == expected:
            return
        diagnostics.append(
            _diagnostic(
                code="SCAFFOLD_PLAN_DRIFT",
                path=path,
                message=(
                    f"Declared scaffold {field} {expected!r} does not match source "
                    f"evidence {observed!r}."
                ),
                hint=hint,
                parameters={"field": field, "expected": expected, "observed": observed},
                severity=DiagnosticSeverity.ERROR,
            )
        )

    cayu = _tool_cayu(document)
    session_store = cayu.get("session_store")
    local_database = local_database_path(plan)
    drift(
        "storage",
        {"backend": "sqlite", "path": local_database},
        dict(cast("Mapping[str, object]", session_store))
        if isinstance(session_store, Mapping)
        else None,
        "pyproject.toml:[tool.cayu.session_store]",
        hint=(
            f'Set [tool.cayu.session_store] to backend = "sqlite" and path = '
            f'"{local_database}" for local tooling. Deployments select PostgreSQL with '
            "CAYU_DATABASE_URL, which the app and every Cayu CLI command read first."
        ),
    )

    configuration_path = "configuration/settings.py"
    provider = _static_assignment(root / configuration_path, "_SCAFFOLDED_PROVIDER")
    expected_provider = None if plan.provider == "neutral" else plan.provider
    drift("provider", expected_provider, provider, configuration_path)

    storage_relative = (
        "configuration/coding_storage.py" if plan.preset == "coding" else "configuration/storage.py"
    )
    drift(
        "storage",
        "open_application_stores",
        _storage_selection_evidence(root / storage_relative),
        storage_relative,
        hint=(
            "Build the application stores with open_application_stores("
            "configured_database_url(), sqlite_path=...) so CAYU_DATABASE_URL selects "
            "PostgreSQL and local development keeps SQLite. Compare with a disposable "
            "`cayu new --dry-run` reference; a fixed SQLite or Postgres constructor "
            "ignores the deployment's database."
        ),
    )

    logging = _runtime_logging_value(root / "configuration/runtime.py")
    expected_logging = "observability" in plan.capabilities
    drift("capabilities", expected_logging, logging, "configuration/runtime.py")

    service_factory = cayu.get("service_factory")
    service_files = ("service.py", "tests/test_public_service_security.py")
    coding_files = (
        "configuration/coding_storage.py",
        "operations/coding.py",
        "agents/reviewer.py",
        "tools/coding.py",
        "policies/coding.py",
        "prompts/coding.py",
        "tests/test_coding_composition.py",
    )
    if plan.preset == "service":
        drift("preset", "service:build_service", service_factory, "pyproject.toml:[tool.cayu]")
        for relative in service_files:
            drift("preset", "present", _path_state(root / relative), relative)
        drift(
            "storage",
            "absent",
            _path_state(root / "product_store.py"),
            "product_store.py",
            hint=(
                "Service projects use Cayu's SQLiteProductOperationStore or "
                "PostgresProductOperationStore, selected by CAYU_DATABASE_URL like the "
                "other stores. Build it with build_stores(..., product_operations=True) "
                "in service.py as a `cayu new --preset service --dry-run` reference "
                "shows, copy existing rows from data/product.db (table "
                "product_operations) into cayu_product_operations if they must be "
                "kept, then delete the generated product_store.py."
            ),
        )
    else:
        drift("preset", None, service_factory, "pyproject.toml:[tool.cayu]")
    app_path = root / "app.py"
    if plan.preset == "coding":
        for relative in coding_files:
            drift("preset", "present", _path_state(root / relative), relative)
        observed_factory = (
            "build_coding_app" if _source_contains_name(app_path, "build_coding_app") else None
        )
        drift("preset", "build_coding_app", observed_factory, "app.py")
    elif plan.preset in ("agent", "b2b"):
        if cayu.get("model_agents") is not False:
            observed_factory = (
                "register_agents" if _source_contains_name(app_path, "register_agents") else None
            )
            drift("preset", "register_agents", observed_factory, "app.py")
        hosted = _source_contains_name(app_path, "host_remembered_approvals")
        drift(
            REMEMBERED_APPROVALS,
            "present" if REMEMBERED_APPROVALS in plan.capabilities else "absent",
            "present" if hosted else "absent",
            "app.py",
            hint=(
                "app.py hosts the grants with host_remembered_approvals(...) exactly when "
                "[tool.cayu.scaffold] selects remembered-approvals. Compare with a "
                "disposable `cayu new --with remembered-approvals --dry-run` reference."
            ),
        )

    coding_docker_files = (
        "Dockerfile.coding",
        "docker-coding-build.json",
        "docker-coding-image.json",
        "build_coding_image.py",
    )
    agent_sandbox_files = ("environments/sandbox.py", "sandbox_image.py", "docker-sandbox.json")
    expected_files = {
        relative: plan.execution == "docker" and plan.preset == "coding"
        for relative in coding_docker_files
    }
    expected_files.update(
        {
            relative: plan.execution == "docker" and plan.preset == "agent"
            for relative in agent_sandbox_files
        }
    )
    if plan.execution == "docker" and plan.preset == "coding":
        expected_files["tests/test_project.py"] = True
    for relative, present in expected_files.items():
        drift(
            "execution", "present" if present else "absent", _path_state(root / relative), relative
        )
    return tuple(diagnostics)


def _tool_cayu(document: object) -> Mapping[str, object]:
    if not isinstance(document, Mapping):
        return {}
    tool = cast("Mapping[str, object]", document).get("tool")
    if not isinstance(tool, Mapping):
        return {}
    cayu = cast("Mapping[str, object]", tool).get("cayu")
    return cast("Mapping[str, object]", cayu) if isinstance(cayu, Mapping) else {}


def _path_state(path: Path) -> str:
    return "present" if path.is_file() and not path.is_symlink() else "absent"


def _parsed_module(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=path.as_posix())
    except (OSError, UnicodeError, SyntaxError, RecursionError):
        return None


def _static_assignment(path: Path, name: str) -> object:
    tree = _parsed_module(path)
    if tree is None:
        return None
    for node in tree.body:
        targets: tuple[ast.expr, ...] = ()
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets = tuple(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = (node.target,)
            value = node.value
        if value is None or not any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            continue
        try:
            return ast.literal_eval(value)
        except (ValueError, TypeError, RecursionError):
            return None
    return None


def _storage_selection_evidence(path: Path) -> str | None:
    """Name how a storage module selects its backend, from source alone."""

    for fixed in ("SQLiteSessionStore", "PostgresSessionStore"):
        if _source_contains_name(path, fixed):
            return fixed
    if _source_contains_name(path, "open_application_stores") and _source_contains_name(
        path, "configured_database_url"
    ):
        return "open_application_stores"
    return None


def _source_contains_name(path: Path, name: str) -> bool:
    tree = _parsed_module(path)
    return tree is not None and any(
        isinstance(node, ast.Name) and node.id == name for node in ast.walk(tree)
    )


def _runtime_logging_value(path: Path) -> bool | None:
    tree = _parsed_module(path)
    if tree is None:
        return None
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "RuntimeOptions"
        ):
            continue
        for keyword in node.keywords:
            if keyword.arg == "enable_logging" and isinstance(keyword.value, ast.Constant):
                return keyword.value.value if type(keyword.value.value) is bool else None
    return None


def _required_path_is_present(root: Path, relative: str) -> bool:
    path = root
    for component in Path(relative).parts:
        path /= component
        if path.is_symlink():
            return False
    if relative in _REQUIRED_DIRECTORY_PATHS:
        return path.is_dir()
    return path.is_file()


def _scaffold_contract(document: object) -> Mapping[str, object] | None:
    if not isinstance(document, Mapping):
        return None
    root = cast("Mapping[str, object]", document)
    tool = root.get("tool")
    if not isinstance(tool, Mapping):
        return None
    cayu = cast("Mapping[str, object]", tool).get("cayu")
    if not isinstance(cayu, Mapping):
        return None
    scaffold = cast("Mapping[str, object]", cayu).get("scaffold")
    return cast("Mapping[str, object]", scaffold) if isinstance(scaffold, Mapping) else None


def _check_composition_root(root: Path) -> tuple[ProjectDiagnostic, ...]:
    app_path = root / "app.py"
    if not app_path.is_file():
        return ()
    try:
        tree = ast.parse(app_path.read_text(encoding="utf-8"), filename="app.py")
    except (OSError, UnicodeError, SyntaxError, RecursionError):
        return ()

    diagnostics: list[ProjectDiagnostic] = []
    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    functions = [
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if "build_app" not in functions:
        diagnostics.append(
            _diagnostic(
                code="SCAFFOLD_APP_FACTORY_MISSING",
                path="app.py",
                message="The declared scaffold does not define the build_app factory.",
                hint=(
                    "Restore build_app() in app.py so Cayu and coding agents have one "
                    "stable application-construction entry point."
                ),
                parameters={"expected_factory": "app:build_app"},
                severity=DiagnosticSeverity.ERROR,
            )
        )
    # Construction factories such as build_app or the coding preset's
    # build_coding_product_application belong in the composition root.
    unexpected_functions = [name for name in functions if not name.startswith("build_")]
    if classes or unexpected_functions:
        diagnostics.append(
            _diagnostic(
                code="SCAFFOLD_APP_COMPOSITION_DRIFT",
                path="app.py",
                message=(
                    "The declared composition root contains implementation definitions "
                    f"(classes={classes!r}, functions={unexpected_functions!r})."
                ),
                hint=(
                    "Move implementation into its owning package and keep only explicit "
                    "construction and registration in app.py."
                ),
                parameters={
                    "classes": classes,
                    "unexpected_functions": unexpected_functions,
                },
                # A layout preference: reported, but never fails --fail-on warning.
                severity=DiagnosticSeverity.INFO,
            )
        )
    return tuple(diagnostics)


def _check_test_tool_layout(document: Mapping[str, object]) -> tuple[ProjectDiagnostic, ...]:
    """Report test tools that only the optional ``dev`` extra installs.

    Projects generated before Cayu moved them to ``[dependency-groups].dev`` list
    them as an extra, which a plain ``uv sync`` removes.
    """

    missing = list(extra_only_dev_requirements(document))
    if not missing:
        return ()
    return (
        _diagnostic(
            code="SCAFFOLD_TEST_TOOLS_IN_EXTRA",
            path="pyproject.toml:[project.optional-dependencies].dev",
            message=(
                f"The optional dev extra lists {missing!r}, which a plain `uv sync` "
                "removes, so `uv run --no-sync pytest` can then run a pytest from "
                "outside the project that fails with \"No module named 'cayu'\"."
            ),
            hint=(
                "Move these requirements to a `dev` list under [dependency-groups], which "
                "`uv sync` installs by default, and leave `dev = []` under "
                "[project.optional-dependencies] so `uv sync --extra dev` still works. "
                "Then run `uv lock` and `uv sync`."
            ),
            parameters={"extra_only_requirements": missing},
            # The extra still works with `uv sync --extra dev`, so this never
            # fails --fail-on warning.
            severity=DiagnosticSeverity.INFO,
        ),
    )


def _too_deep_paths(diagnostics: Iterable[ProjectDiagnostic]) -> frozenset[str]:
    return frozenset(
        item.path
        for item in diagnostics
        if item.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
        and item.parameters.get("reason") == "ast_too_deep"
    )


def _source_too_deep_diagnostic(relative: str, lineno: int | None) -> ProjectDiagnostic:
    parameters: dict[str, object] = {
        "reason": "ast_too_deep",
        "error_type": "RecursionError",
    }
    if lineno is not None:
        parameters["line"] = lineno
    return _diagnostic(
        code="SCAFFOLD_MODULE_SOURCE_INVALID",
        path=relative,
        message=source_recursion_message(relative, lineno=lineno),
        hint=source_recursion_hint(relative, lineno=lineno),
        parameters=parameters,
        severity=DiagnosticSeverity.ERROR,
        tags=_IMPORT_SAFETY_TAGS,
    )


def _check_import_inertness(
    root: Path, entry_targets: tuple[str, ...] = ()
) -> tuple[ProjectDiagnostic, ...]:
    diagnostics: list[ProjectDiagnostic] = []
    try:
        declaration_proofs = _project_declaration_proofs(root, entry_targets)
    except _DeclarationGraphLimit:
        return (
            _diagnostic(
                code="SCAFFOLD_MODULE_SOURCE_INVALID",
                path=".",
                message="The explicit source dependency graph exceeds the bounded declaration proof.",
                hint="Reduce the explicit dependency graph before importing the application.",
                parameters={
                    "reason": "declaration_graph_limit",
                    "max_modules": _MAX_DECLARATION_MODULES,
                },
                severity=DiagnosticSeverity.ERROR,
                tags=_IMPORT_SAFETY_TAGS,
            ),
        )
    diagnostics.extend(
        finding
        for path in sorted(declaration_proofs.migrations)
        for finding in declaration_proofs.migrations[path]
    )
    for source_root in _scaffold_source_roots(root):
        for relative in _APPLICATION_SOURCE_DIRECTORIES:
            package = source_root / relative
            if package.is_symlink():
                diagnostics.append(
                    _diagnostic(
                        code="SCAFFOLD_MODULE_SOURCE_INVALID",
                        path=package.relative_to(root).as_posix(),
                        message="A declared application package is a symbolic link.",
                        hint="Replace the link with reviewed ordinary Python source in the project.",
                        parameters={"reason": "symbolic_link"},
                        severity=DiagnosticSeverity.ERROR,
                        tags=_IMPORT_SAFETY_TAGS,
                    )
                )
    reported: set[Path] = set(declaration_proofs.migrations)
    for path in _application_module_paths(root, entry_targets):
        # Repair invalid imports before attempting to prove their declarations.
        # The migration finding blocks application loading on its own.
        if path in declaration_proofs.migrations:
            continue
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            diagnostics.append(
                _diagnostic(
                    code="SCAFFOLD_MODULE_SOURCE_INVALID",
                    path=relative,
                    message="A declared application module is a symbolic link.",
                    hint="Replace the link with reviewed ordinary Python source in the project.",
                    parameters={"reason": "symbolic_link"},
                    severity=DiagnosticSeverity.ERROR,
                    tags=_IMPORT_SAFETY_TAGS,
                )
            )
            reported.add(path)
            continue
        if path in declaration_proofs.modules:
            continue
        if path in declaration_proofs.too_deep:
            diagnostics.append(
                _source_too_deep_diagnostic(relative, declaration_proofs.too_deep[path])
            )
            reported.add(path)
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        except (OSError, UnicodeError, SyntaxError) as exc:
            diagnostics.append(
                _diagnostic(
                    code="SCAFFOLD_MODULE_SOURCE_INVALID",
                    path=relative,
                    message=f"Declared application module source is not safely parseable ({type(exc).__name__}).",
                    hint="Restore parseable UTF-8 Python source before importing the application.",
                    parameters={"reason": type(exc).__name__},
                    severity=DiagnosticSeverity.ERROR,
                    tags=_IMPORT_SAFETY_TAGS,
                )
            )
            reported.add(path)
        except RecursionError:
            diagnostics.append(_source_too_deep_diagnostic(relative, None))
            reported.add(path)
    for path in sorted(declaration_proofs.blockers.keys() - declaration_proofs.modules):
        if path in reported:
            continue
        if path in declaration_proofs.too_deep:
            diagnostics.append(
                _source_too_deep_diagnostic(
                    path.relative_to(root).as_posix(),
                    declaration_proofs.too_deep[path],
                )
            )
            reported.add(path)
            continue
        diagnostics.append(
            _diagnostic(
                code="SCAFFOLD_MODULE_SOURCE_INVALID",
                path=path.relative_to(root).as_posix(),
                message="An explicitly imported local dependency has unavailable or unsafe source.",
                hint="Restore ordinary parseable source before importing the application.",
                parameters={"reason": "dependency_source_invalid"},
                severity=DiagnosticSeverity.ERROR,
                tags=_IMPORT_SAFETY_TAGS,
            )
        )
        reported.add(path)
    # Report each cause once, at the expression that cannot be proven. A use of
    # a failing definition elsewhere is not reported again: the cause blocks the
    # import of every module that depends on it.
    locations: set[str] = set()
    context = _ImportFindingContext(root, declaration_proofs.helper_calls)

    def report(path: Path, finding: ProjectDiagnostic) -> None:
        if finding.path not in locations:
            locations.add(finding.path)
            diagnostics.append(finding)
        reported.add(path)

    for path in sorted(
        declaration_proofs.causes.keys() | declaration_proofs.base_obstacles.keys(),
        key=lambda item: item.relative_to(root).as_posix(),
    ):
        if path in declaration_proofs.migrations:
            continue
        relative = path.relative_to(root).as_posix()
        file_findings: list[ProjectDiagnostic] = []
        file_dependents: list[tuple[Path, ...]] = []
        current_line: int | None = None
        try:
            for statement, unsafe_node in declaration_proofs.causes.get(path, ()):
                current_line = getattr(statement, "lineno", None)
                file_findings.append(
                    _import_side_effect_diagnostic(relative, statement, unsafe_node, context, path)
                )
            for base, obstacle, dependents in declaration_proofs.base_obstacles.get(path, ()):
                current_line = getattr(base, "lineno", None)
                file_findings.append(
                    _unproven_base_diagnostic(relative, base, obstacle, len(dependents))
                )
                file_dependents.append(dependents)
        except RecursionError:
            report(path, _source_too_deep_diagnostic(relative, current_line))
            continue
        for finding in file_findings:
            report(path, finding)
        for dependents in file_dependents:
            # The subclasses' modules are explained by this finding.
            reported.update(dependents)
    # Never let an unexplained failure pass silently: a module whose failures
    # have no reported cause anywhere in its dependency closure reports them all.
    for path, failures in sorted(
        declaration_proofs.failures.items(), key=lambda item: item[0].relative_to(root).as_posix()
    ):
        if declaration_proofs.blockers.get(path, frozenset()) & reported:
            continue
        relative = path.relative_to(root).as_posix()
        file_findings = []
        current_line = None
        try:
            for statement, unsafe_node in failures:
                current_line = getattr(statement, "lineno", None)
                file_findings.append(
                    _import_side_effect_diagnostic(relative, statement, unsafe_node, context, path)
                )
        except RecursionError:
            report(path, _source_too_deep_diagnostic(relative, current_line))
            continue
        for finding in file_findings:
            report(path, finding)
    return tuple(diagnostics)


def _removed_import_diagnostics(
    root: Path, path: Path, tree: ast.Module
) -> tuple[ProjectDiagnostic, ...]:
    findings: list[ProjectDiagnostic] = []
    for node in ast.walk(tree):
        if finding := _removed_module_diagnostic(root, path, node):
            findings.append(finding)
            continue
        if not (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module in {"cayu", "cayu.runtime"}
        ):
            continue
        local, _ = _project_local_import_module_path(
            root, importing_path=path, module=node.module, level=0
        )
        if local:
            continue
        for alias in node.names:
            replacement = import_replacement(node.module, alias.name)
            if replacement is None:
                continue
            statement = replacement_import(replacement)
            if alias.asname:
                statement += f" as {alias.asname}"
            findings.append(
                _diagnostic(
                    code="SCAFFOLD_IMPORT_REMOVED",
                    path=f"{path.relative_to(root).as_posix()}:{alias.lineno}",
                    message=f"Import `{node.module}.{alias.name}` was removed.",
                    hint=f"Replace it with `{statement}`.",
                    parameters={
                        "removed": f"{node.module}.{alias.name}",
                        "replacement": replacement,
                    },
                    severity=DiagnosticSeverity.ERROR,
                    tags=_IMPORT_SAFETY_TAGS,
                    documentation_anchor="cayu guide diagnostics#scaffold-import-removed",
                )
            )
    return tuple(findings)


def _removed_module_diagnostic(root: Path, path: Path, node: ast.AST) -> ProjectDiagnostic | None:
    """Report an import of a module a release removed, with the step to take."""

    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        names = (node.module, *(f"{node.module}.{alias.name}" for alias in node.names))
    elif isinstance(node, ast.Import):
        names = tuple(alias.name for alias in node.names)
    else:
        return None
    for name in names:
        if (removed := removed_module(name)) is None:
            continue
        local, _ = _project_local_import_module_path(
            root, importing_path=path, module=name.partition(".")[0], level=0
        )
        if local:
            return None
        module, step = removed
        return _diagnostic(
            code="SCAFFOLD_IMPORT_REMOVED",
            path=f"{path.relative_to(root).as_posix()}:{node.lineno}",
            message=f"Module `{module}` was removed.",
            hint=step,
            parameters={"removed": module},
            severity=DiagnosticSeverity.ERROR,
            tags=_IMPORT_SAFETY_TAGS,
            documentation_anchor="cayu guide diagnostics#scaffold-import-removed",
        )
    return None


_EFFECT_MODULES = frozenset(
    {
        "asyncio",
        "ftplib",
        "http",
        "httpx",
        "multiprocessing",
        "requests",
        "shutil",
        "smtplib",
        "socket",
        "subprocess",
        "threading",
        "urllib",
        "webbrowser",
    }
)
_EFFECT_OS_FUNCTIONS = frozenset(
    {
        "chdir",
        "kill",
        "makedirs",
        "mkdir",
        "popen",
        "remove",
        "rename",
        "replace",
        "rmdir",
        "startfile",
        "system",
        "unlink",
    }
)
_EFFECT_METHODS = frozenset(
    {
        "mkdir",
        "open",
        "read_bytes",
        "read_text",
        "rename",
        "replace",
        "rmdir",
        "start",
        "touch",
        "unlink",
        "write",
        "write_bytes",
        "write_text",
    }
)
_EFFECT_BUILTINS = frozenset({"eval", "exec", "input", "open"})
_MAX_CONSTRUCT_CHARS = 80


def _construct_name(node: ast.expr | ast.stmt) -> str:
    """Name the construct without echoing its arguments or literal values."""

    def name(expression: ast.expr) -> str:
        if isinstance(expression, ast.Name):
            return expression.id
        if isinstance(expression, ast.Attribute):
            return f"{name(expression.value)}.{expression.attr}"
        if isinstance(expression, ast.Call):
            return f"{name(expression.func)}(...)"
        if isinstance(expression, ast.Subscript):
            return f"{name(expression.value)}[...]"
        return type(expression).__name__

    if isinstance(node, ast.Call):
        rendered = f"{name(node.func)}(...)"
    elif isinstance(node, ast.expr):
        rendered = name(node)
    else:
        rendered = type(node).__name__
    if len(rendered) > _MAX_CONSTRUCT_CHARS:
        return rendered[: _MAX_CONSTRUCT_CHARS - 3] + "..."
    return rendered


def _is_environment_read(node: ast.expr | ast.stmt) -> bool:
    """``os.environ[...]``, ``os.environ.get(...)`` or ``os.getenv(...)``."""

    def is_environ(expression: ast.expr) -> bool:
        return (
            isinstance(expression, ast.Attribute)
            and expression.attr == "environ"
            and isinstance(expression.value, ast.Name)
            and expression.value.id == "os"
        ) or (isinstance(expression, ast.Name) and expression.id == "environ")

    if isinstance(node, ast.Subscript):
        return is_environ(node.value)
    if not isinstance(node, ast.Call) or not isinstance(node.func, (ast.Attribute, ast.Name)):
        return False
    function = node.func
    if isinstance(function, ast.Name):
        return function.id == "getenv"
    return (function.attr == "get" and is_environ(function.value)) or (
        function.attr == "getenv"
        and isinstance(function.value, ast.Name)
        and function.value.id == "os"
    )


def _demonstrated_effect(node: ast.expr | ast.stmt) -> bool:
    """Recognize calls that clearly perform I/O, network, process or file work."""

    if not isinstance(node, ast.Call):
        return False
    function = node.func
    parts: list[str] = []
    while isinstance(function, (ast.Attribute, ast.Call)):
        if isinstance(function, ast.Call):
            function = function.func
            continue
        parts.append(function.attr)
        function = function.value
    if isinstance(function, ast.Name):
        parts.append(function.id)
    parts.reverse()
    if not parts:
        return False
    if parts[0] in _EFFECT_BUILTINS:
        return True
    if parts[0] in _EFFECT_MODULES:
        return True
    if parts[0] == "os" and parts[-1] in _EFFECT_OS_FUNCTIONS:
        return True
    return parts[-1] in _EFFECT_METHODS


# The root export and the owning package name the same class.
_TOOL_SPEC_IMPORTS = frozenset({("cayu", "ToolSpec"), ("cayu.tools", "ToolSpec")})
_TOOL_EFFECT_IMPORTS = frozenset({("cayu", "ToolEffect"), ("cayu.tools", "ToolEffect")})
_EXECUTION_PROFILE_IDENTITY_IMPORTS = frozenset(
    {
        ("cayu.runtime", "ExecutionProfileBehaviorIdentity"),
        ("cayu.runtime.execution_identity", "ExecutionProfileBehaviorIdentity"),
    }
)


class _ImportFindingContext:
    """What explaining an import finding needs beyond the statement itself."""

    def __init__(self, root: Path, prover: HelperCallProver) -> None:
        self.root = root
        self._prover = prover
        self._logging_names: dict[Path, frozenset[str]] = {}
        self._logging_modules: dict[Path, tuple[frozenset[str], frozenset[str]]] = {}
        targets = _configured_entry_targets(root)
        self.factory = targets[0] if targets else None

    def relative(self, path: Path) -> str:
        return (
            path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else path.name
        )

    def helper_obstacle(
        self, path: Path, statement: ast.stmt, node: ast.expr | ast.stmt
    ) -> HelperObstacle | None:
        """Why a call to an application function in *statement* is unproven, if it is one."""
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            return None
        for expression, shadowed in _import_time_expression_uses(statement):
            if any(item is node for item in ast.walk(expression)):
                return self._prover.check(path, node, expression, shadowed).obstacle
        return None

    def is_logging_setup(self, path: Path, node: ast.expr | ast.stmt) -> bool:
        """Handler, formatter, level or propagation setup on the logging module or a logger."""
        if path not in self._logging_modules:
            tree = _parsed_module(path)
            bindings = _import_bindings(tree) if tree is not None else {}
            modules = frozenset(
                name
                for name, (module, symbol) in bindings.items()
                if symbol is None and (module == "logging" or module.startswith("logging."))
            )
            symbols = frozenset(
                name
                for name, (module, symbol) in bindings.items()
                if symbol is not None
                and symbol != "getLogger"
                and (module == "logging" or module.startswith("logging."))
            )
            self._logging_modules[path] = (modules, symbols)
            # Module names bound to a logger, handler or formatter.
            bound: set[str] = set()
            for statement in tree.body if tree is not None else ():
                if (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and isinstance(statement.value, ast.Call)
                    and _expression_root_name(statement.value.func) in modules | symbols
                ):
                    bound.add(statement.targets[0].id)
            self._logging_names[path] = frozenset(bound)
        modules, symbols = self._logging_modules[path]
        values = self._logging_names[path]
        if isinstance(node, ast.Call):
            function = node.func
            name = (
                function.attr
                if isinstance(function, ast.Attribute)
                else function.id
                if isinstance(function, ast.Name)
                else None
            )
            if name is None or not (
                name in _LOGGING_SETUP_CALLS or name.endswith(("Handler", "Formatter"))
            ):
                return False
            root_name = _expression_root_name(function)
            return root_name in modules or root_name in symbols or root_name in values
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and node.attr in _LOGGING_SETUP_ATTRIBUTES
            and isinstance(node.value, ast.Name)
            and node.value.id in values
        )


_LOGGING_SETUP_CALLS = frozenset(
    {
        "addFilter",
        "addHandler",
        "addLevelName",
        "basicConfig",
        "captureWarnings",
        "dictConfig",
        "disable",
        "fileConfig",
        "removeFilter",
        "removeHandler",
        "setFormatter",
        "setLevel",
        "setLoggerClass",
        "setLogRecordFactory",
    }
)
_LOGGING_SETUP_ATTRIBUTES = frozenset(
    {"disabled", "filters", "formatter", "handlers", "level", "propagate"}
)


def _helper_obstacle_construct(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.GeneratorExp):
        return "generator expression"
    if isinstance(node, ast.AugAssign):
        operator = _AUGMENTED_OPERATORS.get(type(node.op), "")
        return f"{_construct_name(node.target)} {operator}= ..."
    if isinstance(node, ast.stmt):
        return _STATEMENT_KEYWORDS.get(type(node), type(node).__name__)
    if isinstance(node, ast.expr):
        return _construct_name(node)
    return type(node).__name__


_AUGMENTED_OPERATORS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.BitOr: "|",
    ast.BitAnd: "&",
    ast.BitXor: "^",
}
_STATEMENT_KEYWORDS: dict[type[ast.stmt], str] = {
    ast.For: "for",
    ast.AsyncFor: "async for",
    ast.While: "while",
    ast.Try: "try",
    ast.With: "with",
    ast.AsyncWith: "async with",
    ast.Global: "global",
    ast.Nonlocal: "nonlocal",
    ast.Import: "import",
    ast.ImportFrom: "import",
    ast.Delete: "del",
    ast.Match: "match",
    ast.ClassDef: "class",
}


def _helper_obstacle_detail(obstacle: HelperObstacle, context: _ImportFindingContext) -> str:
    node = obstacle.node
    construct = _helper_obstacle_construct(node)
    where = f"{context.relative(obstacle.path)}:{getattr(node, 'lineno', obstacle.helper_line)}"
    if obstacle.reason == "recursion":
        return (
            f"`{construct}` at {where} calls a helper that is already running, and "
            "recursive helpers are not followed"
        )
    if obstacle.reason == "depth_limit":
        return (
            f"`{construct}` at {where} is more than {MAX_HELPER_DEPTH} nested helper calls "
            "deep, beyond what the check follows"
        )
    if obstacle.reason == "proof_limit":
        return "its body is larger or more deeply nested than the check reads"
    if isinstance(node, ast.GeneratorExp):
        return (
            f"the generator expression at {where} runs later, when something iterates it; "
            "the check follows one only when it is passed straight to a call that iterates "
            "it at once, such as `tuple(...)`, `sorted(...)` or `str.join(...)`"
        )
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return (
            f"`{construct}` at {where} is decorated, a generator, or takes `*args` or "
            "`**kwargs`, so the call does not just run its body"
        )
    if isinstance(node, ast.AugAssign):
        return f"`{construct}` at {where} can change a shared list, set or dict in place"
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return f"the `{construct}` statement at {where} lets it rebind a module-level name"
    if isinstance(node, ast.stmt):
        return f"the `{construct}` statement at {where} is not one the check can prove inert"
    if isinstance(node, ast.expr) and _demonstrated_effect(node):
        return f"`{construct}` at {where} performs I/O, network, process or file work"
    if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
        node.ctx, (ast.Store, ast.Del)
    ):
        return f"`{construct}` at {where} changes an attribute or item of a shared object"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return (
            f"`{construct}` at {where} calls a method the check cannot show is free of "
            "side effects on that value"
        )
    if isinstance(node, ast.Call):
        return (
            f"`{construct}` at {where} calls something that is neither a proven "
            "application helper nor a reviewed form"
        )
    return f"`{construct}` at {where} is not a form the check can prove inert"


def _import_side_effect_diagnostic(
    relative: str,
    statement: ast.stmt,
    unsafe_node: ast.expr | ast.stmt,
    context: _ImportFindingContext | None = None,
    path: Path | None = None,
) -> ProjectDiagnostic:
    unproven_base = any(
        unsafe_node is base for base, _scope in _import_time_class_base_uses(statement)
    )
    in_annotation = _is_annotation_part(statement, unsafe_node)
    construct = _construct_name(unsafe_node)
    helper = (
        context.helper_obstacle(path, statement, unsafe_node)
        if context is not None and path is not None and not unproven_base
        else None
    )
    effect = not unproven_base and (
        _demonstrated_effect(unsafe_node)
        or (
            helper is not None
            and isinstance(helper.node, (ast.expr, ast.stmt))
            and _demonstrated_effect(helper.node)
        )
    )
    logging_setup = (
        context is not None
        and path is not None
        and not unproven_base
        and helper is None
        and context.is_logging_setup(path, unsafe_node)
    )
    extra: dict[str, object] = {}
    if unproven_base:
        reason = "unproven_class_base"
        message = (
            f"Class inheritance from `{construct}` cannot be proven declarative; the "
            "base is not a proven class declaration."
        )
        hint = (
            "Inherit from a uniquely bound local class or model defined before this "
            "class, or from a reviewed base such as `BaseModel`, `ABC` or Cayu's `Tool`."
        )
    elif _is_environment_read(unsafe_node):
        reason = "import_time_configuration"
        message = (
            f"`{construct}` reads configuration when the module is imported, so tests "
            "and deployments cannot change it afterwards."
        )
        hint = (
            "Read the setting at call time in a configuration/settings.py function "
            "(the generated configured_* helpers show the pattern)."
        )
    elif helper is not None:
        assert context is not None
        reason = "import_time_effect" if effect else "unsupported_expression"
        helper_location = f"{context.relative(helper.helper_path)}:{helper.helper_line}"
        message = (
            f"`{construct}` runs application function `{helper.helper}` ({helper_location}) "
            "when the module is imported, and its body cannot be proven side-effect free: "
            f"{_helper_obstacle_detail(helper, context)}."
        )
        hint = (
            "Keep a helper called at import to literals, its arguments, settings reads such "
            "as `os.environ.get(...)` and calls to helpers like it (see `cayu guide "
            "applications`), or call it from a builder or lifecycle entry point instead."
        )
        extra = {
            "helper": helper.helper,
            "helper_location": helper_location,
            "obstacle": _helper_obstacle_construct(helper.node),
            "obstacle_location": (
                f"{context.relative(helper.path)}:"
                f"{getattr(helper.node, 'lineno', helper.helper_line)}"
            ),
            "obstacle_kind": helper.reason,
        }
    elif logging_setup:
        assert context is not None
        reason = "import_time_logging_setup"
        factory = (
            f"the application factory (`{context.factory}`)"
            if context.factory
            else "the application factory"
        )
        message = (
            f"`{construct}` configures logging when the module is imported, which changes "
            "logging for every process that imports the module, including `cayu check` and "
            "the test suite."
        )
        hint = (
            "Keep `logger = logging.getLogger(...)` at module level. Move the handler, "
            f"formatter, level and `propagate` setup into a function that {factory} calls, "
            "or into the constructor of the class that writes the log, and skip it when the "
            "logger already has its handler."
        )
    elif effect:
        reason = "import_time_effect"
        message = (
            f"`{construct}` performs I/O, network, process or file work when the module "
            "is imported."
        )
        hint = (
            "Move it into a function that a builder, lifecycle hook or tool `run` "
            "calls, so importing the application stays side-effect free."
        )
    elif _is_zone_construction(unsafe_node):
        # Refused on purpose: a zone missing from the system database is
        # loaded from the `tzdata` package, which project source can shadow.
        reason = "unsupported_expression"
        message = (
            f"`{construct}` runs when the module is imported. Cayu refuses zone "
            "construction at import on purpose: a zone that the system time zone "
            "database lacks is loaded from the `tzdata` package, and a project module "
            "named `tzdata` would then run while `cayu check` imports the application."
        )
        hint = (
            "Build the zone in a cached function and call it where the zone is used, "
            "for example `@functools.cache` on `def pacific() -> ZoneInfo: return "
            'ZoneInfo("America/Los_Angeles")`. `ZoneInfo` as an annotation is accepted.'
        )
        extra = {"accepted_form": "cached_function"}
    else:
        reason = "unsupported_expression"
        message = (
            f"`{construct}` runs when the module is imported and is not a reviewed "
            "declarative form, so it cannot be proven side-effect free."
        )
        hint = (
            "Use literal data or a reviewed declaration (see `cayu guide applications` "
            "for the accepted forms), or move the call into a builder or lifecycle "
            "entry point."
        )
        if isinstance(unsafe_node, ast.Attribute):
            hint = (
                "At import, attributes can be read from a project module (`module.name`), "
                "an enum member, or a compiled `re` pattern constant (`.pattern`, `.flags`, "
                "`.groups`); read anything else inside a function, or use a literal."
            )
        elif (
            context is not None
            and path is not None
            and _calls_local_dataclass(context.root, path, unsafe_node)
        ):
            hint = (
                "A project class can be instantiated at import when it is a plain "
                "`@dataclass(frozen=True)`: no `__post_init__` or other dunder names, no "
                "decorated methods such as `@property`, field defaults that are literals "
                "or `field(default_factory=list)` and the like (not a lambda), and only "
                "such dataclasses as bases. Otherwise build the instance inside a function."
            )
    if in_annotation and not unproven_base:
        hint += (
            " Under `from __future__ import annotations` the check skips the annotations "
            "Python leaves unevaluated: on module variables, on variables of a class with "
            "no base, decorator or keyword, and on undecorated functions. Other classes, "
            "such as models, dataclasses, `NamedTuple` and `TypedDict`, can read theirs "
            "when the class is created."
        )
    return _diagnostic(
        code="SCAFFOLD_IMPORT_SIDE_EFFECT",
        path=f"{relative}:{unsafe_node.lineno}",
        message=message,
        hint=hint,
        parameters={
            "reason": reason,
            "construct": construct,
            "symbol": (
                _expression_root_name(
                    unsafe_node.func if isinstance(unsafe_node, ast.Call) else unsafe_node
                )
                if isinstance(unsafe_node, ast.expr)
                else None
            ),
            "expression_kind": type(unsafe_node).__name__,
            "line": unsafe_node.lineno,
            "module": relative,
            **extra,
        },
        severity=DiagnosticSeverity.ERROR,
        tags=_IMPORT_SAFETY_TAGS,
    )


def _calls_local_dataclass(root: Path, path: Path, node: ast.expr | ast.stmt) -> bool:
    """Whether *node* calls a dataclass defined in *path* or imported from a project module."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        return False
    return _defines_dataclass(root, path, node.func.id, follow_import=True)


def _defines_dataclass(root: Path, path: Path, name: str, *, follow_import: bool) -> bool:
    tree = _parsed_module(path)
    for statement in tree.body if tree is not None else ():
        if isinstance(statement, ast.ClassDef) and statement.name == name:
            return any(
                _expression_root_name(
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                in {"dataclass", "dataclasses"}
                for decorator in statement.decorator_list
            )
        if follow_import and isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                if (alias.asname or alias.name) != name:
                    continue
                _local, source = _project_local_import_module_path(
                    root, importing_path=path, module=statement.module, level=statement.level
                )
                return (
                    source is not None
                    and source.suffix == ".py"
                    and _defines_dataclass(root, source, alias.name, follow_import=False)
                )
    return False


def _is_zone_construction(node: ast.expr | ast.stmt) -> bool:
    """Whether *node* is itself a `ZoneInfo(...)` call."""
    if not isinstance(node, ast.Call):
        return False
    function = node.func
    while isinstance(function, ast.Attribute) and function.attr in {"no_cache", "from_file"}:
        function = function.value
    return (isinstance(function, ast.Name) and function.id == "ZoneInfo") or (
        isinstance(function, ast.Attribute) and function.attr == "ZoneInfo"
    )


def _unproven_base_diagnostic(
    relative: str,
    base: ast.ClassDef,
    obstacle: ast.expr | ast.stmt,
    dependents: int,
) -> ProjectDiagnostic:
    """Report a class that cannot be inherited from once, at its definition."""
    construct = (
        obstacle.name
        if isinstance(obstacle, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        else _construct_name(obstacle)
    )
    return _diagnostic(
        code="SCAFFOLD_IMPORT_SIDE_EFFECT",
        path=f"{relative}:{obstacle.lineno}",
        message=(
            f"`{construct}` keeps class `{base.name}` from being proven as a declarative "
            f"base, so the {dependents} {'class' if dependents == 1 else 'classes'} that "
            "inherit from it cannot be proven either."
        ),
        hint=(
            "Remove the subclass hook, class decorator, metaclass or unreviewed base "
            "from the class, or stop inheriting from it (for example by composition)."
        ),
        parameters={
            "reason": "unproven_base_definition",
            "construct": construct,
            "symbol": base.name,
            "expression_kind": type(obstacle).__name__,
            "line": obstacle.lineno,
            "module": relative,
            "dependent_classes": dependents,
        },
        severity=DiagnosticSeverity.ERROR,
        tags=_IMPORT_SAFETY_TAGS,
    )


_SCAN_SOURCE_ROOTS: ContextVar[dict[Path, tuple[Path, ...]] | None] = ContextVar(
    "_SCAN_SOURCE_ROOTS", default=None
)
_RUNNING_CAYU_PACKAGE_DIR: Path | None = None


@contextmanager
def _source_roots_scan_scope() -> Iterator[None]:
    """Share discovered source roots within one scan without caching across scans."""

    if _SCAN_SOURCE_ROOTS.get() is not None:
        yield
        return
    token = _SCAN_SOURCE_ROOTS.set({})
    try:
        yield
    finally:
        _SCAN_SOURCE_ROOTS.reset(token)


def _compute_scaffold_source_roots(root: Path) -> tuple[Path, ...]:
    from cayu.cli.project import _project_source_roots

    resolved_root = root.resolve()
    roots: list[Path] = []
    for source_root in _project_source_roots(root):
        try:
            relative = source_root.relative_to(resolved_root)
        except ValueError:
            continue
        roots.append(root / relative if relative != Path(".") else root)
    return tuple(roots) or (root,)


def _scaffold_source_roots(root: Path) -> tuple[Path, ...]:
    """Return ``root`` and configured/``src/`` source roots, preserving ``root``'s prefix."""

    cache = _SCAN_SOURCE_ROOTS.get()
    if cache is not None and root in cache:
        return cache[root]
    result = _compute_scaffold_source_roots(root)
    if cache is not None:
        cache[root] = result
    return result


def _source_root_for_path(root: Path, path: Path) -> Path:
    """Return the most specific source root in ``root`` that contains ``path``."""

    best = root
    best_depth = len(root.parts)
    for source_root in _scaffold_source_roots(root):
        if path.is_relative_to(source_root) and len(source_root.parts) >= best_depth:
            best = source_root
            best_depth = len(source_root.parts)
    return best


def _is_running_cayu_package(candidate: Path) -> bool:
    global _RUNNING_CAYU_PACKAGE_DIR
    if _RUNNING_CAYU_PACKAGE_DIR is None:
        import cayu

        cayu_file = getattr(cayu, "__file__", None)
        if not isinstance(cayu_file, str):
            return False
        try:
            _RUNNING_CAYU_PACKAGE_DIR = Path(cayu_file).resolve().parent
        except OSError:
            return False
    try:
        return candidate.resolve() == _RUNNING_CAYU_PACKAGE_DIR
    except OSError:
        return False


def _application_module_paths(root: Path, entry_targets: tuple[str, ...] = ()) -> tuple[Path, ...]:
    paths = {path for path in root.glob("*.py") if path.is_file() or path.is_symlink()}
    for source_root in _scaffold_source_roots(root):
        for relative in _APPLICATION_SOURCE_DIRECTORIES:
            package = source_root / relative
            if not package.is_dir() or package.is_symlink():
                continue
            paths.update(
                path for path in package.rglob("*.py") if path.is_file() or path.is_symlink()
            )
    # The modules Cayu loads are always scanned, whatever their names.
    entries = _entry_module_paths(root, (*_configured_entry_targets(root), *entry_targets))
    # pytest imports the root conftest.py and the application normally never
    # does, so a fixture there must not block the check. It is still scanned
    # when application source refers to it. A conftest.py inside an application
    # package stays a scan root: package auto-discovery can import it.
    conftests = {root / "conftest.py"} & (paths - entries)
    # A script run with `python -m` (it has an `if __name__ == "__main__":`
    # block) is skipped the same way while nothing in the application refers
    # to it. See _referenced_modules for what counts as a reference.
    scripts = {path for path in paths - entries - conftests if _is_script_module(path)}
    scripts -= _scripts_named_in_configuration(root, scripts)
    candidates = conftests | scripts
    paths = (paths - candidates) | entries
    paths |= _referenced_modules(root, paths, candidates)
    return tuple(sorted(paths, key=lambda path: path.relative_to(root).as_posix()))


def _is_script_module(path: Path) -> bool:
    if path.name == "__init__.py" or path.is_symlink() or not path.is_file():
        return False
    tree = _parsed_module(path)
    return tree is not None and any(
        isinstance(statement, ast.If) and _is_main_guard(statement.test) for statement in tree.body
    )


def _scripts_named_in_configuration(root: Path, scripts: set[Path]) -> set[Path]:
    """Scripts whose name appears in project configuration Cayu reads targets from."""
    if not scripts:
        return set()
    text = ""
    for name in ("pyproject.toml", "cayu-cloud.toml"):
        try:
            text += (root / name).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
    return {path for path in scripts if path.stem in text}


# Names through which source can import a module without naming it in an
# import statement. Any of them in scanned source keeps every script scanned.
_DYNAMIC_IMPORT_NAMES = frozenset(
    {
        "importlib",
        "import_module",
        "__import__",
        "pkgutil",
        "walk_packages",
        "iter_modules",
        "runpy",
        "run_module",
        "find_spec",
        "spec_from_file_location",
        "exec",
        "eval",
    }
)


def _uses_dynamic_import(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DYNAMIC_IMPORT_NAMES:
            return True
        if isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_IMPORT_NAMES:
            return True
        if isinstance(node, ast.alias) and node.name.split(".")[0] in _DYNAMIC_IMPORT_NAMES:
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in _DYNAMIC_IMPORT_NAMES
        ):
            return True
    return False


def _referenced_modules(root: Path, scanned: set[Path], candidates: set[Path]) -> set[Path]:
    """Return the *candidates* that *scanned* source refers to, directly or transitively.

    This is wider than the import-time dependency walk on purpose: an import
    inside a function body counts, because the factory body runs during the
    check, and so does any string that mentions ``conftest`` (importlib), or a
    script's module name. Any dynamic import machinery (``importlib``,
    ``pkgutil``, ``__import__``, ``exec``) keeps every script in the scan, since
    it can import one without naming it. The walk goes through every local
    module it reaches, not only the candidates, because a helper outside the
    application packages can import a conftest inside a function. Source it
    cannot read, or a walk past the module limit, keeps every candidate in the
    scan.
    """

    referenced: set[Path] = set()
    pending = list(scanned)
    seen: set[Path] = set()
    scripts = {candidate for candidate in candidates if candidate.name != "conftest.py"}
    while pending and candidates - referenced:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        # Python executes regular parent packages even for a dotted import or
        # an entry target. Namespace packages may have regular ancestors too.
        for parent in path.parents:
            if parent == root or not parent.is_relative_to(root):
                break
            initializer = parent / "__init__.py"
            if initializer.is_file() or initializer.is_symlink():
                pending.append(initializer)
        if path.is_dir() and not path.is_symlink():
            continue
        tree = (
            None
            if path.is_symlink() or len(seen) > _MAX_DECLARATION_MODULES
            else _parsed_module(path)
        )
        if tree is None:
            return set(candidates)
        local = _referenced_local_modules(root, path, tree)
        found = candidates & local
        strings = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        if any("conftest" in value for value in strings):
            found = set(candidates)
        if scripts and _uses_dynamic_import(tree):
            found |= scripts
        found |= {
            script for script in scripts - found if any(script.stem in value for value in strings)
        }
        pending.extend((local | found) - seen)
        referenced |= found
    return referenced


def _referenced_local_modules(root: Path, path: Path, tree: ast.Module) -> set[Path]:
    """Resolve every import statement in *tree*, at any depth, to local source."""

    modules: list[tuple[str | None, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append((node.module, node.level))
            modules.extend(
                (f"{node.module}.{alias.name}" if node.module else alias.name, node.level)
                for alias in node.names
            )
    found: set[Path] = set()
    for module, level in modules:
        _local, target = _project_local_import_module_path(
            root, importing_path=path, module=module, level=level
        )
        if target is not None:
            found.add(target)
    return found


def _configured_entry_targets(root: Path) -> tuple[str, ...]:
    """Return the ``[tool.cayu]`` factory targets ``cayu check`` and ``cayu doctor`` load."""

    try:
        document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return ()
    tool = document.get("tool")
    config = tool.get("cayu") if isinstance(tool, dict) else None
    if not isinstance(config, dict):
        return ()
    return tuple(
        value.strip()
        for key in ("factory", "service_factory")
        if isinstance(value := config.get(key), str)
    )


def _entry_module_paths(root: Path, targets: tuple[str, ...]) -> set[Path]:
    """Resolve entries or their executable ancestors without importing them."""

    paths: set[Path] = set()
    for target in targets:
        module = target.partition(":")[0]
        if not module or module.startswith("."):
            continue
        while module:
            _local, path = _project_local_import_module_path(
                root, importing_path=root, module=module, level=0
            )
            if path is not None and path.suffix == ".py" and path.is_relative_to(root):
                paths.add(path)
                break
            # A missing child still imports existing parents first. Retain the
            # nearest Python source; the declaration graph also walks its parents.
            module = module.rpartition(".")[0]
    return paths


def _import_time_import_from_nodes(node: ast.stmt) -> tuple[ast.ImportFrom, ...]:
    return tuple(
        item for item in _import_time_import_nodes(node) if isinstance(item, ast.ImportFrom)
    )


def _import_time_import_nodes(node: ast.stmt) -> tuple[ast.Import | ast.ImportFrom, ...]:
    imports: list[ast.Import | ast.ImportFrom] = []

    def add_suite(statements: list[ast.stmt]) -> None:
        for statement in statements:
            imports.extend(_import_time_import_nodes(statement))

    if isinstance(node, (ast.Import, ast.ImportFrom)):
        imports.append(node)
    elif isinstance(node, ast.ClassDef):
        add_suite(node.body)
    elif isinstance(node, ast.If):
        add_suite(node.orelse if _is_main_guard(node.test) else node.body + node.orelse)
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        add_suite(node.body)
        add_suite(node.orelse)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        add_suite(node.body)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        add_suite(node.body)
        for handler in node.handlers:
            add_suite(handler.body)
        add_suite(node.orelse)
        add_suite(node.finalbody)
    elif isinstance(node, ast.Match):
        for case in node.cases:
            add_suite(case.body)
    return tuple(imports)


def _project_local_import_from_is_declarative(
    root: Path,
    *,
    importing_path: Path,
    node: ast.ImportFrom,
) -> bool:
    is_project_local, module_path = _project_local_import_module_path(
        root,
        importing_path=importing_path,
        module=node.module,
        level=node.level,
    )
    if any(alias.name == "*" for alias in node.names):
        return False
    if not is_project_local:
        return True
    if module_path is None or module_path.is_symlink():
        return False
    if module_path.is_dir():
        # Namespace packages have no source-level exports. Every requested name
        # must resolve to an explicit child; the graph checks that child's source.
        return all(
            _project_local_import_module_path(
                root,
                importing_path=importing_path,
                module=f"{node.module}.{alias.name}" if node.module else alias.name,
                level=node.level,
            )[1]
            is not None
            for alias in node.names
        )
    if _module_may_bind_name(module_path, "__getattr__"):
        return False
    return all(alias.name != "*" for alias in node.names)


def _project_local_import_module_path(
    root: Path,
    *,
    importing_path: Path,
    module: str | None,
    level: int,
) -> tuple[bool, Path | None]:
    """Resolve local source or a namespace directory without importing it."""
    if level:
        base = _source_root_for_path(root, importing_path)
        relative = importing_path.relative_to(base)
        package_parts = relative.parent.parts
        parents = level - 1
        if parents > len(package_parts):
            return True, None
        prefix = package_parts[: len(package_parts) - parents]
        module_parts = () if module is None else tuple(module.split("."))
        parts = (*prefix, *module_parts)
        is_project_local = True
        search_roots: tuple[Path, ...] = (base,)
    else:
        if module is None:
            return False, None
        parts = tuple(module.split("."))
        is_project_local = _import_binding_is_project_local(root, (module, None))
        search_roots = _scaffold_source_roots(root)

    namespace_candidate: Path | None = None
    for source_root in search_roots:
        if (
            not level
            and parts
            and parts[0] == "cayu"
            and (source_root / "cayu").is_dir()
            and _is_running_cayu_package(source_root / "cayu")
        ):
            continue
        # A same-named module shadows a namespace directory and cannot contain
        # imported children. Do not prove paths that Python cannot traverse.
        for length in range(1, len(parts)):
            parent = source_root.joinpath(*parts[:length])
            initializer = parent / "__init__.py"
            if not (initializer.is_file() or initializer.is_symlink()) and (
                parent.with_suffix(".py").is_file() or parent.with_suffix(".py").is_symlink()
            ):
                return True, None
        candidate = source_root.joinpath(*parts)
        # Python prefers a regular package over a same-named module file.
        package_init = candidate / "__init__.py"
        if package_init.is_file() or package_init.is_symlink():
            return True, package_init
        module_file = candidate.with_suffix(".py")
        if module_file.is_file() or module_file.is_symlink():
            return True, module_file
        if (candidate.is_dir() or candidate.is_symlink()) and namespace_candidate is None:
            namespace_candidate = candidate
    if namespace_candidate is not None:
        return True, namespace_candidate
    return is_project_local, None


def _imported_module_binding(
    root: Path,
    path: Path,
    node: ast.ImportFrom,
    name: str,
    package: Path,
    trees: Mapping[Path, ast.Module],
) -> _DeclarativeBinding | None:
    """Bind ``from package import module`` to that project module's source.

    Python returns the package's own attribute when its initializer binds the
    name, so the submodule is the binding only when the initializer cannot.
    """
    module = f"{node.module}.{name}" if node.module else name
    _local, target = _project_local_import_module_path(
        root, importing_path=path, module=module, level=node.level
    )
    if target is None or target.suffix != ".py" or target not in trees:
        return None
    if package.suffix == ".py" and _module_may_bind_name(package, name):
        return None
    return _DeclarativeBinding(node.lineno, kind="module", module_path=target)


# Reading these from a compiled pattern returns its source data.
_PATTERN_ATTRIBUTES = frozenset({"pattern", "flags", "groups", "groupindex"})


def _compiled_pattern_call(
    call: ast.Call,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
) -> bool:
    function = call.func
    return (
        isinstance(function, ast.Attribute)
        and function.attr == "compile"
        and isinstance(function.value, ast.Name)
        and function.value.id not in rebound
        and imports.get(function.value.id) == ("re", None)
    )


def _module_attribute_is_declarative(
    attribute: ast.Attribute, proofs: Mapping[str, _DeclarativeBinding]
) -> bool:
    """A read of an already-bound name, or source data of a compiled pattern.

    A project module's attribute is a plain dictionary lookup: the module is in
    the import graph, so every statement that binds the name is proven on its
    own, and a module ``__getattr__`` hook is itself a finding.
    """
    if not isinstance(attribute.value, ast.Name):
        return False
    proof = proofs.get(attribute.value.id)
    if proof is None or proof.line >= attribute.lineno:
        return False
    if proof.kind == "pattern":
        return attribute.attr in _PATTERN_ATTRIBUTES
    return (
        proof.kind == "module"
        and proof.module_path is not None
        and not attribute.attr.startswith("__")
        and _module_may_bind_name(proof.module_path, attribute.attr)
    )


def _plain_frozen_dataclass(
    node: ast.ClassDef,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proven: Mapping[str, _DeclarativeBinding],
) -> bool:
    """Whether constructing *node* only stores its arguments.

    The generated ``__init__`` of a frozen dataclass assigns each field with
    ``object.__setattr__`` and calls ``__post_init__`` if one exists. With no
    dunder names, no decorated methods, no factory but a builtin collection and
    only plain frozen dataclass bases, nothing else runs, also when a set or
    dict calls the generated ``__hash__`` or ``__eq__``.
    """
    if len(node.decorator_list) != 1 or node.keywords:
        return False
    decorator = node.decorator_list[0]
    if not (
        isinstance(decorator, ast.Call)
        and _dataclass_decorator_is_declarative(decorator, imports, rebound, root)
        and any(
            keyword.arg == "frozen"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in decorator.keywords
        )
    ):
        return False
    for base in node.bases:
        proof = proven.get(base.id) if isinstance(base, ast.Name) else None
        if proof is None or not proof.plain_frozen_dataclass or proof.line >= node.lineno:
            return False
    for statement in node.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A decorator can turn a method into a descriptor (`@property`) that the
            # generated __hash__, __eq__ or __repr__ would run on a field read.
            if statement.name.startswith("__") or statement.decorator_list:
                return False
            continue
        if isinstance(statement, (ast.AnnAssign, ast.Assign)):
            # A field named like a hook (`__post_init__: Any = None`) is still a hook.
            if any(
                name.startswith("__")
                for name in _scope_rebound_names([statement], include_imports=True)
            ):
                return False
            value = statement.value
            if value is None or _declaration_value_is_inert(value, proven):
                continue
            if isinstance(value, ast.Call) and _dataclass_field_is_declarative(
                value, import_bindings=imports, rebound_names=rebound
            ):
                # A lambda factory runs its body each time an instance is created.
                if any(
                    keyword.arg == "default_factory" and isinstance(keyword.value, ast.Lambda)
                    for keyword in value.keywords
                ):
                    return False
                continue
        return False
    return True


def _module_may_bind_name(path: Path, name: str) -> bool:
    tree = _parsed_module(path)
    return tree is not None and any(
        _import_time_statement_may_bind_name(node, name) for node in tree.body
    )


def _import_time_statement_may_bind_name(node: ast.stmt, name: str) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name == name or any(
            _expression_may_bind_name(expression, name)
            for expression in (
                *node.decorator_list,
                *node.args.defaults,
                *node.args.kw_defaults,
            )
        )
    if isinstance(node, ast.ClassDef):
        return node.name == name or any(
            _expression_may_bind_name(expression, name)
            for expression in (
                *node.decorator_list,
                *node.bases,
                *(keyword.value for keyword in node.keywords),
            )
        )
    if isinstance(node, ast.Assign):
        return any(
            _assignment_target_binds_name(target, name) for target in node.targets
        ) or _expression_may_bind_name(node.value, name)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return _assignment_target_binds_name(node.target, name) or _expression_may_bind_name(
            node.value, name
        )
    if isinstance(node, ast.Import):
        return any((alias.asname or alias.name.partition(".")[0]) == name for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return any(
            alias.name != "*" and (alias.asname or alias.name) == name for alias in node.names
        )
    if isinstance(node, ast.Expr):
        return _expression_may_bind_name(node.value, name)

    suites: list[list[ast.stmt]] = []
    binds_in_header = False
    if isinstance(node, ast.If):
        binds_in_header = _expression_may_bind_name(node.test, name)
        suites.extend((node.body, node.orelse))
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        binds_in_header = _assignment_target_binds_name(
            node.target, name
        ) or _expression_may_bind_name(node.iter, name)
        suites.extend((node.body, node.orelse))
    elif isinstance(node, ast.While):
        binds_in_header = _expression_may_bind_name(node.test, name)
        suites.extend((node.body, node.orelse))
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        binds_in_header = any(
            _expression_may_bind_name(item.context_expr, name)
            or (
                item.optional_vars is not None
                and _assignment_target_binds_name(item.optional_vars, name)
            )
            for item in node.items
        )
        suites.append(node.body)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        suites.append(node.body)
        suites.extend(handler.body for handler in node.handlers)
        suites.extend((node.orelse, node.finalbody))
    elif isinstance(node, ast.Match):
        binds_in_header = _expression_may_bind_name(node.subject, name) or any(
            _match_pattern_may_bind_name(case.pattern, name)
            or _expression_may_bind_name(case.guard, name)
            for case in node.cases
        )
        suites.extend(case.body for case in node.cases)
    else:
        binds_in_header = _expression_may_bind_name(node, name)
    return binds_in_header or any(
        _import_time_statement_may_bind_name(statement, name)
        for suite in suites
        for statement in suite
    )


def _expression_may_bind_name(expression: ast.AST | None, name: str) -> bool:
    return expression is not None and any(
        isinstance(node, ast.NamedExpr) and _assignment_target_binds_name(node.target, name)
        for node in ast.walk(expression)
    )


def _match_pattern_may_bind_name(pattern: ast.pattern, name: str) -> bool:
    return any(
        isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name == name
        for node in ast.walk(pattern)
    )


def _assignment_target_binds_name(target: ast.expr, name: str) -> bool:
    return any(
        isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == name
        for node in ast.walk(target)
    )


@dataclass(frozen=True)
class _DeclarativeBinding:
    line: int
    kind: Literal[
        "class",
        "model",
        "table",
        "enum",
        "literal",
        "data",
        "annotation",
        "function",
        "pattern",
        "path",
        "module",
    ] = "class"
    enum_members: frozenset[str] | None = None
    metadata_shape: Literal["str", "tuple"] | None = None
    # The value of a numeric literal constant, for bounded arithmetic on it.
    number: int | float | None = None
    # Pydantic rebinds inherited serializers to undecorated overrides.
    serializer_methods: frozenset[str] = frozenset()
    unproven_method_returns: frozenset[str] = frozenset()
    # A project module bound by `from package import module` or `import a.b as m`.
    module_path: Path | None = None
    # A plain `@dataclass(frozen=True)` whose generated __init__ only stores its
    # arguments, so constructing one at import runs no application code.
    plain_frozen_dataclass: bool = False


def _is_pydantic_base(
    base: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    bases: Mapping[str, _DeclarativeBinding],
) -> bool:
    return isinstance(base, ast.Name) and (
        imports.get(base.id) == ("pydantic", "BaseModel")
        or (base.id in bases and bases[base.id].kind == "model")
    )


# SQLAlchemy declarative models, the shape `cayu new --with app-database` generates. Declaring
# one registers its table and mapper in its base's metadata and registry, in memory; nothing
# connects or reads configuration. Only these shapes are proven: a base whose body sets at most
# `metadata = MetaData(...)` and `type_annotation_map = {...}`, plain mixins of columns, and
# models whose bodies hold `__tablename__`, `__table_args__` of literal constraints, and
# `Mapped[...]` columns built from the types and helpers below with literal arguments. Mapper
# options and any other call stay unproven.
_SQLALCHEMY_BASE = ("sqlalchemy.orm", "DeclarativeBase")
_SQLALCHEMY_COLUMN_TYPES = frozenset(
    ("sqlalchemy", name)
    for name in (
        "ARRAY",
        "BigInteger",
        "Boolean",
        "Date",
        "DateTime",
        "Float",
        "Integer",
        "Interval",
        "JSON",
        "LargeBinary",
        "Numeric",
        "SmallInteger",
        "String",
        "Text",
        "Time",
        "Uuid",
    )
) | frozenset(
    ("sqlalchemy.dialects.postgresql", name)
    for name in (
        "ARRAY",
        "BYTEA",
        "CIDR",
        "INET",
        "INTERVAL",
        "JSON",
        "JSONB",
        "MACADDR",
        "TIMESTAMP",
        "TSVECTOR",
        "UUID",
    )
)
_SQLALCHEMY_CONSTRAINTS = frozenset(
    ("sqlalchemy", name)
    for name in ("CheckConstraint", "ForeignKeyConstraint", "Index", "UniqueConstraint")
)
# Methods SQLAlchemy never calls while it declares a class. Any other dunder or `_sa_` name may
# be a declaration hook (`__table_cls__`, `__mapper_cls__`, `__declare_first__`, ...).
_SQLALCHEMY_INERT_DUNDERS = frozenset({"__repr__", "__str__"})
# Class attributes SQLAlchemy reads while it declares a base or model; a method by one of these
# names could run then.
_SQLALCHEMY_DECLARATION_ATTRIBUTES = frozenset({"metadata", "registry", "type_annotation_map"})
# `func.now()` and the like, which the database evaluates for a server default.
_SQLALCHEMY_SERVER_FUNCTIONS = frozenset({"current_timestamp", "now"})
# Column options that may hold such a SQL function: the database evaluates it on insert or
# update, and building the expression at import runs nothing.
_SQLALCHEMY_SQL_DEFAULTS = frozenset({"default", "onupdate", "server_default", "server_onupdate"})


def _is_sqlalchemy_base(
    base: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    bases: Mapping[str, _DeclarativeBinding],
) -> bool:
    return isinstance(base, ast.Name) and (
        imports.get(base.id) == _SQLALCHEMY_BASE
        or (base.id in bases and bases[base.id].kind == "table")
    )


def _sqlalchemy_mapped_annotation(
    annotation: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> ast.Subscript | None:
    """`Mapped[...]`, written out or as the string a postponed annotation leaves."""

    if isinstance(annotation, ast.Constant):
        parsed = _string_annotation(annotation)
        if parsed is None:
            return None
        annotation = parsed
    if isinstance(annotation, ast.Subscript) and _trusted_symbol(
        annotation.value, imports, rebound, root
    ) == ("sqlalchemy.orm", "Mapped"):
        return annotation
    return None


def _is_sqlalchemy_mixin(
    definition: ast.ClassDef,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> bool:
    """A plain class, with no bases, that declares `Mapped[...]` columns for models to share.

    Its body is then held to the same rules as a model's, so it brings no declaration hook.
    """

    return (
        not definition.bases
        and not definition.keywords
        and not definition.decorator_list
        and any(
            isinstance(statement, ast.AnnAssign)
            and _sqlalchemy_mapped_annotation(statement.annotation, imports, rebound, root)
            is not None
            for statement in definition.body
        )
    )


def _sqlalchemy_type_is_declarative(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    """A reviewed column type, or one built from literals and other reviewed types."""

    if _sqlalchemy_symbol(value, imports, rebound, root) in _SQLALCHEMY_COLUMN_TYPES:
        return True
    if not _sqlalchemy_call_is(value, _SQLALCHEMY_COLUMN_TYPES, imports, rebound, root):
        return False
    assert isinstance(value, ast.Call)
    return all(
        _declaration_value_is_inert(argument, proofs)
        or _sqlalchemy_type_is_declarative(argument, imports, rebound, root, proofs)
        for argument in value.args
    ) and all(
        keyword.arg is not None and _declaration_value_is_inert(keyword.value, proofs)
        for keyword in value.keywords
    )


def _sqlalchemy_metadata_is_declarative(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    """`MetaData(...)` of literal options; the naming convention may be a constant of data."""

    if not _sqlalchemy_call_is(
        value, frozenset({("sqlalchemy", "MetaData")}), imports, rebound, root
    ):
        return False
    assert isinstance(value, ast.Call)

    def naming_constant(expression: ast.expr) -> bool:
        if not isinstance(expression, ast.Name):
            return False
        proof = proofs.get(expression.id)
        return proof is not None and proof.kind == "data" and proof.line < expression.lineno

    return all(_declaration_value_is_inert(argument, proofs) for argument in value.args) and all(
        keyword.arg is not None
        and (
            _declaration_value_is_inert(keyword.value, proofs)
            or (keyword.arg == "naming_convention" and naming_constant(keyword.value))
        )
        for keyword in value.keywords
    )


def _sqlalchemy_type_map_is_declarative(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    """`type_annotation_map = {dict[str, Any]: JSONB, ...}`: annotations to reviewed types."""

    return isinstance(value, ast.Dict) and all(
        key is not None
        and _pydantic_annotation_is_declarative(
            key,
            import_bindings=imports,
            rebound_names=rebound,
            project_root=root,
            declarative_bases=proofs,
            allow_forward_references=False,
        )
        and _sqlalchemy_type_is_declarative(item, imports, rebound, root, proofs)
        for key, item in zip(value.keys, value.values, strict=True)
    )


def _sqlalchemy_arguments_are_literal(
    call: ast.Call, proofs: Mapping[str, _DeclarativeBinding]
) -> bool:
    return all(_declaration_value_is_inert(argument, proofs) for argument in call.args) and all(
        keyword.arg is not None and _declaration_value_is_inert(keyword.value, proofs)
        for keyword in call.keywords
    )


def _sqlalchemy_symbol(
    expression: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> tuple[str, str | None] | None:
    """`_trusted_symbol`, plus `postgresql.JSONB` after `from sqlalchemy.dialects import postgresql`."""

    symbol = _trusted_symbol(expression, imports, rebound, root)
    if symbol is not None or not (
        isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name)
    ):
        return symbol
    name = expression.value.id
    module, imported = imports.get(name, ("", None))
    if (
        imported is None
        or name in rebound
        or not module.startswith("sqlalchemy")
        or _import_binding_is_project_local(root, (module, imported))
    ):
        return None
    return (f"{module}.{imported}", expression.attr)


def _sqlalchemy_call_is(
    call: ast.expr,
    symbols: frozenset[tuple[str, str]],
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> bool:
    return (
        isinstance(call, ast.Call)
        and _sqlalchemy_symbol(call.func, imports, rebound, root) in symbols
    )


def _sqlalchemy_column_is_declarative(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    """`mapped_column(...)` of reviewed column types and foreign keys, with literal options."""

    if not _sqlalchemy_call_is(
        value, frozenset({("sqlalchemy.orm", "mapped_column")}), imports, rebound, root
    ):
        return False
    assert isinstance(value, ast.Call)
    for argument in value.args:
        if _sqlalchemy_call_is(
            argument, frozenset({("sqlalchemy", "ForeignKey")}), imports, rebound, root
        ):
            assert isinstance(argument, ast.Call)
            if not _sqlalchemy_arguments_are_literal(argument, proofs):
                return False
        elif not _sqlalchemy_type_is_declarative(argument, imports, rebound, root, proofs):
            return False
    for keyword in value.keywords:
        if keyword.arg is None:
            return False
        server_function = keyword.value
        if (
            keyword.arg in _SQLALCHEMY_SQL_DEFAULTS
            and isinstance(server_function, ast.Call)
            and not server_function.args
            and not server_function.keywords
            and isinstance(server_function.func, ast.Attribute)
            and server_function.func.attr in _SQLALCHEMY_SERVER_FUNCTIONS
            and _trusted_symbol(server_function.func.value, imports, rebound, root)
            == ("sqlalchemy", "func")
        ):
            continue
        if not _declaration_value_is_inert(keyword.value, proofs):
            return False
    return True


def _sqlalchemy_table_args_are_declarative(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    """Literal constraints, optionally followed by a literal options dictionary."""

    if isinstance(value, ast.Dict):
        return _literal_collection_is_data_only(value)
    if not isinstance(value, ast.Tuple):
        return False
    constraints = value.elts
    if constraints and isinstance(constraints[-1], ast.Dict):
        if not _literal_collection_is_data_only(constraints[-1]):
            return False
        constraints = constraints[:-1]
    return all(
        _sqlalchemy_call_is(item, _SQLALCHEMY_CONSTRAINTS, imports, rebound, root)
        and isinstance(item, ast.Call)
        and _sqlalchemy_arguments_are_literal(item, proofs)
        for item in constraints
    )


def _sqlalchemy_model_obstacle(
    definition: ast.ClassDef,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    project_root: Path,
    declarative_bases: Mapping[str, _DeclarativeBinding],
) -> tuple[ast.expr | ast.stmt | None, frozenset[ast.expr]]:
    """What keeps a SQLAlchemy model unproven, else the namespace values it declares."""

    for base in definition.bases:
        if not _is_sqlalchemy_base(base, import_bindings, declarative_bases):
            return base, frozenset()
    if definition.keywords:
        return definition.keywords[0].value, frozenset()
    declares_base = any(
        isinstance(base, ast.Name) and import_bindings.get(base.id) == _SQLALCHEMY_BASE
        for base in definition.bases
    )
    class_bindings = _scope_rebound_names(definition.body, include_imports=True)
    scope = rebound_names | class_bindings
    proofs = {
        name: proof for name, proof in declarative_bases.items() if name not in class_bindings
    }
    values: set[ast.expr] = set()
    for statement in definition.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A decorator can turn a method into a descriptor SQLAlchemy runs while it reads
            # the class, such as `@classmethod` over `@property`.
            if statement.decorator_list:
                return statement.decorator_list[0], frozenset()
            if (
                (
                    statement.name.startswith("__")
                    and statement.name not in _SQLALCHEMY_INERT_DUNDERS
                )
                or statement.name.startswith("_sa_")
                or statement.name in _SQLALCHEMY_DECLARATION_ATTRIBUTES
            ):
                return statement, frozenset()
            continue
        if isinstance(statement, ast.Pass):
            continue
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            name, value = statement.targets[0].id, statement.value
            if name == "__tablename__" and (
                isinstance(value, ast.Constant) and isinstance(value.value, str)
            ):
                continue
            if name == "__table_args__" and _sqlalchemy_table_args_are_declarative(
                value, import_bindings, scope, project_root, proofs
            ):
                values.add(value)
                values.update(_evaluated_calls(value))
                continue
            if (
                name == "metadata"
                and declares_base
                and _sqlalchemy_metadata_is_declarative(
                    value, import_bindings, scope, project_root, proofs
                )
            ):
                values.add(value)
                continue
            if (
                name == "type_annotation_map"
                and declares_base
                and _sqlalchemy_type_map_is_declarative(
                    value, import_bindings, scope, project_root, proofs
                )
            ):
                values.add(value)
                values.update(_evaluated_calls(value))
                continue
            return value, frozenset()
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            annotation = statement.annotation
            mapped = _sqlalchemy_mapped_annotation(annotation, import_bindings, scope, project_root)
            if not (
                mapped is not None
                and _pydantic_annotation_is_declarative(
                    mapped.slice,
                    import_bindings=import_bindings,
                    rebound_names=scope,
                    project_root=project_root,
                    declarative_bases=proofs,
                )
            ):
                return annotation, frozenset()
            if statement.value is None:
                continue
            if not _sqlalchemy_column_is_declarative(
                statement.value, import_bindings, scope, project_root, proofs
            ):
                # Name the call the proof can't follow, such as a computed default.
                return next(
                    (
                        call
                        for call in _evaluated_calls(statement.value)
                        if not (
                            _trusted_symbol(call.func, import_bindings, scope, project_root)
                            or ("",)
                        )[0].startswith("sqlalchemy")
                    ),
                    statement.value,
                ), frozenset()
            values.update(_evaluated_calls(statement.value))
            continue
        return statement, frozenset()
    return None, frozenset(values)


def _trusted_symbol(
    expression: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> tuple[str, str | None] | None:
    if isinstance(expression, ast.Name):
        name = expression.id
        binding = imports.get(name)
    elif isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
        name = expression.value.id
        module, symbol = imports.get(name, ("", None))
        binding = (module, expression.attr) if symbol is None else None
    else:
        return None
    if name in rebound or binding is None or _import_binding_is_project_local(root, binding):
        return None
    return binding


_STDLIB_VALUE_CONSTRUCTORS = frozenset(
    {
        ("datetime", "datetime"),
        ("datetime", "date"),
        ("datetime", "timedelta"),
        ("decimal", "Decimal"),
    }
)


_RETRY_POLICY_FIELDS = frozenset(
    {
        "max_attempts",
        "max_unknown_attempts",
        "initial_delay_s",
        "max_delay_s",
        "max_retry_elapsed_s",
        "backoff_multiplier",
        "jitter_s",
        "retry_on_status_codes",
        "retry_on_timeout",
        "retry_on_connection_error",
        "retry_on_rate_limit",
        "retry_on_error_codes",
    }
)
_RETRY_ERROR_CODE_FIELDS = frozenset({"code", "status_code"})
_TASK_RETRY_BUDGET_FIELDS = frozenset({"max_attempts", "max_elapsed_seconds"})
_TASK_RETRY_POLICY_FIELDS = frozenset(
    {
        "max_attempts",
        "max_elapsed_seconds",
        "max_total_tokens",
        "max_estimated_cost",
        "cost_currency",
        "initial_backoff_seconds",
        "backoff_multiplier",
        "max_backoff_seconds",
    }
)
_RUN_LIMITS_FIELDS = frozenset(
    {
        "max_input_tokens",
        "max_output_tokens",
        "max_total_tokens",
        "max_tool_calls",
        "max_elapsed_seconds",
        "scope",
        "on_limit",
        "finish_reserve_seconds",
    }
)
_TASK_TYPE_SPEC_FIELDS = frozenset(
    {"name", "description", "agent_name", "input_schema", "creation"}
)
_RESOLUTION_ACTOR_FIELDS = frozenset({"subject", "tenant", "source", "claims"})
_RESOLUTION_ACTOR_SOURCE_IMPORTS = frozenset(
    {
        ("cayu.approvals", "ResolutionActorSource"),
        ("cayu.approvals.actors", "ResolutionActorSource"),
    }
)
_RESOLUTION_ACTOR_SOURCE_MEMBERS = frozenset({"HTTP_AUTH", "REQUEST", "SYSTEM"})
_TASK_RETRY_BUDGET_IMPORTS = frozenset(
    {("cayu.tasks", "TaskRetryBudget"), ("cayu.tasks.retry_budgets", "TaskRetryBudget")}
)
_SHARED_DATABASE_IMPORTS = frozenset(
    {
        ("cayu.app_database", "SharedDatabase"),
        ("cayu.app_database.database", "SharedDatabase"),
    }
)
# Cayu's own configuration models, by public import path. Validating literal
# keyword values runs only their pure validators. A field added to one of these
# models has to be reviewed here before the check admits it.
_CAYU_CONFIGURATION_MODELS: Mapping[tuple[str, str | None], frozenset[str]] = {
    ("cayu.providers", "RetryPolicy"): _RETRY_POLICY_FIELDS,
    ("cayu.providers.retry_policy", "RetryPolicy"): _RETRY_POLICY_FIELDS,
    ("cayu.providers", "RetryErrorCode"): _RETRY_ERROR_CODE_FIELDS,
    ("cayu.providers.retry_policy", "RetryErrorCode"): _RETRY_ERROR_CODE_FIELDS,
    **dict.fromkeys(_TASK_RETRY_BUDGET_IMPORTS, _TASK_RETRY_BUDGET_FIELDS),
    ("cayu.tasks", "TaskRetryPolicy"): _TASK_RETRY_POLICY_FIELDS,
    ("cayu.tasks.records", "TaskRetryPolicy"): _TASK_RETRY_POLICY_FIELDS,
    ("cayu.tasks", "TaskTypeSpec"): _TASK_TYPE_SPEC_FIELDS,
    ("cayu.tasks.types", "TaskTypeSpec"): _TASK_TYPE_SPEC_FIELDS,
    ("cayu.approvals", "ResolutionActor"): _RESOLUTION_ACTOR_FIELDS,
    ("cayu.approvals.actors", "ResolutionActor"): _RESOLUTION_ACTOR_FIELDS,
    ("cayu.budgets", "RunLimits"): _RUN_LIMITS_FIELDS,
    ("cayu.budgets.run_limits", "RunLimits"): _RUN_LIMITS_FIELDS,
}

# Pure pathlib classes, path-computing methods, and data-only properties.
_PATH_CONSTRUCTORS = frozenset(
    {
        ("pathlib", "Path"),
        ("pathlib", "PurePath"),
        ("pathlib", "PurePosixPath"),
        ("pathlib", "PureWindowsPath"),
    }
)
_PATH_SINGLE_DATA_ARG_METHODS = frozenset({"with_name", "with_suffix", "with_stem"})
_PATH_COMPUTING_METHODS = _PATH_SINGLE_DATA_ARG_METHODS | frozenset(
    {"joinpath", "relative_to", "resolve"}
)
_PATH_DATA_ATTRIBUTES = frozenset(
    {"anchor", "drive", "name", "parts", "root", "stem", "suffix", "suffixes"}
)
_MODULE_DATA_ATTRIBUTES = frozenset({"__doc__", "__file__", "__name__", "__package__"})

# Proves whether an expression computes plain data in the current scope.
_DataExpr = Callable[[ast.expr], bool]


def _default_data_expr(
    expression: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    return _declaration_value_is_inert(expression, proofs) or (
        isinstance(expression, ast.Name)
        and expression.id in _MODULE_DATA_ATTRIBUTES
        and expression.id not in rebound
        and expression.id not in imports
    )


def _path_expression_is_inert(
    expression: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding] = {},
    data_expr: _DataExpr | None = None,
) -> bool:
    """Whether *expression* computes a ``pathlib.Path`` without reading or writing files."""

    def is_data(item: ast.expr) -> bool:
        return (data_expr is not None and data_expr(item)) or _default_data_expr(
            item, imports, rebound, proofs
        )

    def is_path(item: ast.expr) -> bool:
        return _path_expression_is_inert(item, imports, rebound, root, proofs, data_expr)

    def is_part(item: ast.expr) -> bool:
        return is_data(item) or _path_derived_value_is_inert(
            item, imports, rebound, root, proofs, data_expr
        )

    if isinstance(expression, ast.Name):
        proof = proofs.get(expression.id)
        return proof is not None and proof.kind == "path" and proof.line < expression.lineno
    if (
        isinstance(expression, ast.Call)
        and _trusted_symbol(expression.func, imports, rebound, root) in _PATH_CONSTRUCTORS
    ):
        return (
            not expression.keywords
            and not any(isinstance(arg, ast.Starred) for arg in expression.args)
            and all(is_part(arg) for arg in expression.args)
        )
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Div):
        left_path = is_path(expression.left)
        right_path = is_path(expression.right)
        return (left_path and is_part(expression.right)) or (
            right_path and is_part(expression.left)
        )
    if isinstance(expression, ast.Attribute) and expression.attr == "parent":
        return is_path(expression.value)
    if (
        isinstance(expression, ast.Subscript)
        and isinstance(expression.value, ast.Attribute)
        and expression.value.attr == "parents"
        and is_path(expression.value.value)
    ):
        return not isinstance(expression.slice, ast.Slice) and is_data(expression.slice)
    if (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Attribute)
        and expression.func.attr in _PATH_COMPUTING_METHODS
        and is_path(expression.func.value)
    ):
        if any(isinstance(arg, ast.Starred) for arg in expression.args) or any(
            keyword.arg is None for keyword in expression.keywords
        ):
            return False
        method = expression.func.attr
        if method == "resolve":
            return (
                len(expression.args) + len(expression.keywords) <= 1
                and all(is_data(arg) for arg in expression.args)
                and all(
                    keyword.arg == "strict" and is_data(keyword.value)
                    for keyword in expression.keywords
                )
            )
        if method in _PATH_SINGLE_DATA_ARG_METHODS:
            expected_kw = method.removeprefix("with_")
            return (
                len(expression.args) + len(expression.keywords) == 1
                and all(is_part(arg) for arg in expression.args)
                and all(
                    keyword.arg == expected_kw and is_part(keyword.value)
                    for keyword in expression.keywords
                )
            )
        if method == "joinpath":
            return not expression.keywords and all(is_part(arg) for arg in expression.args)
        if method == "relative_to":
            return (
                len(expression.args) >= 1
                and all(is_part(arg) for arg in expression.args)
                and all(
                    keyword.arg == "walk_up" and is_data(keyword.value)
                    for keyword in expression.keywords
                )
            )
    return False


def _unsafe_path_call_argument(
    call: ast.Call,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    data_expr: _DataExpr | None,
) -> ast.expr | None:
    """Return the failing argument of a trusted ``Path(...)`` call, or None."""
    if _trusted_symbol(call.func, imports, rebound, root) not in _PATH_CONSTRUCTORS:
        return None
    for keyword in call.keywords:
        return keyword.value if keyword.arg is None else call

    def is_part(item: ast.expr) -> bool:
        return (
            (data_expr is not None and data_expr(item))
            or _default_data_expr(item, imports, rebound, proofs)
            or _path_derived_value_is_inert(item, imports, rebound, root, proofs, data_expr)
        )

    for arg in call.args:
        if isinstance(arg, ast.Starred):
            return arg.value
        if not is_part(arg):
            return _narrow_unproven_data(arg, is_part)
    return None


def _slice_is_data(node: ast.expr, is_data: _DataExpr) -> bool:
    if isinstance(node, ast.Slice):
        return all(part is None or is_data(part) for part in (node.lower, node.upper, node.step))
    return is_data(node)


def _path_derived_value_is_inert(
    expression: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding] = {},
    data_expr: _DataExpr | None = None,
) -> bool:
    """Whether *expression* is a pure ``Path`` or a read-only property derived from one."""
    if _path_expression_is_inert(expression, imports, rebound, root, proofs, data_expr):
        return True

    def is_data(item: ast.expr) -> bool:
        return (data_expr is not None and data_expr(item)) or _default_data_expr(
            item, imports, rebound, proofs
        )

    if (
        isinstance(expression, ast.Attribute)
        and expression.attr in (_PATH_DATA_ATTRIBUTES | {"parents"})
        and _path_expression_is_inert(expression.value, imports, rebound, root, proofs, data_expr)
    ):
        return True
    if (
        isinstance(expression, ast.Subscript)
        and isinstance(expression.value, ast.Attribute)
        and expression.value.attr == "parents"
        and _path_expression_is_inert(
            expression.value.value, imports, rebound, root, proofs, data_expr
        )
    ):
        return _slice_is_data(expression.slice, is_data)
    if (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == "str"
        and "str" not in imports
        and "str" not in rebound
        and len(expression.args) == 1
        and not expression.keywords
        and _path_expression_is_inert(expression.args[0], imports, rebound, root, proofs, data_expr)
    ):
        return True
    return (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Attribute)
        and expression.func.attr == "as_posix"
        and not expression.args
        and not expression.keywords
        and _path_expression_is_inert(
            expression.func.value, imports, rebound, root, proofs, data_expr
        )
    )


def _stdlib_value_is_inert(
    expression: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding] = {},
    data_expr: _DataExpr | None = None,
) -> bool:
    """Admit a standard-library value built from literals or pure paths; no descriptor hooks."""
    if _path_derived_value_is_inert(expression, imports, rebound, root, proofs, data_expr):
        return True
    if not isinstance(expression, ast.Call):
        return False
    call = expression
    binding = _trusted_symbol(call.func, imports, rebound, root)
    if binding in {("datetime", "datetime"), ("datetime", "date")}:
        # A fixed instant such as datetime(1970, 1, 1, tzinfo=UTC).
        fields = ("year", "month", "day") + (
            ("hour", "minute", "second", "microsecond") if binding[1] == "datetime" else ()
        )
        return (
            len(call.args) <= len(fields)
            and all(isinstance(arg, ast.Constant) and type(arg.value) is int for arg in call.args)
            and all(
                (
                    keyword.arg in fields[len(call.args) :]
                    and isinstance(keyword.value, ast.Constant)
                    and type(keyword.value.value) is int
                )
                or (
                    binding[1] == "datetime"
                    and keyword.arg == "tzinfo"
                    and (
                        _trusted_symbol(keyword.value, imports, rebound, root)
                        == ("datetime", "UTC")
                        or (
                            isinstance(keyword.value, ast.Attribute)
                            and keyword.value.attr == "utc"
                            and _trusted_symbol(keyword.value.value, imports, rebound, root)
                            == ("datetime", "timezone")
                        )
                    )
                )
                for keyword in call.keywords
            )
        )
    if binding == ("decimal", "Decimal"):
        # A literal amount such as Decimal("3"); a context or float stays unproven.
        return (
            len(call.args) == 1
            and not call.keywords
            and isinstance(call.args[0], ast.Constant)
            and type(call.args[0].value) in {str, int}
        )
    if binding == ("datetime", "timedelta"):
        return (
            len(call.args) <= 3
            and all(
                isinstance(arg, ast.Constant) and type(arg.value) in {int, float}
                for arg in call.args
            )
            and all(
                keyword.arg
                in {"days", "seconds", "microseconds", "milliseconds", "minutes", "hours", "weeks"}
                and isinstance(keyword.value, ast.Constant)
                and type(keyword.value.value) in {int, float}
                for keyword in call.keywords
            )
        )
    return False


def _narrow_unproven_data(
    value: ast.expr,
    is_inert: _DataExpr,
) -> ast.expr:
    """Return the innermost sub-expression of *value* that *is_inert* refuses."""
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        for item in value.elts:
            target = item.value if isinstance(item, ast.Starred) else item
            if not is_inert(target):
                return _narrow_unproven_data(target, is_inert)
        return value
    if isinstance(value, ast.Dict):
        for key, item in zip(value.keys, value.values, strict=True):
            if key is None:
                return _narrow_unproven_data(item, is_inert) if not is_inert(item) else item
            if not is_inert(key):
                return _narrow_unproven_data(key, is_inert)
            if not is_inert(item):
                return _narrow_unproven_data(item, is_inert)
        return value
    if isinstance(value, ast.JoinedStr):
        for part in value.values:
            if isinstance(part, ast.FormattedValue):
                if not is_inert(part.value):
                    return _narrow_unproven_data(part.value, is_inert)
                if part.format_spec is not None and not (
                    isinstance(part.format_spec, ast.JoinedStr)
                    and all(isinstance(item, ast.Constant) for item in part.format_spec.values)
                ):
                    return part.format_spec
        return value
    if isinstance(value, ast.BinOp):
        if not is_inert(value.left):
            return _narrow_unproven_data(value.left, is_inert)
        if not is_inert(value.right):
            return _narrow_unproven_data(value.right, is_inert)
        return value
    if isinstance(value, ast.UnaryOp):
        if not is_inert(value.operand):
            return _narrow_unproven_data(value.operand, is_inert)
        return value
    if isinstance(value, ast.Subscript):
        if _is_environment_read(value):
            return value
        if isinstance(value.value, (ast.Call, ast.Subscript)) and not is_inert(value.value):
            bad = _narrow_unproven_data(value.value, is_inert)
            if isinstance(bad, ast.Call):
                return bad
        slice_parts = (
            [part for part in (value.slice.lower, value.slice.upper, value.slice.step) if part]
            if isinstance(value.slice, ast.Slice)
            else [value.slice]
        )
        for part in slice_parts:
            if not is_inert(part):
                bad = _narrow_unproven_data(part, is_inert)
                if isinstance(bad, ast.Call):
                    return bad
        return value
    return value


def _unsafe_cayu_configuration_model(
    call: ast.Call,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    data_expr: _DataExpr | None = None,
) -> ast.expr | None:
    """Return the argument that makes a reviewed Cayu configuration model unprovable, else None."""
    binding = _trusted_symbol(call.func, imports, rebound, root)
    fields = _CAYU_CONFIGURATION_MODELS.get(binding) if binding is not None else None
    if fields is None:
        return call
    if call.args:
        return call

    def keyword_data_inert(item: ast.expr) -> bool:
        return (
            _literal_collection_is_data_only(item)
            or _declaration_value_is_inert(item, proofs)
            or (data_expr is not None and data_expr(item))
        )

    for keyword in call.keywords:
        if keyword.arg is None or keyword.arg not in fields:
            return call
        value = keyword.value
        if keyword_data_inert(value):
            continue
        if (
            isinstance(value, ast.Call)
            and _trusted_symbol(value.func, imports, rebound, root) == ("decimal", "Decimal")
            and _stdlib_value_is_inert(value, imports, rebound, root, proofs, data_expr)
        ):
            continue
        if (
            # A tuple of nested models: RetryPolicy(retry_on_error_codes=(...)).
            keyword.arg == "retry_on_error_codes" and isinstance(value, ast.Tuple)
        ):
            nested_bad: ast.expr | None = None
            for item in value.elts:
                if (
                    isinstance(item, ast.Call)
                    and _CAYU_CONFIGURATION_MODELS.get(
                        _trusted_symbol(item.func, imports, rebound, root) or ("", None)
                    )
                    is _RETRY_ERROR_CODE_FIELDS
                ):
                    nested_bad = _unsafe_cayu_configuration_model(
                        item, imports, rebound, root, proofs, data_expr
                    )
                else:
                    nested_bad = item
                if nested_bad is not None:
                    return nested_bad
            continue
        if (
            fields is _RESOLUTION_ACTOR_FIELDS
            and keyword.arg == "source"
            and isinstance(value, ast.Attribute)
            and _trusted_symbol(value.value, imports, rebound, root)
            in _RESOLUTION_ACTOR_SOURCE_IMPORTS
            and value.attr in _RESOLUTION_ACTOR_SOURCE_MEMBERS
        ):
            continue
        return _narrow_unproven_data(value, keyword_data_inert)
    return None


def _stdlib_declaration_is_inert(
    call: ast.Call,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    data_expr: _DataExpr | None = None,
) -> bool:
    """Admit identity declarations with literal data, never arbitrary factories."""
    binding = _trusted_symbol(call.func, imports, rebound, root)
    if (
        isinstance(call.func, ast.Name)
        and call.func.id == "set"
        and call.func.id not in imports
        and call.func.id not in rebound
    ):
        return not call.args and not call.keywords
    if (
        isinstance(call.func, ast.Name)
        and call.func.id == "len"
        and "len" not in imports
        and "len" not in rebound
    ):
        return (
            len(call.args) == 1
            and not call.keywords
            and isinstance(call.args[0], ast.Name)
            and (proof := proofs.get(call.args[0].id)) is not None
            and proof.enum_members is not None
            and proof.line < call.lineno
        )
    if _path_derived_value_is_inert(call, imports, rebound, root, proofs, data_expr):
        return True
    if binding in _STDLIB_VALUE_CONSTRUCTORS:
        return _stdlib_value_is_inert(call, imports, rebound, root, proofs, data_expr)
    if binding is not None and binding in _CAYU_CONFIGURATION_MODELS:
        return (
            _unsafe_cayu_configuration_model(call, imports, rebound, root, proofs, data_expr)
            is None
        )
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "unlimited"
        and _trusted_symbol(call.func.value, imports, rebound, root) in _TASK_RETRY_BUDGET_IMPORTS
    ):
        return not call.args and not call.keywords
    if binding in _SHARED_DATABASE_IMPORTS:
        # It stores what will open the database, and runs it at the first use.
        opener = call.args[0] if len(call.args) == 1 and not call.keywords else None
        return isinstance(opener, ast.Name) or (
            isinstance(opener, ast.Lambda)
            and not (opener.args.defaults or any(opener.args.kw_defaults))
        )
    if binding not in {
        ("typing", "TypeVar"),
        ("typing", "ParamSpec"),
        ("typing", "TypeVarTuple"),
        ("contextvars", "ContextVar"),
    }:
        return False
    if (
        len(call.args) != 1
        or not isinstance(call.args[0], ast.Constant)
        or not isinstance(call.args[0].value, str)
    ):
        return False
    options = {keyword.arg: keyword.value for keyword in call.keywords}
    if len(options) != len(call.keywords):
        return False
    if binding == ("contextvars", "ContextVar"):
        return set(options) <= {"default"} and all(
            _literal_collection_is_data_only(value) for value in options.values()
        )
    if "bound" in options and binding == ("typing", "TypeVar"):
        bound = options.pop("bound")
        if not _pydantic_annotation_is_declarative(
            bound,
            import_bindings=imports,
            rebound_names=rebound,
            project_root=root,
            declarative_bases=proofs,
        ):
            return False
    return set(options) <= (
        {"covariant", "contravariant", "infer_variance"} if binding[1] != "TypeVarTuple" else set()
    ) and all(
        isinstance(value, ast.Constant) and type(value.value) is bool for value in options.values()
    )


def _enum_value_is_declarative(
    expression: ast.expr,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    member = expression
    if isinstance(member, ast.Attribute) and member.attr == "value":
        member = member.value
    if not isinstance(member, ast.Attribute) or not isinstance(member.value, ast.Name):
        return False
    proof = proofs.get(member.value.id)
    return (
        proof is not None
        and proof.line < expression.lineno
        and proof.enum_members is not None
        and member.attr in proof.enum_members
    )


_MAX_LITERAL_NUMBER = 2**63


def _bounded_number(
    expression: ast.expr,
    proofs: Mapping[str, _DeclarativeBinding],
    depth: int = 0,
) -> int | float | None:
    """Evaluate bounded arithmetic on numeric literals and proven numeric constants."""
    if depth > 8:
        return None
    value: int | float
    if isinstance(expression, ast.Constant) and isinstance(expression.value, (int, float)):
        if isinstance(expression.value, bool) or abs(expression.value) > 2**31:
            return None
        value = expression.value
    elif isinstance(expression, ast.Name):
        proof = proofs.get(expression.id)
        if proof is None or proof.number is None or proof.line >= expression.lineno:
            return None
        value = proof.number
    elif isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.UAdd, ast.USub)):
        operand = _bounded_number(expression.operand, proofs, depth + 1)
        if operand is None:
            return None
        value = -operand if isinstance(expression.op, ast.USub) else operand
    elif isinstance(expression, ast.BinOp) and isinstance(
        expression.op, (ast.Add, ast.Sub, ast.Mult, ast.Pow)
    ):
        left = _bounded_number(expression.left, proofs, depth + 1)
        right = _bounded_number(expression.right, proofs, depth + 1)
        if left is None or right is None:
            return None
        if isinstance(expression.op, ast.Add):
            value = left + right
        elif isinstance(expression.op, ast.Sub):
            value = left - right
        elif isinstance(expression.op, ast.Mult):
            value = left * right
        elif type(right) is int and 0 <= right <= 64 and abs(left) <= 2**16:
            # Bound the operands first, as in 1024**3, so the proof never
            # computes a huge power itself. A float power can still overflow.
            try:
                value = left**right
            except OverflowError:
                return None
        else:
            return None
    else:
        return None
    return value if abs(value) < _MAX_LITERAL_NUMBER else None


def _declaration_value_is_inert(
    expression: ast.expr | None,
    proofs: Mapping[str, _DeclarativeBinding],
) -> bool:
    if _literal_collection_is_data_only(expression):
        return True
    if isinstance(expression, ast.Name):
        proof = proofs.get(expression.id)
        return proof is not None and proof.kind == "literal" and proof.line < expression.lineno
    if isinstance(expression, (ast.BinOp, ast.UnaryOp)) and (
        _bounded_number(expression, proofs) is not None
    ):
        return True
    if isinstance(expression, ast.JoinedStr):
        return all(
            isinstance(item, ast.Constant)
            or (
                isinstance(item, ast.FormattedValue)
                and (
                    item.format_spec is None
                    or (
                        isinstance(item.format_spec, ast.JoinedStr)
                        and all(isinstance(part, ast.Constant) for part in item.format_spec.values)
                    )
                )
                and _declaration_value_is_inert(item.value, proofs)
            )
            for item in expression.values
        )
    if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.UAdd, ast.USub)):
        return isinstance(expression.operand, ast.Constant) and type(expression.operand.value) in {
            int,
            float,
        }
    if isinstance(expression, ast.Attribute):
        return _enum_value_is_declarative(expression, proofs)
    if isinstance(expression, (ast.Tuple, ast.List, ast.Set)):
        return all(_declaration_value_is_inert(item, proofs) for item in expression.elts)
    if isinstance(expression, ast.Dict):
        return all(
            key is not None
            and _declaration_value_is_inert(key, proofs)
            and _declaration_value_is_inert(value, proofs)
            for key, value in zip(expression.keys, expression.values, strict=True)
        )
    return False


def _pydantic_field_argument_is_declarative(
    keyword: ast.keyword,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    proofs: Mapping[str, _DeclarativeBinding],
    root: Path,
) -> bool:
    """Field stores a factory; it does not call it while declaring a model.

    Plain lambda/function bodies are deferred; lambda defaults are evaluated.
    Other references require an exact builtin or model proof. Arbitrary callable
    objects can expose effectful signature descriptors to Pydantic, so a mere
    name lookup is not sufficient evidence for those.
    """
    if keyword.arg is None:
        return False
    value = keyword.value
    if keyword.arg in {"default_factory", "exclude_if"} and isinstance(value, ast.Lambda):
        # Pydantic calls these at validation or serialization time, never while
        # declaring the model, so only the lambda's own defaults are evaluated.
        return not value.args.defaults and not any(value.args.kw_defaults)
    if keyword.arg != "default_factory":
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "len"
        ):
            return (
                "len" not in imports
                and "len" not in rebound
                and len(value.args) == 1
                and not value.keywords
                and isinstance(value.args[0], ast.Name)
                and (proof := proofs.get(value.args[0].id)) is not None
                and proof.enum_members is not None
                and proof.line < value.lineno
            )
        if isinstance(value, ast.Call):
            return _stdlib_value_is_inert(value, imports, rebound, root)
        return _declaration_value_is_inert(value, proofs)
    if isinstance(value, ast.Name):
        proof = proofs.get(value.id)
        if proof is not None and proof.kind in {"model", "function"} and proof.line < value.lineno:
            return True
        if value.id in rebound:
            return False
        binding = imports.get(value.id)
        if binding is None:
            return value.id in _BUILTIN_COLLECTION_FACTORIES
        # Pydantic inspects the factory's signature. Runtime classes and
        # functions have reviewed signatures; other packages' objects may not.
        return (binding[0] == "cayu" or binding[0].startswith("cayu.")) and (
            not _import_binding_is_project_local(root, binding)
        )
    return isinstance(value, ast.Constant) and value.value is None


def _unsafe_import_time_expression(
    node: ast.stmt,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    declarative_identities: frozenset[str],
    declarative_subscriptions: frozenset[str],
    project_root: Path,
    declarative_bases: Mapping[str, _DeclarativeBinding],
    helper_calls: _HelperCalls | None = None,
    data_expressions: _DataExpressions | None = None,
) -> ast.expr | ast.stmt | None:
    """Return the first construct of *node* that cannot be proven inert at import.

    *helper_calls* proves module-level calls to application functions; without
    it every such call is unproven. *data_expressions* proves plain data
    expressions (read-only string methods, f-strings, comprehensions over plain
    data) under the helper-body rules.
    """
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return (
            None
            if _private_collection_update_is_inert(
                node.value,
                declarative_collections=declarative_subscriptions,
            )
            else node.value
        )
    declarative_values: set[ast.expr] = set()

    def make_data_expr(
        enclosing: ast.expr,
        shadowed: frozenset[str],
        *,
        allow_mutable_constants: bool | None = None,
        allow_helpers: bool = False,
    ) -> _DataExpr | None:
        if data_expressions is None:
            return None
        return lambda item: data_expressions(
            item, enclosing, shadowed, allow_mutable_constants, allow_helpers
        )

    for decorator, class_rebound_names in _import_time_decorator_uses(node):
        decorator_rebound_names = rebound_names | class_rebound_names
        if _trusted_symbol(decorator, import_bindings, decorator_rebound_names, project_root) in {
            ("contextlib", "contextmanager"),
            ("contextlib", "asynccontextmanager"),
        } and any(
            isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
            and decorator in definition.decorator_list
            for definition in _import_time_definition_nodes(node)
        ):
            continue
        if _trusted_symbol(decorator, import_bindings, decorator_rebound_names, project_root) == (
            "pydantic",
            "computed_field",
        ) and any(
            isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
            and decorator in definition.decorator_list
            and definition.returns is not None
            and _deferred_return_is_declarative(
                node,
                definition,
                import_bindings=import_bindings,
                rebound_names=rebound_names,
                project_root=project_root,
                declarative_bases=declarative_bases,
            )
            for definition in _import_time_definition_nodes(node)
        ):
            continue
        if _pydantic_serializer_is_declarative(
            decorator,
            import_bindings=import_bindings,
            rebound_names=decorator_rebound_names,
            project_root=project_root,
        ):
            # Pydantic builds a schema from the serializer's return annotation
            # while it declares the model, so that annotation needs the same proof.
            serializer_return = next(
                (
                    definition.returns
                    for definition in _import_time_definition_nodes(node)
                    if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and decorator in definition.decorator_list
                    and definition.returns is not None
                    and not _deferred_return_is_declarative(
                        node,
                        definition,
                        import_bindings=import_bindings,
                        rebound_names=rebound_names,
                        project_root=project_root,
                        declarative_bases=declarative_bases,
                    )
                ),
                None,
            )
            if serializer_return is not None:
                return serializer_return
            if isinstance(decorator, ast.Call):
                declarative_values.add(decorator)
            continue
        if isinstance(decorator, ast.Call) and _pydantic_validator_is_declarative(
            decorator,
            import_bindings=import_bindings,
            rebound_names=decorator_rebound_names,
            project_root=project_root,
        ):
            declarative_values.add(decorator)
            continue
        for call in _evaluated_calls(decorator):
            if not _import_call_is_declarative(
                call,
                import_bindings=import_bindings,
                rebound_names=decorator_rebound_names,
                declarative_identities=declarative_identities,
            ):
                return call
        if isinstance(decorator, ast.Call):
            continue
        if not _bare_decorator_is_declarative(
            decorator,
            import_bindings=import_bindings,
            rebound_names=decorator_rebound_names,
        ):
            return decorator
    for metaclass in _import_time_metaclasses(node):
        return metaclass
    for base, class_rebound_names in _import_time_class_base_uses(node):
        if not _class_base_is_declarative(
            base,
            project_root=project_root,
            import_bindings=import_bindings,
            rebound_names=rebound_names | class_rebound_names,
            declarative_bases=declarative_bases,
            class_rebound_names=class_rebound_names,
        ):
            return base
    # A newly admitted local base must not allow an opaque descriptor into the
    # subclass namespace: type.__new__ would execute its __set_name__ hook.
    for definition in _import_time_class_nodes(node):
        if (
            any(
                _trusted_symbol(base, import_bindings, rebound_names, project_root)
                in {("enum", "Enum"), ("enum", "IntEnum"), ("enum", "StrEnum")}
                for base in definition.bases
            )
            and _enum_declaration_members(definition, import_bindings, rebound_names, project_root)
            is None
        ):
            return definition
        if any(
            _is_pydantic_base(base, import_bindings, declarative_bases) for base in definition.bases
        ):
            # An ordinary mixin may carry schema hooks that Pydantic activates.
            # Only model-proven parents can participate in this bounded proof.
            for base in definition.bases:
                if not _is_pydantic_base(base, import_bindings, declarative_bases):
                    return base
            class_bindings = _scope_rebound_names(definition.body, include_imports=True)
            class_scope = rebound_names | class_bindings
            class_proofs = {
                name: proof
                for name, proof in declarative_bases.items()
                if name not in class_bindings
            }
            inherited_serializers = frozenset().union(
                *(
                    declarative_bases[base.id].serializer_methods
                    for base in definition.bases
                    if isinstance(base, ast.Name) and base.id in declarative_bases
                )
            )
            inherited_unproven_returns = frozenset().union(
                *(
                    declarative_bases[base.id].unproven_method_returns
                    for base in definition.bases
                    if isinstance(base, ast.Name) and base.id in declarative_bases
                )
            )
            # Pydantic rebinds serializers through the entire MRO, including a
            # plain method on a different base. A local override is checked below.
            if (inherited_unproven_returns - class_bindings) & inherited_serializers:
                return definition
            for statement in definition.body:
                if _scope_rebound_names([statement], include_imports=True) & inherited_serializers:
                    if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        return statement
                    if not _deferred_return_is_declarative(
                        node,
                        statement,
                        import_bindings=import_bindings,
                        rebound_names=rebound_names,
                        project_root=project_root,
                        declarative_bases=declarative_bases,
                    ):
                        return statement.returns
                if (
                    isinstance(statement, (ast.Assign, ast.AnnAssign))
                    and statement.value is not None
                    and (
                        _declaration_value_is_inert(statement.value, class_proofs)
                        or _stdlib_value_is_inert(
                            statement.value,
                            import_bindings,
                            class_scope,
                            project_root,
                            class_proofs,
                            make_data_expr(statement.value, class_bindings),
                        )
                    )
                ):
                    declarative_values.add(statement.value)
                if isinstance(statement, ast.AnnAssign) and not _pydantic_annotation_is_declarative(
                    statement.annotation,
                    import_bindings=import_bindings,
                    rebound_names=class_scope,
                    project_root=project_root,
                    declarative_bases=class_proofs,
                ):
                    return statement.annotation
                if isinstance(statement, (ast.Assign, ast.AnnAssign)) and isinstance(
                    statement.value, ast.Call
                ):
                    call = statement.value
                    helper = (
                        import_bindings.get(call.func.id)
                        if isinstance(call.func, ast.Name) and call.func.id not in class_scope
                        else None
                    )
                    if (
                        helper
                        in {
                            ("pydantic", "ConfigDict"),
                            ("pydantic", "Field"),
                            ("pydantic", "PrivateAttr"),
                        }
                        and not _import_binding_is_project_local(project_root, helper)
                        and all(_literal_collection_is_data_only(arg) for arg in call.args)
                        and all(
                            (
                                keyword.arg is not None
                                and _literal_collection_is_data_only(keyword.value)
                            )
                            if helper == ("pydantic", "ConfigDict")
                            else (
                                helper == ("pydantic", "Field")
                                or keyword.arg in {"default", "default_factory", "init"}
                            )
                            and _pydantic_field_argument_is_declarative(
                                keyword,
                                import_bindings,
                                class_scope,
                                class_proofs,
                                project_root,
                            )
                            for keyword in call.keywords
                        )
                    ):
                        declarative_values.add(call)
            # Pydantic evaluates explicit annotation dictionaries and invokes
            # Python 3.14 annotation hooks and schema hooks during construction.
            for statement in definition.body:
                if _scope_rebound_names([statement], include_imports=True) & {
                    "__annotations__",
                    "__annotate__",
                    "__annotate_func__",
                    "__get_pydantic_core_schema__",
                    "__get_pydantic_json_schema__",
                    "__pydantic_init_subclass__",
                    "__pydantic_on_complete__",
                }:
                    return statement
        if any(
            _is_sqlalchemy_base(base, import_bindings, declarative_bases)
            for base in definition.bases
        ) or _is_sqlalchemy_mixin(definition, import_bindings, rebound_names, project_root):
            obstacle, values = _sqlalchemy_model_obstacle(
                definition,
                import_bindings=import_bindings,
                rebound_names=rebound_names,
                project_root=project_root,
                declarative_bases=declarative_bases,
            )
            if obstacle is not None:
                return obstacle
            declarative_values.update(values)
        if any(
            isinstance(base, ast.Name) and base.id in declarative_bases for base in definition.bases
        ):
            # Multiple inheritance can introduce an effectful metaclass even
            # when the application mixin itself has an ordinary, inert type.
            for base in definition.bases:
                if not _class_base_is_declarative(
                    base,
                    project_root=project_root,
                    import_bindings=import_bindings,
                    rebound_names=rebound_names,
                    declarative_bases=declarative_bases,
                    require_inert_metaclass=True,
                ):
                    return base
            if definition.keywords:
                return definition.keywords[0].value
    # type.__new__ invokes descriptors even for a leaf class with no local
    # subclasses. Every newly admitted namespace needs the same value proof.
    for definition in _import_time_class_nodes(node):
        class_bindings = _scope_rebound_names(definition.body, include_imports=True)
        class_scope = rebound_names | class_bindings
        class_proofs = {
            name: proof for name, proof in declarative_bases.items() if name not in class_bindings
        }
        class_identities = declarative_identities - class_bindings
        values = set(declarative_values)
        for statement in definition.body:
            if not (
                isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None
            ):
                continue
            stmt_value = statement.value
            class_data_expr = make_data_expr(stmt_value, class_bindings)
            class_path_data_expr = make_data_expr(stmt_value, class_bindings, allow_helpers=True)
            toolspec_data_expr = make_data_expr(
                stmt_value, class_bindings, allow_mutable_constants=False
            )
            if (
                _declaration_value_is_inert(stmt_value, class_proofs)
                or _runtime_namespace_value_is_inert(
                    stmt_value,
                    import_bindings,
                    class_scope,
                    project_root,
                    class_proofs,
                    class_identities,
                    toolspec_data_expr,
                )
                # dataclasses.Field.__set_name__ only forwards to a literal default.
                or (
                    isinstance(stmt_value, ast.Call)
                    and _dataclass_field_is_declarative(
                        stmt_value,
                        import_bindings=import_bindings,
                        rebound_names=class_scope,
                    )
                )
                or _empty_immutable_collection(stmt_value, import_bindings, class_scope)
                or _stdlib_value_is_inert(
                    stmt_value,
                    import_bindings,
                    class_scope,
                    project_root,
                    class_proofs,
                    class_path_data_expr,
                )
                or (
                    isinstance(stmt_value, ast.Call)
                    and _trusted_symbol(stmt_value.func, import_bindings, class_scope, project_root)
                    in _CAYU_CONFIGURATION_MODELS
                    and _unsafe_cayu_configuration_model(
                        stmt_value,
                        import_bindings,
                        class_scope,
                        project_root,
                        class_proofs,
                        class_data_expr,
                    )
                    is None
                )
                or (class_data_expr is not None and class_data_expr(stmt_value))
            ):
                values.add(stmt_value)
        unsafe_namespace = _unsafe_class_namespace(definition, declarative_values=values)
        if unsafe_namespace is not None:
            if isinstance(unsafe_namespace, ast.Call):
                return _unsafe_declaration_argument(
                    unsafe_namespace,
                    imports=import_bindings,
                    rebound=class_scope,
                    root=project_root,
                    proofs=class_proofs,
                    identities=class_identities,
                    data_expr=make_data_expr(unsafe_namespace, class_bindings),
                    toolspec_data_expr=make_data_expr(
                        unsafe_namespace, class_bindings, allow_mutable_constants=False
                    ),
                    path_data_expr=make_data_expr(
                        unsafe_namespace, class_bindings, allow_helpers=True
                    ),
                )
            return unsafe_namespace
    for expression, class_rebound_names in _import_time_expression_uses(node):
        expression_rebound_names = rebound_names | class_rebound_names
        expression_proofs = {
            name: proof
            for name, proof in declarative_bases.items()
            if name not in class_rebound_names
        }
        expression_identities = declarative_identities - class_rebound_names
        expr_data_expr = make_data_expr(expression, class_rebound_names)
        path_data_expr = make_data_expr(expression, class_rebound_names, allow_helpers=True)
        toolspec_data_expr = make_data_expr(
            expression, class_rebound_names, allow_mutable_constants=False
        )
        if _pydantic_annotation_is_declarative(
            expression,
            import_bindings=import_bindings,
            rebound_names=expression_rebound_names,
            project_root=project_root,
            declarative_bases=expression_proofs,
        ):
            declarative_values.update(_evaluated_calls(expression))
        for mutation_target in ast.walk(expression):
            if isinstance(mutation_target, (ast.Attribute, ast.Subscript)) and isinstance(
                mutation_target.ctx, (ast.Store, ast.Del)
            ):
                return mutation_target
        evaluated_calls = _evaluated_calls(expression)
        proven_calls: set[ast.Call] = set()
        proven_call_funcs: set[ast.AST] = set()
        for call in evaluated_calls:
            if _stdlib_value_is_inert(
                call,
                import_bindings,
                expression_rebound_names,
                project_root,
                expression_proofs,
                path_data_expr,
            ) or (expr_data_expr is not None and expr_data_expr(call)):
                proven_calls.add(call)
                proven_call_funcs.add(call.func)
            elif isinstance(call.func, ast.Attribute) and _path_expression_is_inert(
                call.func.value,
                import_bindings,
                expression_rebound_names,
                project_root,
                expression_proofs,
                path_data_expr,
            ):
                # Let the call check report an unproven Path method (e.g. write_text)
                # as a call so effect classification runs on it.
                proven_call_funcs.add(call.func)
        for attribute in _evaluated_attributes(expression):
            if (
                _enum_value_is_declarative(attribute, expression_proofs)
                or _module_attribute_is_declarative(attribute, expression_proofs)
                or attribute in proven_call_funcs
                or (
                    attribute.attr in (_PATH_DATA_ATTRIBUTES | {"parent", "parents"})
                    and _path_expression_is_inert(
                        attribute.value,
                        import_bindings,
                        expression_rebound_names,
                        project_root,
                        expression_proofs,
                        path_data_expr,
                    )
                )
            ):
                continue
            root_name = _expression_root_name(attribute)
            if root_name in expression_rebound_names and root_name not in declarative_identities:
                return attribute
            binding = import_bindings.get(root_name) if root_name is not None else None
            if binding is not None and _import_binding_is_project_local(project_root, binding):
                return attribute
        for subscript in _evaluated_subscripts(expression):
            if _trusted_symbol(
                subscript.value, import_bindings, expression_rebound_names, project_root
            ) == ("os", "environ"):
                # Settings are read at call time so tests and deployments can
                # change them; see the import_time_configuration diagnostic.
                return subscript
            if _trusted_symbol(
                subscript.value, import_bindings, expression_rebound_names, project_root
            ) in {
                ("contextvars", "ContextVar"),
                ("asyncio", "Future"),
            } and _pydantic_annotation_is_declarative(
                subscript.slice,
                import_bindings=import_bindings,
                rebound_names=expression_rebound_names,
                project_root=project_root,
            ):
                continue
            if _path_derived_value_is_inert(
                subscript,
                import_bindings,
                expression_rebound_names,
                project_root,
                expression_proofs,
                path_data_expr,
            ) or (expr_data_expr is not None and expr_data_expr(subscript)):
                continue
            root_name = _expression_root_name(subscript.value)
            binding = import_bindings.get(root_name) if root_name is not None else None
            if root_name is not None and (
                (
                    root_name in class_rebound_names
                    or (root_name in rebound_names and root_name not in declarative_subscriptions)
                )
                or (
                    binding is not None
                    and not _imported_subscription_is_declarative(project_root, binding)
                )
            ):
                return subscript
        for call in evaluated_calls:
            trusted = _trusted_symbol(
                call.func, import_bindings, expression_rebound_names, project_root
            )
            if trusted in _TOOL_SPEC_IMPORTS:
                unsafe_arg = _unsafe_toolspec_call(
                    call,
                    import_bindings,
                    expression_rebound_names,
                    project_root,
                    expression_proofs,
                    expression_identities,
                    toolspec_data_expr,
                )
                if unsafe_arg is not None:
                    return unsafe_arg
                continue
            if trusted in _EXECUTION_PROFILE_IDENTITY_IMPORTS:
                # Module-level identity calls accept helper-built or imported
                # constants; unpacking is refused because iterating an unproven
                # object can run hooks before the constructor is called. Nested
                # calls, attributes and subscripts are still checked individually.
                for arg in call.args:
                    if isinstance(arg, ast.Starred):
                        return arg.value
                for keyword in call.keywords:
                    if keyword.arg is None:
                        return keyword.value
                continue
            if trusted is not None and trusted in _CAYU_CONFIGURATION_MODELS:
                unsafe_arg = _unsafe_cayu_configuration_model(
                    call,
                    import_bindings,
                    expression_rebound_names,
                    project_root,
                    expression_proofs,
                    expr_data_expr,
                )
                if unsafe_arg is not None:
                    return unsafe_arg
                continue
            if (
                call in declarative_values
                or call in proven_calls
                or _stdlib_declaration_is_inert(
                    call,
                    import_bindings,
                    expression_rebound_names,
                    project_root,
                    expression_proofs,
                    path_data_expr,
                )
            ):
                continue
            if trusted in _PATH_CONSTRUCTORS:
                for keyword in call.keywords:
                    return keyword.value if keyword.arg is None else call
                for arg in call.args:
                    if isinstance(arg, ast.Starred) and not (
                        _declaration_value_is_inert(arg.value, expression_proofs)
                        or (path_data_expr is not None and path_data_expr(arg.value))
                    ):
                        return arg.value
                # Non-call arguments (such as imported constants or stdlib
                # attributes) fall through to the attribute, subscript and call
                # checks above and in subsequent iterations of this loop.
                continue
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "resolve"
                and isinstance(call.func.value, ast.Call)
                and _trusted_symbol(
                    call.func.value.func,
                    import_bindings,
                    expression_rebound_names,
                    project_root,
                )
                in _PATH_CONSTRUCTORS
            ):
                for arg in call.args:
                    if isinstance(arg, ast.Starred):
                        return arg.value
                for keyword in call.keywords:
                    if keyword.arg is None:
                        return keyword.value
                continue
            if _import_call_is_declarative(
                call,
                import_bindings=import_bindings,
                rebound_names=expression_rebound_names,
                declarative_identities=declarative_identities,
            ):
                continue
            if helper_calls is not None and helper_calls(call, expression, class_rebound_names):
                continue
            if _plain_dataclass_instance(call, expression_proofs):
                continue
            return call
    return None


def _plain_dataclass_instance(call: ast.Call, proofs: Mapping[str, _DeclarativeBinding]) -> bool:
    """An instance of a plain frozen dataclass from the project, as module data.

    Its arguments are proven like any other expression; unpacking is refused
    because iterating an arbitrary object can run its code.
    """
    if not isinstance(call.func, ast.Name):
        return False
    proof = proofs.get(call.func.id)
    return (
        proof is not None
        and proof.plain_frozen_dataclass
        and proof.line < call.lineno
        and not any(isinstance(argument, ast.Starred) for argument in call.args)
        and all(keyword.arg is not None for keyword in call.keywords)
    )


def _deferred_return_is_declarative(
    node: ast.stmt,
    definition: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    project_root: Path,
    declarative_bases: Mapping[str, _DeclarativeBinding],
) -> bool:
    """Prove a method's return annotation that Pydantic resolves later.

    Pydantic evaluates a computed field's or serializer's return annotation in
    the completed class namespace, so every name the class body binds, including
    those bound after the method, shadows the module binding.
    """
    returns = definition.returns
    if returns is None:
        return True
    class_scope = next(
        (
            _scope_rebound_names(owner.body, include_imports=True)
            for owner in _import_time_class_nodes(node)
            if definition in owner.body
        ),
        frozenset(),
    )
    return _pydantic_annotation_is_declarative(
        returns,
        import_bindings=import_bindings,
        rebound_names=rebound_names | class_scope,
        project_root=project_root,
        declarative_bases={
            name: proof for name, proof in declarative_bases.items() if name not in class_scope
        },
    )


_MAX_STRING_ANNOTATION_CHARS = 1000


def _string_annotation(node: ast.Constant) -> ast.expr | None:
    """Parse a forward-reference annotation at the location of its string."""
    if not isinstance(node.value, str) or len(node.value) > _MAX_STRING_ANNOTATION_CHARS:
        return None
    try:
        parsed = ast.parse(node.value.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None
    for child in ast.walk(parsed):
        # Ordering checks compare a reference with its binding's line, and the
        # reference is evaluated where the string is written.
        if isinstance(child, ast.expr):
            child.lineno = child.end_lineno = node.lineno
    return parsed


def _pydantic_annotation_is_declarative(
    annotation: ast.expr,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    project_root: Path,
    declarative_bases: Mapping[str, _DeclarativeBinding] = {},
    allow_forward_references: bool = True,
) -> bool:
    """Model construction evaluates annotations and invokes custom schema hooks."""

    def safe(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Pydantic evaluates a string annotation as the expression it holds.
            return (
                allow_forward_references
                and (parsed := _string_annotation(node)) is not None
                and safe(parsed)
            )
        if isinstance(node, ast.Constant):
            return node.value is None or node.value is Ellipsis
        if isinstance(node, ast.Name):
            proof = declarative_bases.get(node.id)
            if proof is not None and proof.line < node.lineno:
                return proof.kind in {"model", "enum", "annotation"}
        if isinstance(node, ast.Name) and node.id not in rebound_names:
            binding = import_bindings.get(node.id)
            if binding is None:
                return node.id in {
                    "str",
                    "int",
                    "float",
                    "bool",
                    "bytes",
                    "list",
                    "dict",
                    "tuple",
                    "set",
                    "frozenset",
                }
            if _import_binding_is_project_local(project_root, binding):
                return False
            module, name = binding
            return (
                binding
                in {
                    ("pathlib", "Path"),
                    ("pathlib", "PurePosixPath"),
                    ("datetime", "datetime"),
                    ("datetime", "date"),
                    ("datetime", "timedelta"),
                    ("decimal", "Decimal"),
                    # Pydantic builds a plain validator for the annotation and
                    # constructs nothing at class creation. Constructing a zone
                    # can import the `tzdata` package, so `ZoneInfo(...)` calls
                    # stay unproven.
                    ("zoneinfo", "ZoneInfo"),
                    ("pydantic", "BaseModel"),
                    ("pydantic", "StrictInt"),
                    ("pydantic", "StrictStr"),
                    ("pydantic", "StrictBool"),
                    ("pydantic", "StrictFloat"),
                    ("pydantic", "StrictBytes"),
                }
                or module == "cayu"
                or module.startswith("cayu.")
                or (
                    module == "typing"
                    and name in {"Any", "Optional", "Union", "Literal", "ClassVar", "Annotated"}
                )
            )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return safe(node.left) and safe(node.right)
        if isinstance(node, ast.Subscript):
            arguments = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if isinstance(node.value, ast.Name) and import_bindings.get(node.value.id) == (
                "typing",
                "Literal",
            ):
                return safe(node.value) and all(
                    isinstance(arg, ast.Constant)
                    or _enum_value_is_declarative(arg, declarative_bases)
                    for arg in arguments
                )
            if _trusted_symbol(node.value, import_bindings, rebound_names, project_root) == (
                "typing",
                "Annotated",
            ):
                return (
                    len(arguments) >= 2
                    and safe(arguments[0])
                    and all(
                        isinstance(arg, ast.Call)
                        and _trusted_symbol(arg.func, import_bindings, rebound_names, project_root)
                        == ("pydantic", "Field")
                        and all(
                            _declaration_value_is_inert(item, declarative_bases)
                            for item in arg.args
                        )
                        and all(
                            _pydantic_field_argument_is_declarative(
                                keyword,
                                import_bindings,
                                rebound_names,
                                declarative_bases,
                                project_root,
                            )
                            for keyword in arg.keywords
                        )
                        for arg in arguments[1:]
                    )
                )
            return safe(node.value) and all(safe(arg) for arg in arguments)
        return False

    return safe(annotation)


def _pydantic_validator_is_declarative(
    call: ast.Call,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    project_root: Path,
) -> bool:
    """Recognize registration only, with literal options and verified import identity."""
    if isinstance(call.func, ast.Name):
        root = call.func.id
        module, helper = import_bindings.get(root, ("", None))
    elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        root = call.func.value.id
        module, imported = import_bindings.get(root, ("", None))
        if imported is not None:
            return False
        helper = call.func.attr
    else:
        return False
    if (
        root in rebound_names
        or module != "pydantic"
        or helper not in {"field_validator", "model_validator"}
        or _import_binding_is_project_local(project_root, (module, helper))
    ):
        return False
    # No unpacking, lookups, operators or calls: even an apparently innocuous
    # option can invoke application code via iteration or a descriptor.
    if any(
        not isinstance(arg, ast.Constant) or not isinstance(arg.value, str) for arg in call.args
    ):
        return False
    if (helper == "field_validator" and not call.args) or (
        helper == "model_validator" and call.args
    ):
        return False
    options: dict[str, object] = {}
    for keyword in call.keywords:
        if (
            keyword.arg is None
            or keyword.arg in options
            or not isinstance(keyword.value, ast.Constant)
        ):
            return False
        options[keyword.arg] = keyword.value.value
    modes = {"before", "after", "wrap"}
    if helper == "field_validator":
        modes.add("plain")
        if set(options) - {"mode", "check_fields"}:
            return False
        if type(options.get("check_fields")) not in {bool, type(None)}:
            return False
    elif set(options) != {"mode"}:
        return False
    mode = options.get("mode", "after")
    return isinstance(mode, str) and mode in modes


_SERIALIZER_WHEN_USED = frozenset({"always", "unless-none", "json", "json-unless-none"})


def _pydantic_serializer_is_declarative(
    decorator: ast.expr,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    project_root: Path,
) -> bool:
    """``model_serializer``/``field_serializer`` registration with literal options."""
    call = decorator if isinstance(decorator, ast.Call) else None
    helper = _trusted_symbol(
        decorator if call is None else call.func,
        import_bindings,
        rebound_names,
        project_root,
    )
    if helper not in {("pydantic", "model_serializer"), ("pydantic", "field_serializer")}:
        return False
    if call is None:
        return helper == ("pydantic", "model_serializer")
    if helper == ("pydantic", "model_serializer"):
        if call.args:
            return False
    elif not call.args or any(
        not isinstance(arg, ast.Constant) or not isinstance(arg.value, str) for arg in call.args
    ):
        return False
    options: dict[str, object] = {}
    for keyword in call.keywords:
        if (
            keyword.arg is None
            or keyword.arg in options
            or not isinstance(keyword.value, ast.Constant)
        ):
            return False
        options[keyword.arg] = keyword.value.value
    allowed = {"mode", "when_used"} | (
        {"check_fields"} if helper == ("pydantic", "field_serializer") else set()
    )
    return (
        set(options) <= allowed
        and options.get("mode", "plain") in {"plain", "wrap"}
        and options.get("when_used", "always") in _SERIALIZER_WHEN_USED
        and type(options.get("check_fields")) in {bool, type(None)}
    )


def _bare_decorator_is_declarative(
    decorator: ast.expr,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
) -> bool:
    if (
        isinstance(decorator, ast.Attribute)
        and isinstance(decorator.value, ast.Name)
        and decorator.value.id == "functools"
        and decorator.attr in {"cache", "cached_property", "lru_cache"}
    ):
        # Memoizing wrappers only wrap the function; nothing runs at import.
        return (
            import_bindings.get("functools") == ("functools", None)
            and "functools" not in rebound_names
        )
    if not isinstance(decorator, ast.Name) or decorator.id in rebound_names:
        return False
    name = decorator.id
    if name in {"classmethod", "property", "staticmethod"}:
        return name not in import_bindings
    expected_imports = {
        "abstractmethod": ("abc", "abstractmethod"),
        "cache": ("functools", "cache"),
        "cached_property": ("functools", "cached_property"),
        "lru_cache": ("functools", "lru_cache"),
        "dataclass": ("dataclasses", "dataclass"),
        "final": ("typing", "final"),
        "overload": ("typing", "overload"),
        "runtime_checkable": ("typing", "runtime_checkable"),
    }
    return name in expected_imports and import_bindings.get(name) == expected_imports[name]


def _expression_root_name(expression: ast.expr) -> str | None:
    while isinstance(expression, (ast.Attribute, ast.Subscript)):
        expression = expression.value
    return expression.id if isinstance(expression, ast.Name) else None


# Well-known library base classes, reviewed for a plain `type` metaclass and no
# `__init_subclass__` or `__set_name__` hook, so a subclass runs nothing when it
# is defined. They are accepted by name (`AsyncBaseTransport`) or as an attribute
# of the imported package (`httpx.AsyncBaseTransport`).
# Standard-library classes whose metaclass is plain `type` and that define no
# `__init_subclass__` anywhere in their MRO, so defining a subclass runs nothing
# but the class body. A test checks both facts on every supported Python.
_INERT_STANDARD_LIBRARY_BASES = frozenset(
    {
        ("argparse", "Action"),
        ("argparse", "HelpFormatter"),
        ("ast", "NodeTransformer"),
        ("ast", "NodeVisitor"),
        ("html.parser", "HTMLParser"),
        ("json", "JSONDecoder"),
        ("json", "JSONEncoder"),
        ("logging", "Filter"),
        ("logging", "Formatter"),
        ("logging", "Handler"),
        ("string", "Formatter"),
        ("textwrap", "TextWrapper"),
    }
)


_REVIEWED_LIBRARY_BASES = frozenset(
    {
        ("httpx", "AsyncBaseTransport"),
        ("httpx", "BaseTransport"),
        ("httpx", "Auth"),
        *_INERT_STANDARD_LIBRARY_BASES,
    }
)


# These builtins have no application-owned metaclass or subclass hook. Unknown
# unbound names are not evidence of safety (nor are calls or local subscriptions).
_INERT_BUILTIN_BASES = frozenset(
    {"object", "bytes", "dict", "float", "frozenset", "int", "list", "set", "str", "tuple"}
    | {
        name
        for name, value in vars(builtins).items()
        if isinstance(value, type) and issubclass(value, BaseException)
    }
)


# Permission to declare a class using an external base does not establish that
# its metaclass can safely create further application subclasses. EnumType, for
# example, calls inherited __init__/__new__ methods while creating members.
# Only these reviewed external roots propagate a local inheritance proof.
# BaseModel additionally requires the model annotation/namespace/hook checks at
# every generation; _DeclarativeBinding carries that obligation through imports.
_INERT_METACLASS_BASE_IMPORTS = frozenset(
    {
        ("abc", "ABC"),
        ("cayu", "Tool"),
        ("cayu.tools.base", "Tool"),
        ("pydantic", "BaseModel"),
        # Its subclass hook maps the class; `_sqlalchemy_model_obstacle` bounds what it maps.
        _SQLALCHEMY_BASE,
        ("http.server", "ThreadingHTTPServer"),
        ("http.server", "BaseHTTPRequestHandler"),
        *_REVIEWED_LIBRARY_BASES,
    }
)


def _class_base_is_declarative(
    base: ast.expr,
    *,
    project_root: Path,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    declarative_bases: Mapping[str, _DeclarativeBinding],
    class_rebound_names: frozenset[str] = frozenset(),
    require_inert_metaclass: bool = False,
) -> bool:
    if isinstance(base, ast.Name) and base.id not in class_rebound_names:
        proof = declarative_bases.get(base.id)
        if proof is not None and proof.line < base.lineno:
            return proof.kind in {"class", "model", "table"}
    name = _expression_root_name(base)
    if name is None or name in rebound_names:
        return False
    binding = import_bindings.get(name)
    if (
        binding is not None
        and binding[1] is None
        and isinstance(base, ast.Attribute)
        and isinstance(base.value, ast.Name)
        and (binding[0], base.attr) in _REVIEWED_LIBRARY_BASES
        and not _import_binding_is_project_local(project_root, binding)
    ):
        return True
    if binding is not None:
        # Only direct imported names enter the model safeguards above. An
        # attribute or subscription rooted at BaseModel is not the same proof.
        if binding == ("pydantic", "BaseModel") and not isinstance(base, ast.Name):
            return False
        if require_inert_metaclass and (
            not isinstance(base, ast.Name) or binding not in _INERT_METACLASS_BASE_IMPORTS
        ):
            return False
        return _imported_class_base_is_declarative(project_root, binding)
    return isinstance(base, ast.Name) and name in _INERT_BUILTIN_BASES


def _metadata_shape(
    value: ast.expr, proofs: Mapping[str, _DeclarativeBinding]
) -> Literal["str", "tuple"] | None:
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return "str"
    if isinstance(value, ast.Tuple) and _literal_collection_is_data_only(value):
        return "tuple"
    if isinstance(value, ast.Name):
        proof = proofs.get(value.id)
        if proof is not None and proof.kind == "literal" and proof.line < value.lineno:
            return proof.metadata_shape
    if (
        isinstance(value, ast.BinOp)
        and isinstance(value.op, ast.Add)
        and _metadata_shape(value.left, proofs) == _metadata_shape(value.right, proofs) == "str"
    ):
        return "str"
    return None


def _unsafe_identity_call(
    call: ast.Call,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding] = {},
    data_expr: _DataExpr | None = None,
) -> ast.expr | None:
    """Return the argument that makes a Runtime behavior identity unprovable, else None."""

    if (
        _trusted_symbol(call.func, imports, rebound, root)
        not in _EXECUTION_PROFILE_IDENTITY_IMPORTS
    ):
        return call

    def arg_inert(item: ast.expr) -> bool:
        return (
            _literal_collection_is_data_only(item)
            or _declaration_value_is_inert(item, proofs)
            or (data_expr is not None and data_expr(item))
        )

    for arg in call.args:
        if isinstance(arg, ast.Starred):
            return arg.value
        if not arg_inert(arg):
            return _narrow_unproven_data(arg, arg_inert)
    for keyword in call.keywords:
        if keyword.arg is None:
            return keyword.value
        if not arg_inert(keyword.value):
            return _narrow_unproven_data(keyword.value, arg_inert)
    return None


def _identity_call_is_inert(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding] = {},
    data_expr: _DataExpr | None = None,
) -> bool:
    """A Runtime behavior identity built only from literal or inert data."""

    return (
        isinstance(value, ast.Call)
        and _unsafe_identity_call(value, imports, rebound, root, proofs, data_expr) is None
    )


def _names_largest_terminal_payload(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> bool:
    """Whether ``value`` is Cayu's own integer for "as large as Cayu stores".

    Every ordinary spelling counts: the imported name, ``tools.NAME`` after
    ``import cayu.tools as tools`` or ``from cayu import tools``, and
    ``cayu.tools.NAME`` after ``import cayu.tools``.
    """

    name = "MAX_TOOL_TERMINAL_PAYLOAD_BYTES"
    if _trusted_symbol(value, imports, rebound, root) == ("cayu.tools", name):
        return True
    if not isinstance(value, ast.Attribute) or value.attr != name:
        return False
    package = value.value
    if isinstance(package, ast.Name):
        return _trusted_symbol(package, imports, rebound, root) == ("cayu", "tools")
    if (
        not isinstance(package, ast.Attribute)
        or package.attr != "tools"
        or not isinstance(package.value, ast.Name)
        or package.value.id != "cayu"
        or "cayu" in rebound
    ):
        return False
    # ``import cayu.tools`` binds the name ``cayu`` and is recorded by its full path.
    binding = imports.get("cayu")
    return binding == ("cayu.tools", None) and not _import_binding_is_project_local(root, binding)


def _unsafe_toolspec_metadata(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    identities: frozenset[str] = frozenset(),
    data_expr: _DataExpr | None = None,
) -> ast.expr | None:
    """Return the sub-expression that makes ToolSpec metadata unprovable, else None.

    A nested literal ``ExecutionProfileBehaviorIdentity(...)``, a module-level
    constant holding one, a pure ``Path`` expression, or a plain data expression
    (f-strings, read-only string methods, comprehensions over plain data) are
    all proven inert.
    """

    def unsafe(item: ast.expr) -> ast.expr | None:
        return _unsafe_toolspec_metadata(
            item, imports, rebound, root, proofs, identities, data_expr
        )

    if isinstance(value, ast.Constant):
        return None
    if _names_largest_terminal_payload(value, imports, rebound, root):
        return None
    if isinstance(value, ast.Name):
        if value.id in identities:
            return None
        proof = proofs.get(value.id)
        if proof is not None and proof.kind == "literal" and proof.line < value.lineno:
            return None
        if data_expr is not None and data_expr(value):
            return None
        return value
    if _stdlib_value_is_inert(value, imports, rebound, root, proofs, data_expr):
        return None
    if data_expr is not None and data_expr(value):
        return None
    if isinstance(value, ast.Attribute):
        if value.attr == "pattern" and isinstance(value.value, ast.Name):
            # A compiled pattern constant's source string.
            proof = proofs.get(value.value.id)
            if proof is not None and proof.kind == "pattern" and proof.line < value.lineno:
                return None
        if _trusted_symbol(
            value.value, imports, rebound, root
        ) in _TOOL_EFFECT_IMPORTS and value.attr in {"NONE", "IDEMPOTENT", "EXTERNAL"}:
            return None
        return value
    if isinstance(value, ast.UnaryOp):
        if _declaration_value_is_inert(value, proofs):
            return None
        return unsafe(value.operand) or value
    if isinstance(value, ast.BinOp):
        # Bounded arithmetic on numbers only; no operators on application objects.
        if _bounded_number(value, proofs) is not None or _metadata_shape(value, proofs) == "str":
            return None
        if (bad := unsafe(value.left)) is not None:
            return bad
        if (bad := unsafe(value.right)) is not None:
            return bad
        return value
    if isinstance(value, ast.JoinedStr):
        for part in value.values:
            if isinstance(part, ast.Constant):
                continue
            if not isinstance(part, ast.FormattedValue):
                return part
            if part.format_spec is not None and not (
                isinstance(part.format_spec, ast.JoinedStr)
                and all(isinstance(item, ast.Constant) for item in part.format_spec.values)
            ):
                return part.format_spec
            if not (
                _declaration_value_is_inert(part.value, proofs)
                or (data_expr is not None and data_expr(part.value))
                or _names_largest_terminal_payload(part.value, imports, rebound, root)
                or _stdlib_value_is_inert(part.value, imports, rebound, root, proofs, data_expr)
            ):
                return unsafe(part.value) or part.value
        return None
    if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
        for item in value.elts:
            target = item.value if isinstance(item, ast.Starred) else item
            if (bad := unsafe(target)) is not None:
                return bad
            if isinstance(item, ast.Starred):
                return target
        return None
    if isinstance(value, ast.Dict):
        for key, item in zip(value.keys, value.values, strict=True):
            if key is None:
                return unsafe(item) or item
            if (bad := unsafe(key)) is not None:
                return bad
            if (bad := unsafe(item)) is not None:
                return bad
        return None
    if isinstance(value, ast.Subscript):
        if _is_environment_read(value):
            return value
        if (
            isinstance(value.value, (ast.Call, ast.Subscript))
            and (bad := unsafe(value.value)) is not None
            and isinstance(bad, ast.Call)
        ):
            return bad
        slice_parts = (
            [part for part in (value.slice.lower, value.slice.upper, value.slice.step) if part]
            if isinstance(value.slice, ast.Slice)
            else [value.slice]
        )
        for part in slice_parts:
            if (bad := unsafe(part)) is not None and isinstance(bad, ast.Call):
                return bad
        return value
    if isinstance(value, ast.Call):
        if (
            _trusted_symbol(value.func, imports, rebound, root)
            in _EXECUTION_PROFILE_IDENTITY_IMPORTS
        ):
            return _unsafe_identity_call(value, imports, rebound, root, proofs, data_expr)
        if (
            isinstance(value.func, ast.Name)
            and value.func.id == "list"
            and "list" not in imports
            and "list" not in rebound
            and len(value.args) == 1
            and not value.keywords
            and _metadata_shape(value.args[0], proofs) == "tuple"
            and unsafe(value.args[0]) is None
        ):
            return None
        if (
            isinstance(value.func, ast.Attribute)
            and not _demonstrated_effect(value)
            and isinstance(value.func.value, (ast.Call, ast.Subscript))
            and (bad := unsafe(value.func.value)) is not None
            and isinstance(bad, ast.Call)
        ):
            return bad
    return value


def _unsafe_toolspec_call(
    call: ast.Call,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    identities: frozenset[str] = frozenset(),
    data_expr: _DataExpr | None = None,
) -> ast.expr | None:
    """Return the unprovable argument expression of a trusted ``ToolSpec(...)``, else None."""
    if _trusted_symbol(call.func, imports, rebound, root) not in _TOOL_SPEC_IMPORTS:
        return call
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            return arg.value
        if (
            bad := _unsafe_toolspec_metadata(
                arg, imports, rebound, root, proofs, identities, data_expr
            )
        ) is not None:
            return bad
    for keyword in call.keywords:
        if keyword.arg is None:
            return keyword.value
        if (
            bad := _unsafe_toolspec_metadata(
                keyword.value, imports, rebound, root, proofs, identities, data_expr
            )
        ) is not None:
            return bad
    return None


def _unsafe_declaration_argument(
    call: ast.Call,
    *,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    identities: frozenset[str],
    data_expr: _DataExpr | None,
    toolspec_data_expr: _DataExpr | None,
    path_data_expr: _DataExpr | None = None,
) -> ast.expr:
    """Point at the unprovable argument of a refused trusted declaration, or *call* itself."""
    trusted = _trusted_symbol(call.func, imports, rebound, root)
    if trusted in _TOOL_SPEC_IMPORTS:
        return (
            _unsafe_toolspec_call(
                call, imports, rebound, root, proofs, identities, toolspec_data_expr
            )
            or call
        )
    if trusted in _EXECUTION_PROFILE_IDENTITY_IMPORTS:
        return _unsafe_identity_call(call, imports, rebound, root, proofs, data_expr) or call
    if trusted is not None and trusted in _CAYU_CONFIGURATION_MODELS:
        return (
            _unsafe_cayu_configuration_model(call, imports, rebound, root, proofs, data_expr)
            or call
        )
    if trusted in _PATH_CONSTRUCTORS:
        return (
            _unsafe_path_call_argument(call, imports, rebound, root, proofs, path_data_expr) or call
        )
    return call


def _runtime_namespace_value_is_inert(
    value: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
    proofs: Mapping[str, _DeclarativeBinding],
    identities: frozenset[str] = frozenset(),
    data_expr: _DataExpr | None = None,
) -> bool:
    """Reviewed immutable Runtime metadata cannot supply descriptor hooks."""
    if isinstance(value, ast.Attribute):
        return _trusted_symbol(value.value, imports, rebound, root) == (
            "cayu.server",
            "ServiceIdentityStoreKind",
        ) and value.attr in {"DEVELOPMENT", "DURABLE"}
    if (
        isinstance(value, ast.Call)
        and _trusted_symbol(value.func, imports, rebound, root) in _TOOL_SPEC_IMPORTS
    ):
        return (
            _unsafe_toolspec_call(value, imports, rebound, root, proofs, identities, data_expr)
            is None
        )
    return _identity_call_is_inert(value, imports, rebound, root, proofs, data_expr)


def _unsafe_class_namespace(
    node: ast.ClassDef,
    *,
    declarative_values: set[ast.expr] | frozenset[ast.expr] = frozenset(),
) -> ast.expr | ast.stmt | None:
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Pass)):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            value = statement.value
            if (
                value is None
                or _literal_collection_is_data_only(value)
                or value in declarative_values
            ):
                continue
            return value
        # Conditional/dynamic namespaces need a richer proof than this bounded
        # local inheritance analysis.
        return statement
    return None


@dataclass(frozen=True)
class _DeclarationGraph:
    modules: frozenset[Path]
    # Every unproven top-level (statement, expression); each blocks its module.
    failures: dict[Path, tuple[tuple[ast.stmt, ast.expr | ast.stmt], ...]]
    # The (statement, expression) failures that do not only depend on another
    # failing definition, so each cause is reported once.
    causes: dict[Path, tuple[tuple[ast.stmt, ast.expr | ast.stmt], ...]]
    # (class, obstacle, subclass modules) for an inert class that cannot be a
    # proven base, reported at the class instead of at each subclass.
    base_obstacles: dict[
        Path, tuple[tuple[ast.ClassDef, ast.expr | ast.stmt, tuple[Path, ...]], ...]
    ]
    blockers: dict[Path, frozenset[Path]]
    migrations: dict[Path, tuple[ProjectDiagnostic, ...]]
    # The prover that accepted application helper calls, for explaining findings.
    helper_calls: HelperCallProver
    # Modules that exhausted recursion during parsing or walking, mapped to line if known.
    too_deep: Mapping[Path, int | None]


def _augments_at_import(trees: Iterable[ast.Module]) -> bool:
    """Whether any module or class body runs an augmented assignment at import.

    ``NAMES += [...]`` and ``CONFIG |= {...}`` change a list, dict or set in
    place, including one another module defined, so while any remain no
    module-level mutable value can be trusted to hold what it was written with.
    """

    def visit(node: ast.AST) -> bool:
        if isinstance(node, ast.AugAssign):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return False
        return any(visit(child) for child in ast.iter_child_nodes(node))

    return any(visit(statement) for tree in trees for statement in tree.body)


def _project_declaration_proofs(
    root: Path, entry_targets: tuple[str, ...] = ()
) -> _DeclarationGraph:
    """Prove ordered bindings to a fixed point, then invalidate unsafe closures.

    No application code is imported. Cyclic imports can re-export already proven
    identities; cyclic inheritance cannot bootstrap a proof. State belongs to
    one scan, so subsequent scans cannot reuse stale source or trust decisions.
    """
    trees: dict[Path, ast.Module] = {}
    dependencies: dict[Path, set[Path]] = {}
    invalid: set[Path] = set()
    invalid_imports: dict[Path, list[ast.stmt]] = {}
    too_deep: dict[Path, int | None] = {}
    pending = list(_application_module_paths(root, entry_targets))
    while pending:
        path = pending.pop()
        if path in trees or path in invalid:
            continue
        if len(trees.keys() | invalid) >= _MAX_DECLARATION_MODULES:
            raise _DeclarationGraphLimit
        if any(part.is_symlink() for part in (path, *path.parents) if part != root):
            invalid.add(path)
            continue
        active_line: list[int | None] = [None]
        try:
            loaded = _load_declaration_module(root, path, active_line)
        except RecursionError:
            too_deep.setdefault(path, active_line[0])
            invalid.add(path)
            continue
        if loaded is None:
            invalid.add(path)
            continue
        tree, edges, file_invalid_imports = loaded
        trees[path] = tree
        dependencies[path] = edges
        if file_invalid_imports:
            invalid.add(path)
            invalid_imports.setdefault(path, []).extend(file_invalid_imports)
        pending.extend(edges - trees.keys() - invalid)

    while True:
        active: list[tuple[Path | None, int | None]] = [(None, None)]
        try:
            return _finalize_declaration_proofs(
                root,
                trees,
                dependencies,
                set(invalid),
                dict(invalid_imports),
                too_deep,
                active,
            )
        except RecursionError:
            bad_path, bad_line = active[0]
            if bad_path is None:
                raise
            too_deep.setdefault(bad_path, bad_line)
            invalid.add(bad_path)
            if bad_path not in trees:
                return _DeclarationGraph(
                    frozenset(trees),
                    {},
                    {},
                    {},
                    {item: frozenset({item}) for item in invalid},
                    {},
                    _helper_call_prover(root, mutable_constants_are_data=False),
                    too_deep,
                )
            trees.pop(bad_path)
            dependencies.pop(bad_path, None)
            invalid_imports.pop(bad_path, None)


def _load_declaration_module(
    root: Path,
    path: Path,
    active_line: list[int | None],
) -> tuple[ast.Module, set[Path], list[ast.stmt]] | None:
    # A namespace directory contributes no executable source, but its
    # explicit children and regular parent initializers still enter the graph.
    if path.is_dir():
        tree: ast.Module | None = ast.Module(body=[], type_ignores=[])
    else:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.as_posix())
        except (OSError, UnicodeError, SyntaxError):
            tree = None
    if tree is not None:
        tree = _without_postponed_annotations(_without_type_checking_blocks(tree))
    if tree is None:
        return None
    edges: set[Path] = set()
    for parent in path.parents:
        if parent == root:
            break
        initializer = parent / "__init__.py"
        if initializer.exists() or initializer.is_symlink():
            edges.add(initializer)
    file_invalid_imports: list[ast.stmt] = []
    for statement in tree.body:
        active_line[0] = getattr(statement, "lineno", None)
        for imported in _import_time_import_nodes(statement):
            modules = (
                [(alias.name, 0) for alias in imported.names]
                if isinstance(imported, ast.Import)
                else [(imported.module, imported.level)]
            )
            for module, level in modules:
                local, target = _project_local_import_module_path(
                    root, importing_path=path, module=module, level=level
                )
                if target is not None:
                    edges.add(target)
                elif local:
                    file_invalid_imports.append(imported)
                if isinstance(imported, ast.ImportFrom):
                    for alias in imported.names:
                        child_module = f"{module}.{alias.name}" if module else alias.name
                        _local, child = _project_local_import_module_path(
                            root, importing_path=path, module=child_module, level=level
                        )
                        if child is not None:
                            edges.add(child)
    return tree, edges, file_invalid_imports


def _finalize_declaration_proofs(
    root: Path,
    trees: dict[Path, ast.Module],
    dependencies: dict[Path, set[Path]],
    invalid: set[Path],
    invalid_imports: dict[Path, list[ast.stmt]],
    too_deep: Mapping[Path, int | None],
    active: list[tuple[Path | None, int | None]],
) -> _DeclarationGraph:
    imports: dict[Path, dict[str, tuple[str, str | None]]] = {}
    rebounds: dict[Path, frozenset[str]] = {}
    unique: dict[Path, set[str]] = {}
    for path, tree in trees.items():
        active[0] = (path, None)
        imports[path] = _import_bindings(tree)
        rebounds[path] = _module_rebound_names(tree)
        counts: dict[str, int] = {}
        for statement in tree.body:
            active[0] = (path, getattr(statement, "lineno", None))
            names = set(_scope_rebound_names([statement], include_imports=True))
            for expression, _scope in _import_time_expression_uses(statement):
                names.update(
                    item.target.id
                    for item in ast.walk(expression)
                    if isinstance(item, ast.NamedExpr) and isinstance(item.target, ast.Name)
                )
            for name in names:
                counts[name] = counts.get(name, 0) + 1
        unique[path] = {name for name, count in counts.items() if count == 1}
        if any(
            alias.name == "*"
            for statement in tree.body
            for imported in _import_time_import_from_nodes(statement)
            for alias in imported.names
        ):
            unique[path] = set()
        for statement in tree.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                names = [alias.asname or alias.name for alias in statement.names]
                unique[path].difference_update(name for name in names if names.count(name) > 1)

    # A list, dict or set constant holds what it was written with only while nothing
    # changes one in place at import (`CONFIG |= {...}`, even from another module).
    found_augment = False
    for path, tree in trees.items():
        if found_augment:
            break
        for statement in tree.body:
            active[0] = (path, getattr(statement, "lineno", None))
            if _augments_at_import((ast.Module(body=[statement], type_ignores=[]),)):
                found_augment = True
                break
    mutable_constants_are_data = not found_augment
    prover = _helper_call_prover(root, mutable_constants_are_data=mutable_constants_are_data)

    def helper_calls_for(path: Path) -> _HelperCalls:
        return lambda call, enclosing, shadowed: (
            prover.check(path, call, enclosing, shadowed).proven
            or prover.check_builtin(path, call, enclosing, shadowed)
        )

    def data_expressions_for(path: Path) -> _DataExpressions:
        return lambda expr, enclosing, shadowed, allow_mutable, allow_helpers: (
            prover.check_data_expression(
                path,
                expr,
                enclosing,
                shadowed,
                allow_mutable_constants=allow_mutable,
                allow_helpers=allow_helpers,
            )
        )

    def prove(
        assumed: Mapping[Path, frozenset[ast.stmt]] | None = None,
    ) -> dict[Path, dict[str, _DeclarativeBinding]]:
        assumed = assumed or {}
        proofs: dict[Path, dict[str, _DeclarativeBinding]] = {path: {} for path in trees}
        inputs: dict[
            Path, tuple[tuple[Path, tuple[tuple[str, _DeclarativeBinding], ...]], ...]
        ] = {}
        # Every successful round establishes at least one source binding. The bound
        # is derived from this finite graph, not from a timeout or optimistic cycle.
        # An assumed class binding can also change kind once (class to model).
        for _ in range((1 + sum(len(names) for names in unique.values())) * (2 if assumed else 1)):
            changed = False
            for path, tree in trees.items():
                incoming = tuple(
                    (target, tuple(proofs.get(target, {}).items()))
                    for target in sorted(dependencies[path])
                    if target != path
                )
                if path in inputs and inputs[path] == incoming:
                    continue
                inputs[path] = incoming
                proven: dict[str, _DeclarativeBinding] = {}
                assumed_here = assumed.get(path, frozenset())
                for node in tree.body:
                    active[0] = (path, getattr(node, "lineno", None))
                    if isinstance(node, ast.ImportFrom):
                        _local, target = _project_local_import_module_path(
                            root, importing_path=path, module=node.module, level=node.level
                        )
                        if target is None:
                            continue
                        imported_proofs = proven if target == path else proofs.get(target, {})
                        for alias in node.names:
                            name = alias.asname or alias.name
                            proof = imported_proofs.get(alias.name)
                            if proof is None:
                                proof = _imported_module_binding(
                                    root, path, node, alias.name, target, trees
                                )
                            if name in unique[path] and proof is not None:
                                proven[name] = replace(proof, line=node.lineno)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.asname is None or alias.asname not in unique[path]:
                                continue
                            _local, target = _project_local_import_module_path(
                                root, importing_path=path, module=alias.name, level=0
                            )
                            # `import a.b as m` binds `a.b` as an attribute of `a`, which
                            # a's initializer can rebind after importing the submodule.
                            parent, _dot, leaf = alias.name.rpartition(".")
                            _local, package = (
                                _project_local_import_module_path(
                                    root, importing_path=path, module=parent, level=0
                                )
                                if parent
                                else (False, None)
                            )
                            if (
                                target is not None
                                and target.suffix == ".py"
                                and target in trees
                                and not (
                                    package is not None
                                    and package.suffix == ".py"
                                    and _module_may_bind_name(package, leaf)
                                )
                            ):
                                proven[alias.asname] = _DeclarativeBinding(
                                    node.lineno, kind="module", module_path=target
                                )
                    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                        target = (
                            node.targets[0]
                            if isinstance(node, ast.Assign) and len(node.targets) == 1
                            else (node.target if isinstance(node, ast.AnnAssign) else None)
                        )
                        if (
                            isinstance(target, ast.Name)
                            and target.id in unique[path]
                            and node.value is not None
                        ):
                            value = node.value

                            def path_data_expr(
                                item: ast.expr,
                                enclosing: ast.expr = value,
                                module_path: Path = path,
                            ) -> bool:
                                return prover.check_data_expression(
                                    module_path,
                                    item,
                                    enclosing,
                                    frozenset(),
                                    allow_helpers=True,
                                )

                            # Mutable collections are never exported as trusted constants.
                            if isinstance(
                                value,
                                (ast.Constant, ast.Tuple, ast.BinOp, ast.UnaryOp, ast.JoinedStr),
                            ) and _declaration_value_is_inert(value, proven):
                                if not any(
                                    isinstance(item, (ast.List, ast.Dict, ast.Set))
                                    for item in ast.walk(value)
                                ):
                                    proven[target.id] = _DeclarativeBinding(
                                        node.lineno,
                                        kind="literal",
                                        metadata_shape=_metadata_shape(value, proven),
                                        number=_bounded_number(value, proven),
                                    )
                            elif (
                                mutable_constants_are_data
                                and isinstance(value, (ast.Dict, ast.List, ast.Set))
                                and _literal_collection_is_data_only(value)
                            ):
                                # Only `MetaData(naming_convention=...)` accepts this kind.
                                proven[target.id] = _DeclarativeBinding(node.lineno, kind="data")
                            elif isinstance(value, ast.Call) and _compiled_pattern_call(
                                value, imports[path], rebounds[path]
                            ):
                                proven[target.id] = _DeclarativeBinding(node.lineno, kind="pattern")
                            elif _path_expression_is_inert(
                                value,
                                imports[path],
                                rebounds[path],
                                root,
                                proven,
                                path_data_expr,
                            ):
                                proven[target.id] = _DeclarativeBinding(node.lineno, kind="path")
                            elif isinstance(
                                value, (ast.Subscript, ast.BinOp)
                            ) and _pydantic_annotation_is_declarative(
                                value,
                                import_bindings=imports[path],
                                rebound_names=rebounds[path],
                                project_root=root,
                                declarative_bases=proven,
                                # Imported aliases resolve strings in the consumer's
                                # namespace, whose schema hooks are not proven here.
                                allow_forward_references=False,
                            ):
                                proven[target.id] = _DeclarativeBinding(
                                    node.lineno, kind="annotation"
                                )
                    elif isinstance(node, ast.FunctionDef) and node.name in unique[path]:
                        if (
                            not node.decorator_list
                            and _unsafe_import_time_expression(
                                node,
                                import_bindings=imports[path],
                                rebound_names=rebounds[path],
                                declarative_identities=frozenset(),
                                declarative_subscriptions=frozenset(),
                                project_root=root,
                                declarative_bases=proven,
                                helper_calls=helper_calls_for(path),
                                data_expressions=data_expressions_for(path),
                            )
                            is None
                        ):
                            proven[node.name] = _DeclarativeBinding(node.lineno, kind="function")
                    elif isinstance(node, ast.ClassDef) and node.name in unique[path]:
                        proof = _class_declaration_proof(
                            root,
                            node,
                            imports[path],
                            rebounds[path],
                            proven,
                            helper_calls=helper_calls_for(path),
                            data_expressions=data_expressions_for(path),
                        )
                        if proof is not None:
                            proven[node.name] = proof
                    if node in assumed_here:
                        for name, binding in _assumed_bindings(
                            root, node, imports[path], rebounds[path], proven
                        ):
                            if name in unique[path]:
                                proven.setdefault(name, binding)
                if proven != proofs[path]:
                    proofs[path] = proven
                    changed = True
            if not changed:
                break
        else:
            raise _DeclarationGraphLimit
        return proofs

    proofs = prove()
    unproven: dict[Path, tuple[tuple[ast.stmt, ast.expr | ast.stmt], ...]] = {}
    for path, tree in trees.items():
        active[0] = (path, None)
        if failed := _module_declaration_failures(
            root, path, tree, proofs[path], helper_calls=prover, active=active
        ):
            unproven[path] = failed
    # Report each failure that remains when every failing definition is assumed
    # to be what it declares. The others only depend on those definitions, so
    # one finding at the cause replaces a finding at every dependent use.
    try:
        assumed_proofs = prove(
            {
                path: frozenset(statement for statement, _ in failed)
                for path, failed in unproven.items()
            }
        )
    except _DeclarationGraphLimit:
        assumed_proofs = proofs
    causes: dict[Path, tuple[tuple[ast.stmt, ast.expr | ast.stmt], ...]] = {}
    base_obstacles: dict[ast.ClassDef, tuple[Path, ast.expr | ast.stmt, list[Path]]] = {}
    for path, failed in unproven.items():
        active[0] = (path, None)
        remaining: list[tuple[ast.stmt, ast.expr | ast.stmt]] = []
        for statement, unsafe in _module_declaration_failures(
            root,
            path,
            trees[path],
            assumed_proofs[path],
            statements=frozenset(statement for statement, _ in failed),
            helper_calls=prover,
            active=active,
        ):
            base_name = (
                unsafe.id
                if isinstance(statement, ast.ClassDef)
                and isinstance(unsafe, ast.Name)
                and any(unsafe is base for base in statement.bases)
                else None
            )
            definition = (
                _local_class_definition(root, trees, unique, path, base_name)
                if base_name is not None
                else None
            )
            if definition is not None:
                active[0] = (definition[1], getattr(definition[2], "lineno", None))
            obstacle = (
                _class_base_obstacle(
                    root,
                    definition[2],
                    imports[definition[1]],
                    rebounds[definition[1]],
                    assumed_proofs[definition[1]],
                )
                if definition is not None
                else None
            )
            if base_name is None or definition is None or obstacle is None:
                remaining.append((statement, unsafe))
                continue
            # The base is inert but cannot be inherited from: report it once
            # where it is defined, and check the rest of this subclass as if
            # its base were proven.
            line, base_path, base = definition
            base_obstacles.setdefault(base, (base_path, obstacle, []))[2].append(path)
            active[0] = (base_path, getattr(base, "lineno", None))
            with_base = {
                **assumed_proofs[path],
                base_name: replace(
                    _class_binding(
                        root,
                        base,
                        imports[base_path],
                        rebounds[base_path],
                        assumed_proofs[base_path],
                    ),
                    line=line,
                ),
            }
            active[0] = (path, getattr(statement, "lineno", None))
            remaining.extend(
                _module_declaration_failures(
                    root,
                    path,
                    trees[path],
                    with_base,
                    statements=frozenset({statement}),
                    helper_calls=prover,
                    active=active,
                )
            )
        if remaining:
            causes[path] = tuple(remaining)
    failures = dict(unproven)
    for path, imported in invalid_imports.items():
        pairs = tuple((item, item) for item in imported)
        failures[path] = tuple(dict.fromkeys((*failures.get(path, ()), *pairs)))
        causes[path] = tuple(dict.fromkeys((*causes.get(path, ()), *pairs)))
    migrations: dict[Path, tuple[ProjectDiagnostic, ...]] = {}
    for path, tree in trees.items():
        active[0] = (path, None)
        if findings := _removed_import_diagnostics(root, path, tree):
            migrations[path] = findings
    invalid.update(failures)
    invalid.update(migrations)
    blockers = {path: {path} if path in invalid else set() for path in trees.keys() | invalid}
    while True:
        changed = False
        for path, edges in dependencies.items():
            inherited = set().union(*(blockers.get(edge, {edge}) for edge in edges))
            if not inherited <= blockers[path]:
                blockers[path].update(inherited)
                changed = True
        if not changed:
            break
    obstacles: dict[Path, list[tuple[ast.ClassDef, ast.expr | ast.stmt, tuple[Path, ...]]]] = {}
    for base, (base_path, obstacle, dependents) in base_obstacles.items():
        obstacles.setdefault(base_path, []).append((base, obstacle, tuple(dependents)))
    return _DeclarationGraph(
        frozenset(trees),
        failures,
        causes,
        {path: tuple(found) for path, found in obstacles.items()},
        {path: frozenset(found) for path, found in blockers.items() if found},
        migrations,
        prover,
        too_deep,
    )


def _class_declaration_proof(
    root: Path,
    node: ast.ClassDef,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    proven: Mapping[str, _DeclarativeBinding],
    *,
    helper_calls: _HelperCalls | None = None,
    data_expressions: _DataExpressions | None = None,
) -> _DeclarativeBinding | None:
    if _class_base_obstacle(root, node, imports, rebound, proven) is not None:
        return None
    if (
        _unsafe_import_time_expression(
            node,
            import_bindings=imports,
            rebound_names=rebound,
            declarative_identities=frozenset(),
            declarative_subscriptions=frozenset(),
            project_root=root,
            declarative_bases=proven,
            helper_calls=helper_calls,
            data_expressions=data_expressions,
        )
        is not None
    ):
        return None
    return _class_binding(root, node, imports, rebound, proven)


def _class_binding(
    root: Path,
    node: ast.ClassDef,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    proven: Mapping[str, _DeclarativeBinding],
) -> _DeclarativeBinding:
    """The kind of binding a class definition declares, once it is proven."""
    enum_members = _enum_declaration_members(node, imports, rebound, root)
    pydantic = any(_is_pydantic_base(base, imports, proven) for base in node.bases)
    serializers = (
        frozenset().union(
            *(
                proven[base.id].serializer_methods
                for base in node.bases
                if isinstance(base, ast.Name) and base.id in proven
            )
        )
        if pydantic
        else frozenset()
    )
    unproven_returns: frozenset[str] = frozenset()
    if pydantic:
        class_bindings = _scope_rebound_names(node.body, include_imports=True)
        class_scope = rebound | class_bindings
        unproven_returns = (
            frozenset().union(
                *(
                    proven[base.id].unproven_method_returns
                    for base in node.bases
                    if isinstance(base, ast.Name) and base.id in proven
                )
            )
            # Pydantic removes field attributes, exposing inherited methods again.
            - frozenset(
                statement.name
                for statement in node.body
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
        )
        unproven_returns |= frozenset(
            statement.name
            for statement in node.body
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not _deferred_return_is_declarative(
                node,
                statement,
                import_bindings=imports,
                rebound_names=rebound,
                project_root=root,
                declarative_bases=proven,
            )
        )
        serializers |= frozenset(
            statement.name
            for statement in node.body
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(
                _pydantic_serializer_is_declarative(
                    decorator,
                    import_bindings=imports,
                    rebound_names=class_scope,
                    project_root=root,
                )
                for decorator in statement.decorator_list
            )
        )
    table = any(
        _is_sqlalchemy_base(base, imports, proven) for base in node.bases
    ) or _is_sqlalchemy_mixin(node, imports, rebound, root)
    return _DeclarativeBinding(
        node.lineno,
        "model"
        if pydantic
        else "table"
        if table
        else "enum"
        if enum_members is not None
        else "class",
        enum_members,
        serializer_methods=serializers,
        unproven_method_returns=unproven_returns,
        plain_frozen_dataclass=_plain_frozen_dataclass(node, imports, rebound, root, proven),
    )


def _class_base_obstacle(
    root: Path,
    node: ast.ClassDef,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    proven: Mapping[str, _DeclarativeBinding],
) -> ast.expr | ast.stmt | None:
    """Return what keeps an otherwise inert class from being a proven base.

    Defining such a class can be safe, but a subclass would run its hook, or
    inherit from something the proof cannot follow, when it is defined.
    """
    enum_members = _enum_declaration_members(node, imports, rebound, root)
    pydantic = any(_is_pydantic_base(base, imports, proven) for base in node.bases)
    for decorator in node.decorator_list:
        if (
            pydantic
            or enum_members is not None
            or not _dataclass_decorator_is_declarative(decorator, imports, rebound, root)
        ):
            return decorator
    if node.keywords:
        return node.keywords[0].value
    for item in node.body:
        if _import_time_statement_may_bind_name(item, "__init_subclass__"):
            return item
    if enum_members is None:
        for base in node.bases:
            if not _class_base_is_declarative(
                base,
                project_root=root,
                import_bindings=imports,
                rebound_names=rebound,
                declarative_bases=proven,
                require_inert_metaclass=True,
            ):
                return base
    return None


def _dataclass_decorator_is_declarative(
    decorator: ast.expr,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> bool:
    """``@dataclass`` with literal options generates methods and runs no hooks."""
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if _trusted_symbol(target, imports, rebound, root) != ("dataclasses", "dataclass"):
        return False
    return not isinstance(decorator, ast.Call) or (
        not decorator.args
        and all(
            keyword.arg is not None and isinstance(keyword.value, ast.Constant)
            for keyword in decorator.keywords
        )
    )


def _enum_declaration_members(
    node: ast.ClassDef,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    root: Path,
) -> frozenset[str] | None:
    if len(node.bases) != 1 or _trusted_symbol(node.bases[0], imports, rebound, root) not in {
        ("enum", "Enum"),
        ("enum", "StrEnum"),
        ("enum", "IntEnum"),
    }:
        return None
    members: set[str] = set()
    for statement in node.body:
        if isinstance(statement, ast.Pass) or (
            isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
        ):
            continue
        if not (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and not statement.targets[0].id.startswith("_")
            and isinstance(statement.value, ast.Constant)
            and type(statement.value.value) in {str, int}
        ):
            return None
        members.add(statement.targets[0].id)
    return frozenset(members)


def _module_declaration_failures(
    root: Path,
    path: Path,
    tree: ast.Module,
    bases: Mapping[str, _DeclarativeBinding],
    *,
    statements: frozenset[ast.stmt] | None = None,
    helper_calls: HelperCallProver | None = None,
    active: list[tuple[Path | None, int | None]] | None = None,
) -> tuple[tuple[ast.stmt, ast.expr | ast.stmt], ...]:
    """Return each unproven top-level statement with the expression to report.

    *statements* rechecks only those statements, each without any binding it
    declares itself, so an assumed binding cannot justify its own definition.
    """
    bindings = _import_bindings(tree)
    rebound = _module_rebound_names(tree)
    identity_lines = _declarative_identity_lines(
        tree, import_bindings=bindings, rebound_names=rebound
    )
    subscriptions = _declarative_subscription_names(root, tree)
    prover = helper_calls

    def proven_helper_call(call: ast.Call, enclosing: ast.expr, shadowed: frozenset[str]) -> bool:
        return prover is not None and (
            prover.check(path, call, enclosing, shadowed).proven
            or prover.check_builtin(path, call, enclosing, shadowed)
        )

    def proven_data_expression(
        expression: ast.expr,
        enclosing: ast.expr,
        shadowed: frozenset[str],
        allow_mutable_constants: bool | None,
        allow_helpers: bool,
    ) -> bool:
        return prover is not None and prover.check_data_expression(
            path,
            expression,
            enclosing,
            shadowed,
            allow_mutable_constants=allow_mutable_constants,
            allow_helpers=allow_helpers,
        )

    failures: list[tuple[ast.stmt, ast.expr | ast.stmt]] = []
    for statement in tree.body:
        if statements is not None and statement not in statements:
            continue
        if active is not None:
            active[0] = (path, getattr(statement, "lineno", None))
        if _import_time_statement_may_bind_name(statement, "__getattr__"):
            failures.append((statement, statement))
            continue
        unsafe: ast.expr | ast.stmt | None = next(
            (
                imported
                for imported in _import_time_import_from_nodes(statement)
                if not _project_local_import_from_is_declarative(
                    root, importing_path=path, node=imported
                )
            ),
            None,
        )
        if unsafe is None:
            own = (
                _scope_rebound_names([statement], include_imports=True)
                if statements is not None
                else frozenset()
            )
            unsafe = _unsafe_import_time_expression(
                statement,
                import_bindings=bindings,
                rebound_names=rebound,
                declarative_identities=_identities_before(identity_lines, statement),
                declarative_subscriptions=subscriptions,
                project_root=root,
                declarative_bases=(
                    {name: proof for name, proof in bases.items() if name not in own}
                    if own
                    else bases
                ),
                helper_calls=proven_helper_call,
                data_expressions=proven_data_expression if prover is not None else None,
            )
        if unsafe is not None:
            failures.append((statement, unsafe))
    return tuple(failures)


def _assumed_bindings(
    root: Path,
    node: ast.stmt,
    imports: Mapping[str, tuple[str, str | None]],
    rebound: frozenset[str],
    proven: Mapping[str, _DeclarativeBinding],
) -> tuple[tuple[str, _DeclarativeBinding], ...]:
    """What a failing definition declares, for finding what else fails.

    These bindings only decide which findings are reported. They never prove a
    module, and the definition itself is still a finding.
    """
    if isinstance(node, ast.ClassDef):
        return ((node.name, _class_binding(root, node, imports, rebound, proven)),)
    if isinstance(node, ast.FunctionDef):
        return ((node.name, _DeclarativeBinding(node.lineno, kind="function")),)
    target = (
        node.targets[0]
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        else node.target
        if isinstance(node, ast.AnnAssign) and node.value is not None
        else None
    )
    # A failing type alias still declares a type. Any other failing assignment
    # holds a computed object, so its uses are findings of their own.
    value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
    if isinstance(target, ast.Name) and (
        isinstance(value, ast.Subscript)
        or (isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr))
    ):
        return ((target.id, _DeclarativeBinding(node.lineno, kind="annotation")),)
    return ()


def _local_class_definition(
    root: Path,
    trees: Mapping[Path, ast.Module],
    unique: Mapping[Path, set[str]],
    path: Path,
    name: str,
) -> tuple[int, Path, ast.ClassDef] | None:
    """Follow a uniquely bound name through explicit local imports to its class.

    Returns the line that binds the name in the first module, then the class.
    """
    seen: set[tuple[Path, str]] = set()
    line: int | None = None
    while (path, name) not in seen and len(seen) < 64:
        seen.add((path, name))
        tree = trees.get(path)
        if tree is None or name not in unique.get(path, ()):
            return None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                return node.lineno if line is None else line, path, node
            if isinstance(node, ast.ImportFrom):
                alias = next(
                    (alias for alias in node.names if (alias.asname or alias.name) == name), None
                )
                if alias is None:
                    continue
                _local, target = _project_local_import_module_path(
                    root, importing_path=path, module=node.module, level=node.level
                )
                if target is None:
                    return None
                line = node.lineno if line is None else line
                path, name = target, alias.name
                break
        else:
            return None
    return None


def _imported_class_base_is_declarative(
    root: Path,
    binding: tuple[str, str | None],
) -> bool:
    module = binding[0]
    if _import_binding_is_project_local(root, binding):
        return False
    if module == "cayu" or module.startswith("cayu."):
        return True
    return binding in {
        ("abc", "ABC"),
        ("http.server", "ThreadingHTTPServer"),
        ("http.server", "BaseHTTPRequestHandler"),
        ("pydantic", "BaseModel"),
        _SQLALCHEMY_BASE,
        ("enum", "Enum"),
        ("enum", "IntEnum"),
        ("enum", "StrEnum"),
        ("typing", "Protocol"),
        ("typing_extensions", "Protocol"),
        # Typed record declarations: annotations and literal defaults only.
        ("typing", "NamedTuple"),
        ("typing", "TypedDict"),
        ("typing_extensions", "NamedTuple"),
        ("typing_extensions", "TypedDict"),
        *_REVIEWED_LIBRARY_BASES,
    }


def _import_binding_is_project_local(
    root: Path,
    binding: tuple[str, str | None],
) -> bool:
    module = binding[0]
    if module.startswith("."):
        return True
    parts = module.split(".")
    for source_root in _scaffold_source_roots(root):
        for length in range(1, len(parts) + 1):
            candidate = source_root.joinpath(*parts[:length])
            if (
                length == 1
                and parts[0] == "cayu"
                and candidate.is_dir()
                and _is_running_cayu_package(candidate)
            ):
                continue
            if (
                candidate.is_dir()
                or candidate.is_symlink()
                or candidate.with_suffix(".py").is_file()
                or candidate.with_suffix(".py").is_symlink()
            ):
                return True
    return False


def _imported_subscription_is_declarative(
    root: Path,
    binding: tuple[str, str | None],
) -> bool:
    if not _imported_class_base_is_declarative(root, binding):
        module = binding[0]
        # Only the real packages' classes: a project-local module of the same
        # name could define an effectful __class_getitem__.
        if module == "contextlib":
            # The generic context-manager ABCs only build typing aliases.
            return not _import_binding_is_project_local(root, binding) and binding[1] in {
                "AbstractContextManager",
                "AbstractAsyncContextManager",
            }
        if binding == ("pydantic", "ModelWrapValidatorHandler"):
            # The typed handler a wrap model validator receives.
            return not _import_binding_is_project_local(root, binding)
        if binding == ("sqlalchemy.orm", "Mapped"):
            # A model column's annotation, evaluated without postponed annotations.
            return not _import_binding_is_project_local(root, binding)
        return module in {
            "collections",
            "collections.abc",
            "os",
            "re",
            "subprocess",
            "typing",
        } or module.startswith("typing.")
    return True


def _declarative_subscription_names(root: Path, tree: ast.Module) -> frozenset[str]:
    import_bindings = _import_bindings(tree)
    rebound_names = _module_rebound_names(tree)
    candidates: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            value = node.value
        else:
            continue
        literal_initializer = isinstance(
            value, (ast.Constant, ast.Dict, ast.List, ast.Set, ast.Tuple)
        )
        copied_literal_export = (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "list"
            and "list" not in import_bindings
            and "list" not in rebound_names
            and len(value.args) == 1
            and not value.keywords
            and isinstance(value.args[0], ast.Name)
            and _imported_literal_collection_export(root, import_bindings.get(value.args[0].id))
        )
        if isinstance(target, ast.Name) and (literal_initializer or copied_literal_export):
            candidates.add(target.id)
    store_counts = {
        name: sum(
            isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store) and item.id == name
            for item in ast.walk(tree)
        )
        for name in candidates
    }
    other_bindings = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    other_bindings.update(_import_bindings(tree))
    return frozenset(
        name for name in candidates if store_counts[name] == 1 and name not in other_bindings
    )


def _imported_literal_collection_export(
    root: Path,
    binding: tuple[str, str | None] | None,
) -> bool:
    if binding is None or binding[1] is None or binding[0].startswith("."):
        return False
    path = root.joinpath(*binding[0].split(".")).with_suffix(".py")
    if not path.is_file() or path.is_symlink():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeError, SyntaxError, RecursionError):
        return False
    symbol = binding[1]
    definitions: list[ast.expr | None] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == symbol for target in node.targets):
                definitions.append(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == symbol:
                definitions.append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                definitions.append(None)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for imported in node.names:
                if (imported.asname or imported.name.split(".")[0]) == symbol:
                    definitions.append(None)
    try:
        return len(definitions) == 1 and _literal_collection_is_data_only(definitions[0])
    except RecursionError:
        return False


def _literal_collection_is_data_only(expression: ast.expr | None) -> bool:
    if isinstance(expression, ast.Constant):
        return True
    if isinstance(expression, (ast.List, ast.Set, ast.Tuple)):
        return all(_literal_collection_is_data_only(item) for item in expression.elts)
    if isinstance(expression, ast.Dict):
        return all(
            key is not None
            and _literal_collection_is_data_only(key)
            and _literal_collection_is_data_only(value)
            for key, value in zip(expression.keys, expression.values, strict=True)
        )
    return False


def _import_time_definition_nodes(
    node: ast.stmt,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, ...]:
    definitions: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef] = []

    def add_suite(statements: list[ast.stmt]) -> None:
        for statement in statements:
            definitions.extend(_import_time_definition_nodes(statement))

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        definitions.append(node)
    elif isinstance(node, ast.ClassDef):
        definitions.append(node)
        add_suite(node.body)
    elif isinstance(node, ast.If):
        add_suite(node.orelse if _is_main_guard(node.test) else node.body + node.orelse)
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        add_suite(node.body)
        add_suite(node.orelse)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        add_suite(node.body)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        add_suite(node.body)
        for handler in node.handlers:
            add_suite(handler.body)
        add_suite(node.orelse)
        add_suite(node.finalbody)
    elif isinstance(node, ast.Match):
        for case in node.cases:
            add_suite(case.body)
    return tuple(definitions)


def _import_time_class_nodes(node: ast.stmt) -> tuple[ast.ClassDef, ...]:
    return tuple(
        definition
        for definition in _import_time_definition_nodes(node)
        if isinstance(definition, ast.ClassDef)
    )


def _import_time_decorator_uses(
    node: ast.stmt,
    *,
    class_rebound_names: frozenset[str] = frozenset(),
) -> tuple[tuple[ast.expr, frozenset[str]], ...]:
    uses: list[tuple[ast.expr, frozenset[str]]] = []

    def add_suite(statements: list[ast.stmt], scope: frozenset[str]) -> None:
        for statement in statements:
            uses.extend(
                _import_time_decorator_uses(
                    statement,
                    class_rebound_names=scope,
                )
            )

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        uses.extend((decorator, class_rebound_names) for decorator in node.decorator_list)
    elif isinstance(node, ast.ClassDef):
        uses.extend((decorator, class_rebound_names) for decorator in node.decorator_list)
        for statement, scope in zip(node.body, _ordered_class_scopes(node.body), strict=True):
            add_suite([statement], scope)
    elif isinstance(node, ast.If):
        add_suite(
            node.orelse if _is_main_guard(node.test) else node.body + node.orelse,
            class_rebound_names,
        )
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        add_suite(node.body, class_rebound_names)
        add_suite(node.orelse, class_rebound_names)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        add_suite(node.body, class_rebound_names)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        add_suite(node.body, class_rebound_names)
        for handler in node.handlers:
            add_suite(handler.body, class_rebound_names)
        add_suite(node.orelse, class_rebound_names)
        add_suite(node.finalbody, class_rebound_names)
    elif isinstance(node, ast.Match):
        for case in node.cases:
            add_suite(case.body, class_rebound_names)
    return tuple(uses)


def _import_time_metaclasses(node: ast.stmt) -> tuple[ast.expr, ...]:
    return tuple(
        keyword.value
        for class_node in _import_time_class_nodes(node)
        for keyword in class_node.keywords
        if keyword.arg == "metaclass"
    )


def _import_time_class_base_uses(
    node: ast.stmt,
    *,
    class_rebound_names: frozenset[str] = frozenset(),
) -> tuple[tuple[ast.expr, frozenset[str]], ...]:
    uses: list[tuple[ast.expr, frozenset[str]]] = []

    def add_suite(statements: list[ast.stmt], scope: frozenset[str]) -> None:
        for statement in statements:
            uses.extend(
                _import_time_class_base_uses(
                    statement,
                    class_rebound_names=scope,
                )
            )

    if isinstance(node, ast.ClassDef):
        uses.extend((base, class_rebound_names) for base in node.bases)
        for statement, scope in zip(node.body, _ordered_class_scopes(node.body), strict=True):
            add_suite([statement], scope)
    elif isinstance(node, ast.If):
        add_suite(
            node.orelse if _is_main_guard(node.test) else node.body + node.orelse,
            class_rebound_names,
        )
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        add_suite(node.body, class_rebound_names)
        add_suite(node.orelse, class_rebound_names)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        add_suite(node.body, class_rebound_names)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        add_suite(node.body, class_rebound_names)
        for handler in node.handlers:
            add_suite(handler.body, class_rebound_names)
        add_suite(node.orelse, class_rebound_names)
        add_suite(node.finalbody, class_rebound_names)
    elif isinstance(node, ast.Match):
        for case in node.cases:
            add_suite(case.body, class_rebound_names)
    return tuple(uses)


def _import_bindings(tree: ast.Module) -> dict[str, tuple[str, str | None]]:
    bindings: dict[str, tuple[str, str | None]] = {}
    ambiguous: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                local_name = alias.asname or alias.name.partition(".")[0]
                if local_name in bindings:
                    ambiguous.add(local_name)
                bindings[local_name] = (alias.name, None)
        elif isinstance(node, ast.ImportFrom) and (node.module is not None or node.level > 0):
            module = "." * node.level + (node.module or "")
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                if local_name in bindings:
                    ambiguous.add(local_name)
                bindings[local_name] = (module, alias.name)
    if any(
        isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
        for node in ast.walk(tree)
    ):
        ambiguous.update(bindings)
        ambiguous.update(vars(builtins))
    # Retain an opaque binding instead of making an ambiguous import look like
    # an unshadowed builtin (for example tuple or classmethod).
    return {**bindings, **{name: ("<ambiguous>", None) for name in ambiguous}}


def _module_rebound_names(tree: ast.Module) -> frozenset[str]:
    return _scope_rebound_names(tree.body, include_imports=False) | _nested_import_names(tree.body)


def _nested_import_names(statements: list[ast.stmt]) -> frozenset[str]:
    names: set[str] = set()

    def add_suite(suite: list[ast.stmt]) -> None:
        for statement in suite:
            if isinstance(statement, ast.Import):
                names.update(
                    alias.asname or alias.name.partition(".")[0] for alias in statement.names
                )
            elif isinstance(statement, ast.ImportFrom):
                names.update(
                    alias.asname or alias.name for alias in statement.names if alias.name != "*"
                )
            elif isinstance(statement, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                add_suite(statement.body)
                add_suite(statement.orelse)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                add_suite(statement.body)
            elif isinstance(statement, (ast.Try, ast.TryStar)):
                add_suite(statement.body)
                for handler in statement.handlers:
                    add_suite(handler.body)
                add_suite(statement.orelse)
                add_suite(statement.finalbody)
            elif isinstance(statement, ast.Match):
                for case in statement.cases:
                    add_suite(case.body)

    # Direct imports are represented precisely by _import_bindings. Imports in
    # module-level control flow are conditional/rebindable and must fail closed.
    for statement in statements:
        if isinstance(statement, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            add_suite(statement.body)
            add_suite(statement.orelse)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            add_suite(statement.body)
        elif isinstance(statement, (ast.Try, ast.TryStar)):
            add_suite(statement.body)
            for handler in statement.handlers:
                add_suite(handler.body)
            add_suite(statement.orelse)
            add_suite(statement.finalbody)
        elif isinstance(statement, ast.Match):
            for case in statement.cases:
                add_suite(case.body)
    return frozenset(names)


_SEQUENTIAL_CLASS_STATEMENTS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.Import,
    ast.ImportFrom,
    ast.Pass,
)


def _ordered_class_scopes(body: list[ast.stmt]) -> tuple[frozenset[str], ...]:
    """Class-body names each statement can observe while it is evaluated.

    A class body runs top to bottom, and a def, class or assignment evaluates its
    decorators, defaults, annotations and value before binding its own names, so
    it sees only earlier bindings. Loops, conditionals, other compound statements
    and walrus expressions may observe later bindings; they get the whole scope.
    """

    whole = _scope_rebound_names(body, include_imports=True)
    scopes: list[frozenset[str]] = []
    bound: set[str] = set()
    for statement in body:
        sequential = isinstance(statement, _SEQUENTIAL_CLASS_STATEMENTS) and not any(
            isinstance(child, ast.NamedExpr) for child in ast.walk(statement)
        )
        scopes.append(frozenset(bound) if sequential else whole)
        bound |= _scope_rebound_names([statement], include_imports=True)
    return tuple(scopes)


_TYPE_CHECKING_FLAGS = frozenset(
    {("typing", "TYPE_CHECKING"), ("typing_extensions", "TYPE_CHECKING")}
)


def _without_type_checking_blocks(tree: ast.Module) -> ast.Module:
    """Empty the body of each module-level `if TYPE_CHECKING:`, which never runs.

    `typing.TYPE_CHECKING` is false at run time, so the imports under it only serve type
    checkers and annotations. The flag must come straight from `typing` (or
    `typing_extensions`) and never be rebound in the module; the `else` branch still runs.
    """

    imports = _import_bindings(tree)
    rebound = _module_rebound_names(tree)

    def is_flag(test: ast.expr) -> bool:
        if isinstance(test, ast.Name):
            return test.id not in rebound and imports.get(test.id) in _TYPE_CHECKING_FLAGS
        return (
            isinstance(test, ast.Attribute)
            and test.attr == "TYPE_CHECKING"
            and isinstance(test.value, ast.Name)
            and test.value.id not in rebound
            and imports.get(test.value.id) in {("typing", None), ("typing_extensions", None)}
        )

    def strip(statements: list[ast.stmt]) -> None:
        for statement in statements:
            if isinstance(statement, ast.If) and is_flag(statement.test):
                statement.body = [ast.copy_location(ast.Pass(), statement.body[0])]
                strip(statement.orelse)
            elif not isinstance(statement, ast.ClassDef):
                for suite in _import_time_suites(statement):
                    strip(suite)

    strip(tree.body)
    return tree


def _without_postponed_annotations(tree: ast.Module) -> ast.Module:
    """Drop annotations that Python does not evaluate at import.

    Under ``from __future__ import annotations`` an undecorated function's
    parameter and return annotations stay strings until something introspects
    them. Decorated functions keep theirs because decorators such as
    ``functools.singledispatch`` or Pydantic validators can evaluate them.
    Variable annotations at module level and in plain classes become the
    strings Python stores; see `_postpone_variable_annotations`.
    """

    if not any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    ):
        return tree
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.decorator_list:
            node.returns = None
            arguments = node.args
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if argument is not None:
                    argument.annotation = None
    shadowed = _module_rebound_names(tree)
    if any(
        isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
        for node in ast.walk(tree)
    ):
        shadowed |= {"object"}
    _postpone_variable_annotations(tree.body, shadowed)
    return tree


def _import_time_suites(statement: ast.stmt) -> tuple[list[ast.stmt], ...]:
    """The suites of a compound statement at module or class level, which run at import.

    A function's body runs only when it is called, so a function has none.
    """

    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ()
    return (
        getattr(statement, "body", []),
        getattr(statement, "orelse", []),
        getattr(statement, "finalbody", []),
        *(handler.body for handler in getattr(statement, "handlers", [])),
        *(case.body for case in getattr(statement, "cases", [])),
    )


def _postpone_variable_annotations(statements: list[ast.stmt], shadowed: frozenset[str]) -> None:
    """Replace the annotation of each variable that Python leaves unevaluated with its text.

    Python stores such an annotation as a string, so the scan sees the string it
    would see for a quoted annotation; the assigned value still runs and stays
    scanned. A class keeps its annotations when anything may read them as the
    class is created: a decorator such as ``@dataclass``, a base such as
    ``BaseModel``, ``NamedTuple`` or ``TypedDict`` and its ``__init_subclass__``,
    a metaclass or other class keyword, or type parameters. Only a class with no
    base other than the builtin ``object`` is plain. ``shadowed`` holds the names
    that may not mean the builtin in the enclosing scopes.
    """

    for statement in statements:
        if isinstance(statement, ast.AnnAssign):
            statement.annotation = ast.copy_location(
                ast.Constant(ast.unparse(statement.annotation)), statement.annotation
            )
        elif isinstance(statement, ast.ClassDef):
            if not (
                statement.decorator_list
                or statement.keywords
                or getattr(statement, "type_params", None)
                or any(
                    not (isinstance(base, ast.Name) and base.id == "object")
                    for base in statement.bases
                )
                or (statement.bases and "object" in shadowed)
            ):
                _postpone_variable_annotations(
                    statement.body,
                    shadowed | _scope_rebound_names(statement.body, include_imports=True),
                )
        else:
            for suite in _import_time_suites(statement):
                _postpone_variable_annotations(suite, shadowed)


def _scope_rebound_names(
    statements: list[ast.stmt],
    *,
    include_imports: bool,
) -> frozenset[str]:
    names: set[str] = set()

    def add_target(target: ast.expr) -> None:
        names.update(
            item.id
            for item in ast.walk(target)
            if isinstance(item, ast.Name) and isinstance(item.ctx, (ast.Store, ast.Del))
        )

    def add_expression(expression: ast.expr | None) -> None:
        if expression is None:
            return
        for item in ast.walk(expression):
            if isinstance(item, ast.NamedExpr):
                add_target(item.target)

    def add_suite(suite: list[ast.stmt]) -> None:
        for statement in suite:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(statement.name)
                for decorator in statement.decorator_list:
                    add_expression(decorator)
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for default in (*statement.args.defaults, *statement.args.kw_defaults):
                        add_expression(default)
                else:
                    for base in statement.bases:
                        add_expression(base)
                    for keyword in statement.keywords:
                        add_expression(keyword.value)
            elif include_imports and isinstance(statement, ast.Import):
                names.update(
                    alias.asname or alias.name.partition(".")[0] for alias in statement.names
                )
            elif include_imports and isinstance(statement, ast.ImportFrom):
                names.update(
                    alias.asname or alias.name for alias in statement.names if alias.name != "*"
                )
            elif isinstance(statement, (ast.Assign, ast.Delete)):
                for target in statement.targets:
                    add_target(target)
                if isinstance(statement, ast.Assign):
                    add_expression(statement.value)
            elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
                add_target(statement.target)
                add_expression(statement.value)
            elif isinstance(statement, (ast.For, ast.AsyncFor)):
                add_target(statement.target)
                add_expression(statement.iter)
                add_suite(statement.body)
                add_suite(statement.orelse)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                for item in statement.items:
                    add_expression(item.context_expr)
                    if item.optional_vars is not None:
                        add_target(item.optional_vars)
                add_suite(statement.body)
            elif isinstance(statement, (ast.If, ast.While)):
                add_expression(statement.test)
                add_suite(statement.body)
                add_suite(statement.orelse)
            elif isinstance(statement, (ast.Try, ast.TryStar)):
                add_suite(statement.body)
                for handler in statement.handlers:
                    if handler.name is not None:
                        names.add(handler.name)
                    add_suite(handler.body)
                add_suite(statement.orelse)
                add_suite(statement.finalbody)
            elif isinstance(statement, ast.Match):
                add_expression(statement.subject)
                for case in statement.cases:
                    names.update(
                        item.name
                        for item in ast.walk(case.pattern)
                        if isinstance(item, (ast.MatchAs, ast.MatchStar)) and item.name is not None
                    )
                    names.update(
                        item.rest
                        for item in ast.walk(case.pattern)
                        if isinstance(item, ast.MatchMapping) and item.rest is not None
                    )
                    add_expression(case.guard)
                    add_suite(case.body)
            elif isinstance(statement, ast.Expr):
                add_expression(statement.value)
            elif isinstance(statement, ast.Assert):
                add_expression(statement.test)
                add_expression(statement.msg)
            elif isinstance(statement, ast.Raise):
                add_expression(statement.exc)
                add_expression(statement.cause)

    add_suite(statements)
    return frozenset(names)


def _declarative_identity_lines(
    tree: ast.Module,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
) -> dict[str, int]:
    """Map module constants that hold a literal identity to their assignment line.

    A name qualifies only when that assignment is its sole module-level binding,
    so no import, definition or later assignment can replace what it holds.
    Callers admit a use only after this line: earlier, the name is unbound or
    still holds something else.
    """

    if (
        import_bindings.get("ExecutionProfileBehaviorIdentity")
        not in _EXECUTION_PROFILE_IDENTITY_IMPORTS
        or "ExecutionProfileBehaviorIdentity" in rebound_names
    ):
        return {}
    binding_counts: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and node.value is None:
            continue  # A bare annotation declares a type; it binds nothing.
        for name in _scope_rebound_names([node], include_imports=True) | _nested_import_names(
            [node]
        ):
            binding_counts[name] = binding_counts.get(name, 0) + 1
    lines: dict[str, int] = {}
    for node in tree.body:
        targets: tuple[ast.expr, ...] = ()
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets = tuple(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = (node.target,)
            value = node.value
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "ExecutionProfileBehaviorIdentity"
        ):
            continue
        for target in targets:
            if isinstance(target, ast.Name) and binding_counts.get(target.id) == 1:
                lines[target.id] = node.lineno
    return lines


def _identities_before(identity_lines: Mapping[str, int], statement: ast.stmt) -> frozenset[str]:
    return frozenset(name for name, line in identity_lines.items() if line < statement.lineno)


def _import_time_expression_uses(
    node: ast.stmt,
    *,
    class_rebound_names: frozenset[str] = frozenset(),
) -> tuple[tuple[ast.expr, frozenset[str]], ...]:
    expressions: list[tuple[ast.expr, frozenset[str]]] = []

    def add(expression: ast.expr) -> None:
        expressions.append((expression, class_rebound_names))

    def add_suite(statements: list[ast.stmt]) -> None:
        for statement in statements:
            expressions.extend(
                _import_time_expression_uses(
                    statement,
                    class_rebound_names=class_rebound_names,
                )
            )

    if isinstance(node, ast.Expr):
        add(node.value)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            add(target)
        add(node.value)
    elif isinstance(node, ast.AugAssign):
        add(node.target)
        add(node.value)
    elif isinstance(node, ast.AnnAssign):
        add(node.target)
        add(node.annotation)
        if node.value is not None:
            add(node.value)
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for expression in node.decorator_list:
            add(expression)
        for expression in node.args.defaults:
            add(expression)
        for expression in node.args.kw_defaults:
            if expression is not None:
                add(expression)
        for expression in _argument_annotations(node.args):
            add(expression)
        if node.returns is not None:
            add(node.returns)
    elif isinstance(node, ast.ClassDef):
        for expression in (*node.decorator_list, *node.bases):
            add(expression)
        for keyword in node.keywords:
            add(keyword.value)
        for statement, class_scope in zip(node.body, _ordered_class_scopes(node.body), strict=True):
            expressions.extend(
                _import_time_expression_uses(
                    statement,
                    class_rebound_names=class_scope,
                )
            )
    elif isinstance(node, ast.If):
        add(node.test)
        if _is_main_guard(node.test):
            add_suite(node.orelse)
        else:
            add_suite(node.body)
            add_suite(node.orelse)
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        add(node.target)
        add(node.iter)
        add_suite(node.body)
        add_suite(node.orelse)
    elif isinstance(node, ast.While):
        add(node.test)
        add_suite(node.body)
        add_suite(node.orelse)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            add(item.context_expr)
            if item.optional_vars is not None:
                add(item.optional_vars)
        add_suite(node.body)
    elif isinstance(node, (ast.Try, ast.TryStar)):
        add_suite(node.body)
        for handler in node.handlers:
            if handler.type is not None:
                add(handler.type)
            add_suite(handler.body)
        add_suite(node.orelse)
        add_suite(node.finalbody)
    elif isinstance(node, ast.Match):
        add(node.subject)
        for case in node.cases:
            if case.guard is not None:
                add(case.guard)
            add_suite(case.body)
    elif isinstance(node, ast.Assert):
        add(node.test)
        if node.msg is not None:
            add(node.msg)
    elif isinstance(node, ast.Raise):
        if node.exc is not None:
            add(node.exc)
        if node.cause is not None:
            add(node.cause)
    elif isinstance(node, ast.Delete):
        for target in node.targets:
            add(target)
    return tuple(expressions)


def _is_annotation_part(statement: ast.stmt, node: ast.AST) -> bool:
    """Whether ``node`` lies in a variable, parameter or return annotation of ``statement``."""

    for item in ast.walk(statement):
        if isinstance(item, (ast.AnnAssign, ast.arg)):
            annotation = item.annotation
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotation = item.returns
        else:
            continue
        if annotation is not None and any(part is node for part in ast.walk(annotation)):
            return True
    return False


def _argument_annotations(arguments: ast.arguments) -> tuple[ast.expr, ...]:
    annotations = [
        argument.annotation
        for argument in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if argument.annotation is not None
    ]
    if arguments.vararg is not None and arguments.vararg.annotation is not None:
        annotations.append(arguments.vararg.annotation)
    if arguments.kwarg is not None and arguments.kwarg.annotation is not None:
        annotations.append(arguments.kwarg.annotation)
    return tuple(annotations)


def _is_main_guard(expression: ast.expr) -> bool:
    return (
        isinstance(expression, ast.Compare)
        and isinstance(expression.left, ast.Name)
        and expression.left.id == "__name__"
        and len(expression.ops) == 1
        and isinstance(expression.ops[0], ast.Eq)
        and len(expression.comparators) == 1
        and isinstance(expression.comparators[0], ast.Constant)
        and expression.comparators[0].value == "__main__"
    )


class _EvaluatedCallCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)


def _evaluated_calls(expression: ast.expr) -> tuple[ast.Call, ...]:
    collector = _EvaluatedCallCollector()
    collector.visit(expression)
    return tuple(collector.calls)


class _EvaluatedAttributeCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.attributes: list[ast.Attribute] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.attributes.append(node)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)


def _evaluated_attributes(expression: ast.expr) -> tuple[ast.Attribute, ...]:
    collector = _EvaluatedAttributeCollector()
    collector.visit(expression)
    return tuple(collector.attributes)


class _EvaluatedSubscriptCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.subscripts: list[ast.Subscript] = []

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.subscripts.append(node)
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)


def _evaluated_subscripts(expression: ast.expr) -> tuple[ast.Subscript, ...]:
    collector = _EvaluatedSubscriptCollector()
    collector.visit(expression)
    return tuple(collector.subscripts)


def _private_collection_update_is_inert(
    call: ast.Call,
    *,
    declarative_collections: frozenset[str],
) -> bool:
    if not (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "append"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in _INERT_GENERATED_COLLECTION_NAMES
        and call.func.value.id in declarative_collections
        and not call.keywords
        and len(call.args) == 1
    ):
        return False
    # These are machine-owned list seams. Keep the exception intentionally
    # narrower than Python's expression grammar: a plain name lookup or literal
    # cannot invoke user code, while attributes, formatting, operators,
    # subscriptions, unpacking, and calls all can.
    return isinstance(call.args[0], (ast.Constant, ast.Name))


def _empty_immutable_collection(
    value: ast.expr,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
) -> bool:
    """``frozenset()`` or ``tuple()``: an empty value with no descriptor hooks."""
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in {"frozenset", "tuple"}
        and value.func.id not in import_bindings
        and value.func.id not in rebound_names
        and not value.args
        and not value.keywords
    )


_DATACLASS_FIELD_FLAGS = frozenset({"compare", "hash", "init", "kw_only", "repr"})
_BUILTIN_COLLECTION_FACTORIES = frozenset({"dict", "frozenset", "list", "set", "tuple"})


def _dataclass_field_is_declarative(
    call: ast.Call,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
) -> bool:
    """``field(default=...)`` with literals, a builtin collection factory or a lambda."""

    function = call.func
    is_field = (
        isinstance(function, ast.Name)
        and function.id not in rebound_names
        and import_bindings.get(function.id) == ("dataclasses", "field")
    ) or (
        isinstance(function, ast.Attribute)
        and function.attr == "field"
        and isinstance(function.value, ast.Name)
        and function.value.id not in rebound_names
        and import_bindings.get(function.value.id) == ("dataclasses", None)
    )
    if not is_field or call.args:
        return False
    for keyword in call.keywords:
        if keyword.arg == "default_factory":
            factory = keyword.value
            # The dataclass decorator stores the factory; instances call it.
            if isinstance(factory, ast.Lambda):
                if factory.args.defaults or any(factory.args.kw_defaults):
                    return False
            elif not (
                isinstance(factory, ast.Name)
                and factory.id in _BUILTIN_COLLECTION_FACTORIES
                and factory.id not in import_bindings
                and factory.id not in rebound_names
            ):
                return False
        elif keyword.arg in _DATACLASS_FIELD_FLAGS | {"default"}:
            if not _literal_collection_is_data_only(keyword.value):
                return False
        else:
            return False
    return True


def _memoizing_decorator_call_is_declarative(
    call: ast.Call,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
) -> bool:
    """``lru_cache(maxsize=..., typed=...)`` with literal options."""

    function = call.func
    is_lru_cache = (
        isinstance(function, ast.Name)
        and function.id not in rebound_names
        and import_bindings.get(function.id) == ("functools", "lru_cache")
    ) or (
        isinstance(function, ast.Attribute)
        and function.attr == "lru_cache"
        and isinstance(function.value, ast.Name)
        and function.value.id not in rebound_names
        and import_bindings.get(function.value.id) == ("functools", None)
    )
    return (
        is_lru_cache
        and len(call.args) <= 1
        and all(_literal_collection_is_data_only(argument) for argument in call.args)
        and all(
            keyword.arg in {"maxsize", "typed"} and _literal_collection_is_data_only(keyword.value)
            for keyword in call.keywords
        )
    )


# Proves a module-level application function call: (call, enclosing expression,
# class-body names visible at the call).
_HelperCalls = Callable[[ast.Call, ast.expr, frozenset[str]], bool]
# Proves an inert plain-data expression: (expression, enclosing expression,
# class-body names visible at the expression, allow_mutable_constants, allow_helpers).
_DataExpressions = Callable[[ast.expr, ast.expr, frozenset[str], bool | None, bool], bool]


def _helper_call_prover(root: Path, *, mutable_constants_are_data: bool) -> HelperCallProver:
    """A prover for one scan, reading the same reviewed call forms as the module check."""
    namespaces: dict[Path, tuple[dict[str, tuple[str, str | None]], frozenset[str]] | None] = {}

    def resolve_import(path: Path, module: str | None, level: int) -> tuple[bool, Path | None]:
        return _project_local_import_module_path(
            root, importing_path=path, module=module, level=level
        )

    def reviewed_call(path: Path, call: ast.Call) -> bool:
        if path not in namespaces:
            tree = _parsed_module(path)
            namespaces[path] = (
                None if tree is None else (_import_bindings(tree), _module_rebound_names(tree))
            )
        namespace = namespaces[path]
        if namespace is None:
            return False
        import_bindings, rebound_names = namespace
        trusted = _trusted_symbol(call.func, import_bindings, rebound_names, root)
        if trusted in _PATH_CONSTRUCTORS or trusted in _EXECUTION_PROFILE_IDENTITY_IMPORTS:
            return True
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr in _PATH_COMPUTING_METHODS
            and isinstance(call.func.value, ast.Call)
            and _trusted_symbol(call.func.value.func, import_bindings, rebound_names, root)
            in _PATH_CONSTRUCTORS
        ):
            return True
        return _import_call_is_declarative(
            call,
            import_bindings=import_bindings,
            rebound_names=rebound_names,
            declarative_identities=frozenset(),
        )

    return HelperCallProver(
        root=root,
        resolve_import=resolve_import,
        reviewed_call=reviewed_call,
        mutable_constants_are_data=mutable_constants_are_data,
        appendable_collections=_INERT_GENERATED_COLLECTION_NAMES,
    )


def _import_call_is_declarative(
    call: ast.Call,
    *,
    import_bindings: Mapping[str, tuple[str, str | None]],
    rebound_names: frozenset[str],
    declarative_identities: frozenset[str],
) -> bool:
    benign_forms = (
        _dataclass_field_is_declarative,
        _memoizing_decorator_call_is_declarative,
    )
    if any(
        form(call, import_bindings=import_bindings, rebound_names=rebound_names)
        for form in benign_forms
    ):
        return True
    if isinstance(call.func, ast.Name):
        name = call.func.id
        if name in rebound_names:
            return False
        if name in {"frozenset", "list", "tuple"}:
            return name not in import_bindings
        expected_imports = {
            "AgentSpec": ("cayu", "AgentSpec"),
            "dataclass": ("dataclasses", "dataclass"),
        }
        if name in expected_imports:
            return import_bindings.get(name) == expected_imports[name]
        if name in {"configured_model", "configured_provider_name"}:
            return import_bindings.get(name) in {
                ("configuration", name),
                ("configuration.settings", name),
            }
        return False
    if not isinstance(call.func, ast.Attribute):
        return False
    if (
        call.func.attr == "compile"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "re"
    ):
        return import_bindings.get("re") == ("re", None) and "re" not in rebound_names
    if call.func.attr == "join":
        return isinstance(call.func.value, ast.Constant) and isinstance(call.func.value.value, str)
    if (
        call.func.attr == "getLogger"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "logging"
    ):
        # Registers a named logger in-process; no I/O or handler configuration.
        return (
            import_bindings.get("logging") == ("logging", None)
            and "logging" not in rebound_names
            and not call.keywords
            and len(call.args) <= 1
            and all(
                (isinstance(argument, ast.Name) and argument.id == "__name__")
                or (isinstance(argument, ast.Constant) and isinstance(argument.value, str))
                for argument in call.args
            )
        )
    if call.func.attr == "model_dump":
        return (
            isinstance(call.func.value, ast.Name) and call.func.value.id in declarative_identities
        )
    return False


def _check_registration_provenance(
    manifest: AppManifest,
) -> tuple[ProjectDiagnostic, ...]:
    diagnostics: list[ProjectDiagnostic] = []
    for agent in manifest.agents:
        provenance = agent.registration_provenance
        if provenance.location != "agents/registration.py":
            diagnostics.append(
                _diagnostic(
                    code="SCAFFOLD_REGISTRATION_PROVENANCE_DRIFT",
                    path=f"agents.{agent.name}.registration_provenance",
                    message=(
                        f"Agent {agent.name!r} was registered from "
                        f"{provenance.location or provenance.kind!r}, not "
                        "'agents/registration.py'."
                    ),
                    hint=(
                        "Perform explicit register_agent(...) calls in "
                        "agents/registration.py and call that seam from app.py."
                    ),
                    parameters={
                        "agent": agent.name,
                        "observed_location": provenance.location,
                    },
                )
            )
    return tuple(diagnostics)


def _diagnostic(
    *,
    code: str,
    path: str,
    message: str,
    hint: str,
    parameters: Mapping[str, object],
    severity: DiagnosticSeverity = DiagnosticSeverity.WARNING,
    tags: tuple[str, ...] = ("authoring", "configuration", "deploy"),
    documentation_anchor: str = _DOCS,
) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code=code,
        severity=severity,
        subject="scaffold",
        path=path,
        message=message,
        hint=hint,
        tags=tags,
        parameters=parameters,
        documentation_anchor=documentation_anchor,
        verification_command=_VERIFY,
    )


def _filter(
    diagnostics: tuple[ProjectDiagnostic, ...],
    *,
    tags: frozenset[str],
    deploy_only: bool,
) -> tuple[ProjectDiagnostic, ...]:
    selected = diagnostics
    if deploy_only:
        selected = tuple(item for item in selected if "deploy" in item.tags)
    if tags:
        selected = tuple(item for item in selected if tags.intersection(item.tags))
    return selected
