from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, output_destination, terminal_safe
from cayu.cli.project import (
    CayuProject,
    ProjectError,
    build_project_app,
    build_project_service,
    project_context,
    project_model_agents,
    resolve_project,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.runtime.checks import (
        ProjectCheckReport,
        ProjectControlPlaneCheckEvidence,
        ProjectDiagnostic,
    )
    from cayu.runtime.manifest import AppManifest
    from cayu.runtime.service_manifest import PublicServiceManifest


# `DiagnosticSeverity` values, lowest first, written out so building the parser does not
# import the runtime's checks; a test keeps them equal.
SEVERITY_CHOICES = ("info", "warning", "error")


def add_check_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "check",
        help="Validate a booted Cayu project with actionable diagnostics.",
        description=(
            "Validate a booted Cayu project with actionable diagnostics. "
            "Run `cayu guide diagnostics` to interpret stable finding codes."
        ),
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Override project discovery with a module:factory target.",
    )
    add_output_options(parser, default="table")
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Run checks carrying this tag (repeatable).",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="Run only checks that gate deployment.",
    )
    parser.add_argument(
        "--fail-on",
        choices=SEVERITY_CHOICES,
        default="error",
        help="Lowest severity that exits 1 (default: error).",
    )


def run_check(args: argparse.Namespace) -> int:
    try:
        with output_destination(args.output):
            return _run_check(args)
    except OSError as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 2


def _run_check(args: argparse.Namespace) -> int:
    from cayu.cli._dashboard_parts import dashboard_parts_findings
    from cayu.cli._dashboard_upgrade import dashboard_source_findings
    from cayu.cli._membership_copies import membership_copy_findings
    from cayu.cli.scaffold_check import filter_findings, import_blocking_findings
    from cayu.runtime.checks import AVAILABLE_CHECK_TAGS

    requested_tags = frozenset(args.tag)
    unknown = requested_tags - AVAILABLE_CHECK_TAGS
    if unknown:
        message = f"Unknown check tags: {', '.join(sorted(unknown))}."
        _render_invocation_error(message, as_json=args.output_format == "json")
        return 2
    try:
        project = resolve_project(args.target, command="cayu check")
        report = check_project(project, tags=requested_tags, deploy_only=args.deploy)
        report = _with_diagnostics(
            report,
            filter_findings(
                (
                    *serve_ui_findings(project.root),
                    *serve_identity_proxy_findings(project.root),
                    *dashboard_parts_findings(project.root),
                    *dashboard_source_findings(project.root),
                    *membership_copy_findings(project.root),
                ),
                tags=requested_tags,
                deploy_only=args.deploy,
            ),
        )
        if not import_blocking_findings(report.diagnostics):
            # Resolving the target imports project code; keep the source-safety stop.
            report = _with_diagnostics(
                report,
                filter_findings(
                    serve_inbox_access_findings(project.root),
                    tags=requested_tags,
                    deploy_only=args.deploy,
                ),
            )
        if (
            args.deploy
            and (not requested_tags or "deploy" in requested_tags)
            # Auth resolution can import project code; preserve the source-safety stop.
            and not import_blocking_findings(report.diagnostics)
        ):
            report = _with_diagnostics(report, _cloud_manifest_findings(project.root))
    except Exception as exc:
        message = (
            str(exc)
            if isinstance(exc, ProjectError)
            else f"Application factory failed ({type(exc).__name__}): {exc}"
        )
        _render_invocation_error(message, as_json=args.output_format == "json")
        return 2
    return _render_report(args, report)


def serve_ui_findings(root: Path) -> tuple[ProjectDiagnostic, ...]:
    """Check `[tool.cayu.serve] ui`, the built web app `cayu serve` serves at `/`: a
    directory with an `index.html`, and nothing at its top level that Cayu's own routes
    answer. `cayu serve` also refuses one that shadows the project's routes."""

    from cayu._web_app_files import RESERVED_PREFIXES, WebAppError, check_web_app_directory
    from cayu.cli.project import discover_cayu_project_configuration
    from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

    discovered = discover_cayu_project_configuration(discovery_keys=("factory",), start=root)
    serve = None if discovered is None else discovered.config.get("serve")
    if not isinstance(serve, dict) or "ui" not in serve:
        return ()
    ui = serve["ui"]

    def finding(code: str, message: str, hint: str) -> ProjectDiagnostic:
        return ProjectDiagnostic(
            code=code,
            severity=DiagnosticSeverity.ERROR,
            subject="cayu serve",
            path="pyproject.toml:[tool.cayu.serve].ui",
            message=message,
            hint=hint,
            tags=("deploy",),
            documentation_anchor="cayu guide references#server",
            verification_command="cayu serve --dev",
        )

    if not isinstance(ui, str) or not ui.strip():
        return (
            finding(
                "SERVE_UI_INVALID",
                "[tool.cayu.serve].ui must be the path of a directory holding a built web app.",
                'Set it to the build\'s output directory, such as ui = "web/static".',
            ),
        )
    # Cayu's API and Developer dashboard, Cayu Cloud's router, and the browser client.
    reserved = (*RESERVED_PREFIXES, "/client.js", "/client.d.ts")
    try:
        check_web_app_directory(root / ui.strip(), reserved)
    except WebAppError as exc:
        missing = exc.reason == "missing"
        return (
            finding(
                "SERVE_UI_MISSING" if missing else "SERVE_UI_SHADOWS_ROUTES",
                str(exc),
                "Build the web app and commit its output, which a deployment serves as it is."
                if missing
                else "Rename that file or folder; Cayu's own routes always answer first.",
            ),
        )
    return ()


def serve_identity_proxy_findings(root: Path) -> tuple[ProjectDiagnostic, ...]:
    """Check `[tool.cayu.serve.identity_proxy]`, the people `cayu serve --identity-proxy`
    signs in as: every person has a subject and a known role and only known keys, and
    `default` names one of them. `cayu serve` refuses the table otherwise, even with
    `--dev` or without `--identity-proxy`, so a deployment would not start."""

    from cayu._development_people import parse_identity_proxy_table
    from cayu.cli.project import discover_cayu_project_configuration
    from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

    discovered = discover_cayu_project_configuration(discovery_keys=("factory",), start=root)
    serve = None if discovered is None else discovered.config.get("serve")
    if not isinstance(serve, dict) or "identity_proxy" not in serve:
        return ()
    try:
        parse_identity_proxy_table(serve["identity_proxy"])
    except ValueError as exc:
        return (
            ProjectDiagnostic(
                code="SERVE_IDENTITY_PROXY_INVALID",
                severity=DiagnosticSeverity.ERROR,
                subject="cayu serve",
                path="pyproject.toml:[tool.cayu.serve.identity_proxy]",
                message=f"`cayu serve` refuses this table: {exc}",
                hint=(
                    "Give each [[tool.cayu.serve.identity_proxy.people]] a subject and "
                    "optionally org, role (admin, developer or member), name and email."
                ),
                # Every `cayu serve` reads the table, so a deployed one refuses it too.
                tags=("configuration", "deploy"),
                documentation_anchor="cayu guide references#server",
                verification_command="cayu serve --identity-proxy",
            ),
        )
    return ()


def serve_inbox_access_findings(root: Path) -> tuple[ProjectDiagnostic, ...]:
    """Check `[tool.cayu.serve] inbox_access`: a `module:function` target that loads and
    is callable."""

    from cayu.cli._project_imports import target_origin_mismatch
    from cayu.cli._targets import TargetResolutionError, load_target
    from cayu.cli.project import discover_cayu_project_configuration, project_context
    from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

    discovered = discover_cayu_project_configuration(discovery_keys=("factory",), start=root)
    serve = None if discovered is None else discovered.config.get("serve")
    if not isinstance(serve, dict) or "inbox_access" not in serve:
        return ()
    target = serve["inbox_access"]

    # Auth needs no check here: outside --dev, `cayu serve` refuses to start without
    # it, whether it comes from [tool.cayu.serve].auth, --auth or --identity-proxy,
    # and the auth checks report that; under --dev serve skips the rule and says so.
    unresolvable = None
    if not isinstance(target, str) or not target.strip():
        unresolvable = "it must be a MODULE:FUNCTION string"
    else:
        stripped_target = target.strip()
        try:
            with project_context(root):
                mismatch = target_origin_mismatch(root, stripped_target)
                if mismatch is not None:
                    raise ProjectError(mismatch)
                built = load_target(
                    stripped_target, label="Serve inbox access target", normalize_errors=True
                )
        except ProjectError:
            raise
        except TargetResolutionError as exc:
            unresolvable = str(exc)
        except (Exception, SystemExit) as exc:
            unresolvable = f"importing it raised {type(exc).__name__}: {exc}"
        else:
            if not callable(built):
                unresolvable = f"{target} is not callable"
    if unresolvable is None:
        return ()
    return (
        ProjectDiagnostic(
            code="SERVE_INBOX_ACCESS_UNRESOLVABLE",
            severity=DiagnosticSeverity.ERROR,
            subject="cayu serve",
            path="pyproject.toml:[tool.cayu.serve].inbox_access",
            message=f"`cayu serve` cannot load [tool.cayu.serve].inbox_access: {unresolvable}.",
            hint=(
                "Point it at a function that takes the app and returns an InboxAccess rule, "
                'such as "cayu.server.inbox:resource_access_rule".'
            ),
            tags=("configuration",),
            documentation_anchor="cayu guide references#server",
            verification_command="cayu serve --identity-proxy",
        ),
    )


def _hand_over_findings(root: Path, app: CayuApp) -> tuple[ProjectDiagnostic, ...]:
    """The declared task types a deploy would interrupt for good.

    With `[worker] until_idle = true`, Cayu Cloud stops the worker's run once a later Release
    serves and starts that Release's. A task the run holds goes on there only when it is
    restartable.
    """

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_project import CloudProjectManifest
    from cayu.runtime.checks import DiagnosticSeverity, ProjectDiagnostic

    path = root / "cayu-cloud.toml"
    if not path.is_file():
        return ()
    try:
        manifest = CloudProjectManifest.load(path)
    except CloudApiError:
        # `_cloud_manifest_findings` reports it.
        return ()
    if manifest.worker is None or not manifest.worker.until_idle:
        return ()
    lost = sorted(
        spec.name
        for spec in app.list_task_types()
        if spec.creation is None or not spec.creation.restartable
    )
    if not lost:
        return ()
    return (
        ProjectDiagnostic(
            code="WORKER_HAND_OVER_LOSES_TASKS",
            severity=DiagnosticSeverity.WARNING,
            subject="cayu worker",
            path="cayu-cloud.toml:[worker].until_idle",
            message=(
                "`[worker] until_idle = true` has a deploy stop the worker's run, and these "
                f"declared task types aren't restartable: {', '.join(lost)}. A task of one that "
                "the run holds is fenced and doesn't run again."
            ),
            hint=(
                "Declare each with TaskCreationDefaults(restartable=True), save its steps with "
                "task_steps and claim its effects with act_once. Or leave until_idle out and run "
                "`cayu worker NAME --until-idle`, whose run finishes on its own release."
            ),
            tags=("configuration", "deploy"),
            documentation_anchor="cayu guide diagnostics#worker-hand-over-loses-tasks",
            verification_command="cayu check --deploy --json",
        ),
    )


def _cloud_manifest_findings(root: Path) -> tuple[ProjectDiagnostic, ...]:
    """Check the same local web command and upload inputs as Cloud init/deploy, that
    `uv.lock` matches `pyproject.toml`, that the `[worker]` command starts as many
    processes as its worker accepts, and whether Cloud can start it only when work is due.

    Keep this at the CLI entrance: Cloud's service check itself calls
    ``check_project``, and Doctor/non-deploy checks do not check a Cloud manifest.
    """

    from cayu.cli._cloud_api import CloudApiError
    from cayu.cli._cloud_deploy_check import check_serve_can_start, lock_out_of_date_findings
    from cayu.cli._cloud_project import CloudProjectManifest
    from cayu.cli._serve_readiness import is_cayu_serve_command
    from cayu.cli._worker_process_check import worker_command_findings, worker_wake_findings

    path = root / "cayu-cloud.toml"
    if not path.exists() and not path.is_symlink():
        return ()
    try:
        manifest = CloudProjectManifest.load(path)
    except CloudApiError as exc:
        raise ProjectError(str(exc)) from exc
    # Cayu Cloud builds every Agent from uv.lock, whatever its processes are.
    findings: tuple[ProjectDiagnostic, ...] = lock_out_of_date_findings(root)
    if manifest.worker is not None:
        command_findings = worker_command_findings(
            root, manifest.worker.command, manifest.runtime_environment or {}
        )
        wake_findings = worker_wake_findings(
            root,
            manifest.worker.command,
            until_idle=manifest.worker.until_idle,
            woken_only_by_cloud=manifest.worker.woken_only_by_cloud,
        )
        seen = {(item.code, item.path) for item in command_findings}
        findings += command_findings + tuple(
            item for item in wake_findings if (item.code, item.path) not in seen
        )
    if manifest.web is None or not is_cayu_serve_command(manifest.web.command):
        return findings
    serve_findings, reason = check_serve_can_start(
        root, manifest.web.command, check_auth_source=True
    )
    if reason is not None and not serve_findings:
        raise ProjectError(reason)
    return findings + serve_findings


def check_project(
    project: CayuProject,
    *,
    tags: frozenset[str] = frozenset(),
    deploy_only: bool = False,
) -> ProjectCheckReport:
    """Check a production project, retaining source-only reports when it cannot load."""

    from cayu.cli._check_keys import lent_memory_evidence_key
    from cayu.cli._editing_scope_check import editing_scope_findings
    from cayu.cli._knowledge_check_triggers import knowledge_check_trigger_findings
    from cayu.cli._local_alias_keys import keyring_required_diagnostic
    from cayu.cli._mandatory_control_check import mandatory_control_findings
    from cayu.cli._project_imports import installed_project_mismatch, target_origin_mismatch
    from cayu.cli.project_control_plane import (
        build_project_control_plane_context,
        close_project_control_plane_context,
    )
    from cayu.cli.scaffold_check import (
        application_load_failed_diagnostic,
        application_not_imported_diagnostic,
        check_declared_scaffold_source,
        filter_findings,
        import_blocking_findings,
    )
    from cayu.runtime.checks import DiagnosticSeverity, ProjectControlPlaneCheckEvidence
    from cayu.runtime.public_authority import _AliasStoreKeyringRequired

    model_agents = project_model_agents(project.root)
    source_errors = False
    try:
        all_source_diagnostics = check_declared_scaffold_source(
            project.root,
            entry_targets=project.factory_targets,
        )
        source_diagnostics = filter_findings(
            all_source_diagnostics,
            tags=tags,
            deploy_only=deploy_only,
        )
        # Never import code that failed the import-safety check, whatever the
        # requested tags. Blocking findings are always reported, even outside the
        # requested tags: they stopped every other check, so a tagged run must
        # not pass having checked nothing. Other source errors still let the
        # app load and be checked.
        blocking_source_diagnostics = import_blocking_findings(all_source_diagnostics)
        if blocking_source_diagnostics:
            outside_selection = tuple(
                item for item in blocking_source_diagnostics if item not in source_diagnostics
            )
            return _source_only_report(
                (
                    *source_diagnostics,
                    *outside_selection,
                    application_not_imported_diagnostic(
                        blocking_source_diagnostics,
                        outside_selection=len(outside_selection),
                    ),
                )
            )
        # Only reported errors may stand in for a factory failure below.
        source_errors = any(
            item.severity is DiagnosticSeverity.ERROR for item in source_diagnostics
        )
        if deploy_only:
            mismatch = installed_project_mismatch(project.root)
            if mismatch is not None:
                raise ProjectError(mismatch)
        control_plane_context = build_project_control_plane_context(
            project.root,
            mode="production",
        )
        try:
            with (
                project_context(project.root),
                lent_memory_evidence_key(project.root) as lent_memory_key,
            ):
                for factory_target in project.factory_targets:
                    origin_mismatch = target_origin_mismatch(project.root, factory_target)
                    if origin_mismatch is not None:
                        raise ProjectError(origin_mismatch)
                service = (
                    None
                    if project.service_target is None
                    else build_project_service(
                        project.service_target,
                        mode="production",
                        command="Check",
                        project_context=control_plane_context,
                    )
                )
                app = (
                    build_project_app(project.target, command="Check")
                    if service is None
                    else service.cayu_app
                )
                manifest = app.describe(project_root=project.root)
            key_findings = _key_findings(
                project.root, app, lent_memory_key=lent_memory_key, deploy=deploy_only
            )
            key_findings += knowledge_check_trigger_findings(project.root, app)
            key_findings += editing_scope_findings(project.root)
            key_findings += mandatory_control_findings(project.root, app, manifest)
            check_evidence = ProjectControlPlaneCheckEvidence(
                project_identity_configured=(control_plane_context.project_identity_configured),
                eval_store_configured=control_plane_context.eval_store_configured,
                service_context=(
                    "not_applicable"
                    if service is None
                    else (
                        "attached"
                        if service.project_control_plane_context_attached
                        else "migration_required"
                    )
                ),
            )
            report = build_project_check_report(
                project.root,
                manifest,
                service_manifest=None if service is None else service.manifest,
                project_control_plane=check_evidence,
                entry_targets=project.factory_targets,
                tags=tags,
                deploy_only=deploy_only,
                model_agents=model_agents,
            )
            if deploy_only:
                from cayu.cli._artifact_store_check import local_artifact_store_findings

                key_findings += local_artifact_store_findings(project.root, app)
                key_findings += _hand_over_findings(project.root, app)
            report = _with_diagnostics(
                report, filter_findings(key_findings, tags=tags, deploy_only=deploy_only)
            )
        finally:
            close_project_control_plane_context(control_plane_context)
    except _AliasStoreKeyringRequired as exc:
        # The local database, not the project's code, stopped the factory.
        return _source_only_report(
            (*source_diagnostics, keyring_required_diagnostic(exc, root=project.root))
        )
    except Exception as exc:
        if source_errors and not isinstance(exc, ProjectError):
            # Source drift often explains a factory failure; keep it visible.
            return _source_only_report(
                (*source_diagnostics, application_load_failed_diagnostic(exc))
            )
        raise

    return report


def _key_findings(
    root: Path, app: CayuApp, *, lent_memory_key: bool, deploy: bool
) -> tuple[ProjectDiagnostic, ...]:
    """Keys this run lacks: a lent memory evidence key, a review without a keyring or
    without a purpose apps can request it with."""

    from cayu.approvals.review import HUMAN_REVIEW_KEY_ENV
    from cayu.cli._check_keys import (
        lent_memory_key_diagnostic,
        review_without_keyring_diagnostic,
        review_without_purpose_diagnostic,
        tool_argument_review_check,
    )
    from cayu.cli._python_source import source_recursion_diagnostic

    findings: list[ProjectDiagnostic] = []
    if lent_memory_key:
        findings.append(lent_memory_key_diagnostic(deploy=deploy))
    if app._public_authority_alias_codec is None and not app.human_review_configured:
        module, unreadable = tool_argument_review_check(root)
        if module is not None:
            findings.append(
                review_without_keyring_diagnostic(
                    module, review_key_set=HUMAN_REVIEW_KEY_ENV in os.environ
                )
            )
        findings.extend(source_recursion_diagnostic(path) for path in unreadable)
    if app.human_review_configured and app.human_review_purpose is None:
        findings.append(review_without_purpose_diagnostic())
    return tuple(findings)


def build_project_check_report(
    project_root: Path,
    manifest: AppManifest,
    *,
    service_manifest: PublicServiceManifest | None,
    project_control_plane: ProjectControlPlaneCheckEvidence,
    entry_targets: tuple[str, ...] = (),
    tags: frozenset[str] = frozenset(),
    deploy_only: bool = False,
    model_agents: bool | None = None,
) -> ProjectCheckReport:
    """Build the exact structured check report shared by check and doctor.

    *entry_targets* are the factory targets that were loaded, so the source
    findings cover the same modules as the check that ran before the import.
    """

    from cayu.cli.scaffold_check import check_declared_scaffold
    from cayu.runtime.checks import check_manifest

    effective_model_agents = (
        project_model_agents(project_root) if model_agents is None else model_agents
    )
    report = check_manifest(
        manifest,
        service_manifest=service_manifest,
        project_control_plane=project_control_plane,
        tags=tags,
        deploy_only=deploy_only,
        model_agents=effective_model_agents,
    )
    scaffold_diagnostics = check_declared_scaffold(
        project_root,
        manifest,
        entry_targets=entry_targets,
        tags=tags,
        deploy_only=deploy_only,
    )
    return _with_diagnostics(report, scaffold_diagnostics)


def _with_diagnostics(
    report: ProjectCheckReport, diagnostics: tuple[ProjectDiagnostic, ...]
) -> ProjectCheckReport:
    if not diagnostics:
        return report
    return report.model_copy(
        update={
            "diagnostics": tuple(
                sorted(
                    (*report.diagnostics, *diagnostics),
                    key=lambda item: (item.severity.value, item.code, item.path),
                )
            )
        }
    )


def _source_only_report(
    diagnostics: tuple[ProjectDiagnostic, ...],
) -> ProjectCheckReport:
    """Return stable findings without claiming that a project manifest was loaded."""

    from cayu.runtime.checks import ProjectCheckReport, ServiceCheckEvidence

    return ProjectCheckReport(
        manifest_fingerprint="unavailable",
        diagnostics=tuple(
            sorted(diagnostics, key=lambda item: (item.severity.value, item.code, item.path))
        ),
        service_evidence=ServiceCheckEvidence(
            control_plane_access="not_evaluated",
            service_contract="not_declared",
            application_security="not_evaluated",
            configuration="not_applicable",
            host_owned_behavior="unverified_outside_contract",
            security_verification_command="pytest -q tests/test_public_service_security.py",
        ),
    )


def _render_report(args: argparse.Namespace, report: ProjectCheckReport) -> int:
    from cayu.runtime.checks import DiagnosticSeverity, severity_at_least

    if args.output_format == "json":
        print(report.model_dump_json(indent=2))
    else:
        print(_render_human(report))
    threshold = DiagnosticSeverity(args.fail_on)
    return (
        1 if any(severity_at_least(item.severity, threshold) for item in report.diagnostics) else 0
    )


def _render_invocation_error(message: str, *, as_json: bool) -> None:
    if as_json:
        print(
            json.dumps(
                {
                    "schema_version": "1",
                    "error": {"code": "PROJECT_CHECK_FAILED", "message": message},
                },
                sort_keys=True,
            )
        )
    else:
        print(f"error: {terminal_safe(message, keep_lines=True)}", file=sys.stderr)


def _render_human(report: ProjectCheckReport) -> str:
    if not report.diagnostics:
        return f"OK: no qualifying findings ({report.manifest_fingerprint[:12]})."
    lines = []
    for item in report.diagnostics:
        lines.append(f"{item.severity.value.upper()} {item.code} {item.path}: {item.message}")
        if item.hint:
            lines.append(f"  Fix: {item.hint}")
        if item.documentation_anchor:
            lines.append(f"  Docs: {item.documentation_anchor}")
        lines.append(f"  Verify: {item.verification_command}")
    # Findings quote project files (TOML keys, file names) that may carry escape sequences.
    return terminal_safe("\n".join(lines), keep_lines=True)
