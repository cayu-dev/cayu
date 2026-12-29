"""Local deploy check run by `cayu cloud deploy` and `cayu cloud init`.

Cayu Cloud starts a public service's web process with `cayu serve`, which refuses to
start a production service while `check_public_service_deployment` reports anything.
This runs the same `cayu check --deploy` report locally, through the check library, so
that refusal shows up before the upload instead of as a web process that exits 1. It
also runs `cayu check --deploy`'s `[worker]` check, so a `cayu worker` command that
would refuse to start is caught here too.
"""

from __future__ import annotations

import contextlib
import json
import shlex
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from cayu._operator_credentials import ENVIRONMENT_OPERATOR_AUTH_TARGET
from cayu.cli._cloud_project import deploy_upload_includes
from cayu.cli._project_imports import installed_project_mismatch, target_origin_mismatch
from cayu.cli._serve_readiness import (
    GENERATED_AUTH_MODULE,
    environment_auth_unavailable_reason,
    environment_auth_upgrade_edits,
    is_cayu_serve_command,
    lock_installs_server_extra,
    lock_out_of_date_reason,
    serve_auth_state,
    server_extra_edit,
    server_extra_state,
)
from cayu.cli._targets import TargetResolutionError, load_target
from cayu.cli._worker_process_check import is_cayu_worker_command, worker_command_findings
from cayu.cli.check import check_project, serve_identity_proxy_findings
from cayu.cli.project import (
    CayuProjectConfiguration,
    ProjectError,
    _project_import_roots,
    discover_cayu_project_configuration,
    project_context,
    resolve_project,
)
from cayu.cli.scaffold_check import check_declared_scaffold_source, import_blocking_findings
from cayu.cli.serve import (
    ServeError,
    parse_serve_arguments,
    require_identity_proxy_for_person_options,
    require_loopback_dev_host,
    serve_auth_target,
)
from cayu.runtime.checks import (
    PUBLIC_SERVICE_DEPLOYMENT_CODES,
    DiagnosticSeverity,
    ProjectDiagnostic,
)

DEPLOY_CHECK_COMMAND = "cayu check --deploy --fail-on warning --json"
SKIP_DEPLOY_CHECK_FLAG = "--skip-deploy-check"
DEPLOY_CHECK_ENVIRONMENT_HINT = (
    "The check uses this shell's environment. If access or storage is configured through "
    "Cayu Cloud environment variables or secrets, set the same variables here for the "
    f"check, or pass {SKIP_DEPLOY_CHECK_FLAG}."
)

DEPLOY_CHECK_WORKER_ENVIRONMENT_HINT = (
    "The worker check reads only the [env] table of cayu-cloud.toml, not this shell or Cayu "
    "Cloud environment variables and secrets. If the worker's process count is set on Cloud "
    "(for example CAYU_WORKER_PROCESSES with `cayu cloud env set`), set it in [env] or in "
    f"the [worker] command instead, or pass {SKIP_DEPLOY_CHECK_FLAG}."
)

_AUTH_PATH = "pyproject.toml:[tool.cayu.serve].auth"
LOCK_OUT_OF_DATE = "DEPLOY_LOCK_OUT_OF_DATE"
_WEB_COMMAND_PATH = "cayu-cloud.toml:[web].command"

CloudDeployCheckStatus = Literal["failed", "not_applicable", "passed", "skipped", "unavailable"]


@dataclass(frozen=True)
class CloudDeployCheck:
    """Outcome of the local deploy check for one Cayu Cloud source directory."""

    status: CloudDeployCheckStatus
    blocking: tuple[ProjectDiagnostic, ...] = ()
    reason: str | None = None

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(item.code for item in self.blocking)

    def public_dict(self) -> dict[str, object]:
        result: dict[str, object] = {"command": DEPLOY_CHECK_COMMAND, "status": self.status}
        if self.blocking:
            result["blocking"] = [
                item.model_dump(
                    mode="json",
                    include={
                        "code",
                        "documentation_anchor",
                        "hint",
                        "message",
                        "path",
                        "severity",
                    },
                )
                for item in self.blocking
            ]
        if self.reason is not None:
            result["reason"] = self.reason
        return result


def run_cloud_deploy_check(
    root: Path,
    *,
    serves_web: bool,
    web_command: str | None = None,
    boot_service: bool = True,
    worker_command: str | None = None,
    worker_environment: Mapping[str, str] | None = None,
) -> CloudDeployCheck:
    """Check locally that the web and worker processes Cayu Cloud starts can start.

    When the web command is `cayu serve`, the project must declare `cayu[server]`
    or an extra that includes it (in `pyproject.toml` and, when present, `uv.lock`).
    The command must not use `--dev` or `--reload`, and, unless a service factory owns access,
    the auth target `cayu serve`
    would load (`--auth`, else `[tool.cayu.serve].auth`) must resolve. These checks
    read files and import only a custom auth target; they don't need the server
    extra installed here.

    For a public service, it also runs `cayu check --deploy`, booting the project in
    production mode with this process's environment, as `cayu check` does. Only the
    findings `cayu serve` refuses to start on are blocking. A project that can't be
    booted here (for example because its dependencies aren't installed in this
    environment) is reported as `unavailable`, not as a failure, since Cloud builds
    the release in its own environment.

    ``boot_service=False`` leaves that boot out, for a check that must write nothing: booting
    opens the project's stores, which can create them. A public service is then `skipped`
    once the file checks pass, with the command that runs the rest.

    When ``worker_command`` is a `cayu worker` command, it gets `cayu check --deploy`'s
    worker check (`WORKER_SINGLE_PROCESS_REQUIRED`, `WORKER_COMMAND_INVALID`) with
    ``worker_environment``, the manifest's `[env]`. That check reads files only, so it
    runs whatever ``boot_service`` says, and its findings are blocking.
    """

    root = root.resolve()
    check = _process_check(
        root,
        serves_web=serves_web,
        web_command=web_command,
        boot_service=boot_service,
        worker_command=worker_command,
        worker_environment=worker_environment,
    )
    # Cloud builds every Agent's image from uv.lock, whatever processes it runs.
    lock = lock_out_of_date_findings(root)
    if lock:
        return CloudDeployCheck(status="failed", blocking=lock + check.blocking)
    return check


def _process_check(
    root: Path,
    *,
    serves_web: bool,
    web_command: str | None,
    boot_service: bool,
    worker_command: str | None,
    worker_environment: Mapping[str, str] | None,
) -> CloudDeployCheck:
    web = _web_check(
        root, serves_web=serves_web, web_command=web_command, boot_service=boot_service
    )
    if not is_cayu_worker_command(worker_command) or not _is_own_project(root):
        return web
    assert worker_command is not None
    worker = worker_command_findings(root, worker_command, worker_environment or {})
    if worker:
        return CloudDeployCheck(status="failed", blocking=web.blocking + worker)
    if web.status == "not_applicable":
        return CloudDeployCheck(status="passed")
    return web


def lock_out_of_date_findings(root: Path) -> tuple[ProjectDiagnostic, ...]:
    """Find a `uv.lock` that Cayu Cloud's image build (`uv sync --frozen`) would reject or
    install too little from, because `pyproject.toml` changed after it was written.

    Reads files only. A project without `uv.lock`, or whose lock doesn't show it, passes.
    """

    try:
        document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        lock_text = (root / "uv.lock").read_text(encoding="utf-8")
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return ()
    reason = lock_out_of_date_reason(lock_text, document)
    if reason is None:
        return ()
    return (
        ProjectDiagnostic(
            code=LOCK_OUT_OF_DATE,
            severity=DiagnosticSeverity.ERROR,
            subject="uv.lock",
            path="uv.lock",
            message=(
                f"uv.lock is out of date with pyproject.toml: {reason}. Cayu Cloud builds "
                "the Agent with `uv sync --frozen`, which installs from uv.lock as it is."
            ),
            hint="Run `uv lock` and commit uv.lock, then check again.",
            tags=("deploy",),
            documentation_anchor="cayu guide references#server",
            verification_command="uv lock --check",
        ),
    )


def _is_own_project(root: Path) -> bool:
    """Whether ``root`` holds a Cayu project of its own, or one that can't be read, which
    `cayu worker` would refuse. A parent directory's project isn't uploaded with it."""

    try:
        configuration = discover_cayu_project_configuration(
            discovery_keys=("workers", "factory"), start=root
        )
    except ProjectError:
        return True
    return configuration is not None and configuration.root == root


def deploy_check_imports_project(root: Path, *, serves_web: bool, web_command: str | None) -> bool:
    """Whether `run_cloud_deploy_check` may import the project: only its web check does, the
    others read files."""

    try:
        return _checked_web_project(root, serves_web, web_command) is not None
    except ProjectError:
        return False


def _checked_web_project(
    root: Path, serves_web: bool, web_command: str | None
) -> CayuProjectConfiguration | None:
    """The project whose web process is checked; None when there is nothing to check."""

    if not serves_web:
        return None
    configuration = discover_cayu_project_configuration(discovery_keys=("factory",), start=root)
    # Only the uploaded directory's own project is served; a parent project is not.
    if configuration is None or configuration.root != root:
        return None
    checked = is_cayu_serve_command(web_command) or "service_factory" in configuration.config
    return configuration if checked else None


def _web_check(
    root: Path, *, serves_web: bool, web_command: str | None, boot_service: bool
) -> CloudDeployCheck:
    try:
        configuration = _checked_web_project(root, serves_web, web_command)
    except ProjectError as exc:
        return CloudDeployCheck(status="unavailable", reason=str(exc))
    if configuration is None:
        return CloudDeployCheck(status="not_applicable")
    serve_blocking: tuple[ProjectDiagnostic, ...] = ()
    serve_reason: str | None = None
    checks_serve = is_cayu_serve_command(web_command)
    if checks_serve:
        assert web_command is not None
        serve_blocking, serve_reason = check_serve_can_start(root, web_command)
        # Every `cayu serve` reads [tool.cayu.serve.identity_proxy] and refuses a bad one.
        serve_blocking += serve_identity_proxy_findings(root)
    if "service_factory" not in configuration.config:
        if serve_blocking:
            return CloudDeployCheck(status="failed", blocking=serve_blocking)
        if serve_reason is not None:
            return CloudDeployCheck(status="unavailable", reason=serve_reason)
        return CloudDeployCheck(status="passed")
    if not boot_service:
        if serve_blocking:
            return CloudDeployCheck(status="failed", blocking=serve_blocking)
        return CloudDeployCheck(
            status="skipped",
            reason=(
                "The public service check boots the project, which can create its stores, so "
                f"it wasn't run here. Run `{DEPLOY_CHECK_COMMAND}` for it; the deploy runs it too."
            ),
        )
    service = _run_public_service_check(root)
    blocking = serve_blocking + service.blocking
    if blocking:
        return CloudDeployCheck(status="failed", blocking=blocking)
    return service


def _run_public_service_check(root: Path) -> CloudDeployCheck:
    mismatch = installed_project_mismatch(root)
    if mismatch is not None:
        return CloudDeployCheck(status="unavailable", reason=mismatch)
    try:
        project = resolve_project(command="cayu cloud deploy", start=root)
        # Project code may print; keep the CLI's JSON result alone on stdout.
        with contextlib.redirect_stdout(sys.stderr):
            report = check_project(project, deploy_only=True)
    except Exception as exc:
        reason = (
            str(exc)
            if isinstance(exc, ProjectError)
            else f"Application factory failed ({type(exc).__name__}): {exc}"
        )
        return CloudDeployCheck(status="unavailable", reason=reason)
    if report.service_evidence.service_contract != "verified_maintained":
        return CloudDeployCheck(
            status="unavailable",
            reason=(
                "The project check did not evaluate the public service. Findings: "
                + ", ".join(item.code for item in report.diagnostics)
            ),
        )
    blocking = tuple(
        item for item in report.diagnostics if item.code in PUBLIC_SERVICE_DEPLOYMENT_CODES
    )
    return CloudDeployCheck(status="failed" if blocking else "passed", blocking=blocking)


def check_serve_can_start(
    root: Path, web_command: str = "cayu serve", *, check_auth_source: bool = False
) -> tuple[tuple[ProjectDiagnostic, ...], str | None]:
    """Find what would stop `web_command`, a `cayu serve` command, starting on Cayu Cloud.

    Returns blocking findings and, when an auth target could not be evaluated
    here, the reason. The command's arguments are parsed by `cayu serve`'s own
    parser, and the effective auth target follows its precedence: `--dev` serves
    without one, and `--auth` overrides `[tool.cayu.serve].auth`. The target may be
    any callable auth dependency. Only the ready-made environment target, when the
    declared cayu release ships it, and the module `cayu cloud init` generates are
    accepted without importing them, because their credentials come from Cayu
    Cloud rather than this shell. A cayu path source must be among the files the
    deploy uploads.
    ``check_auth_source`` preserves standalone check's source-safety gate for
    custom auth targets, including packages outside its factory source graph.
    """

    pyproject = root / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
        document = tomllib.loads(text)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        return (), f"Could not read {pyproject}: {exc}"
    uploaded = deploy_upload_includes(root)
    findings: list[ProjectDiagnostic] = []
    extra = server_extra_state(document)
    if extra.status != "present":
        findings.append(
            _serve_diagnostic(
                "SERVE_SERVER_EXTRA_MISSING",
                path="pyproject.toml:[project].dependencies",
                message=(
                    "`cayu serve` needs cayu's server dependencies, but "
                    "[project].dependencies does not declare the `server` extra "
                    "or an extra that includes it, so Cloud would not install them."
                ),
                hint=server_extra_edit(extra)
                + " Then run `uv lock`, or run `cayu cloud init --force`.",
            )
        )
    else:
        project = document.get("project", {})
        lock_path = root / "uv.lock"
        installs = None
        if lock_path.is_file() and isinstance(project.get("name"), str):
            try:
                installs = lock_installs_server_extra(
                    lock_path.read_text(encoding="utf-8"), project["name"]
                )
            except (OSError, UnicodeError):
                installs = None
        if installs is False:
            findings.append(
                _serve_diagnostic(
                    "SERVE_LOCK_MISSING_SERVER_EXTRA",
                    path="uv.lock",
                    message=(
                        "pyproject.toml declares cayu's server dependencies, but uv.lock "
                        "does not, and Cloud installs from uv.lock."
                    ),
                    hint="Run `uv lock` and commit uv.lock.",
                )
            )
    try:
        arguments = parse_serve_arguments(shlex.split(web_command)[2:])
        require_identity_proxy_for_person_options(arguments)
    except (ServeError, ValueError) as exc:
        findings.append(
            _serve_diagnostic(
                "SERVE_COMMAND_INVALID",
                path=_WEB_COMMAND_PATH,
                message=f"`cayu serve` would reject the web command {web_command!r}: {exc}",
                hint="Fix the [web] command in cayu-cloud.toml.",
            )
        )
        return tuple(findings), None
    if arguments.reload:
        findings.append(
            _serve_diagnostic(
                "SERVE_RELOAD_MODE",
                path=_WEB_COMMAND_PATH,
                message="`cayu serve --reload` runs a development file watcher, not a production server.",
                hint="Remove --reload from the [web] command in cayu-cloud.toml.",
            )
        )
    if arguments.dev:
        findings.append(_dev_finding(arguments.host))
        return tuple(findings), None
    if arguments.identity_proxy:
        findings.append(
            _serve_diagnostic(
                "SERVE_IDENTITY_PROXY_MODE",
                path=_WEB_COMMAND_PATH,
                message=(
                    "`cayu serve --identity-proxy` signs requests in as any person with a "
                    "key of its own, for local development; it refuses non-loopback hosts "
                    "and the proxy identity variables Cayu Cloud sets."
                ),
                hint=(
                    "Remove --identity-proxy (and --as, --org, --role, --name and --email) "
                    "from the [web] command in cayu-cloud.toml; Cayu Cloud's router signs "
                    "people in."
                ),
            )
        )
        return tuple(findings), None
    auth = serve_auth_state(document)
    reason: str | None = None
    if auth.status == "service_factory":
        tool = document.get("tool", {})
        serve = tool.get("cayu", {}).get("serve") if isinstance(tool, dict) else None
        configured = isinstance(serve, dict) and "auth" in serve
        if configured or arguments.auth is not None:
            findings.append(
                _serve_diagnostic(
                    "SERVE_AUTH_WITH_SERVICE_FACTORY",
                    path=_AUTH_PATH if configured else _WEB_COMMAND_PATH,
                    message=(
                        "A public service's service_factory owns product and Developer "
                        "dashboard access, so `cayu serve` refuses "
                        "[tool.cayu.serve].auth and --auth."
                    ),
                    hint=(
                        "Remove [tool.cayu.serve].auth."
                        if configured
                        else "Remove --auth from the [web] command in cayu-cloud.toml."
                    ),
                )
            )
        return tuple(findings), None
    if auth.status == "invalid":
        # `cayu serve` validates the configured value even when --auth overrides it.
        findings.append(
            _serve_diagnostic(
                "SERVE_AUTH_MISSING",
                path=_AUTH_PATH,
                message="`cayu serve` refuses [tool.cayu.serve].auth unless it is a "
                "non-empty module:attribute string.",
                hint=_auth_setting_hint(document, root, uploaded),
            )
        )
        return tuple(findings), None
    target = serve_auth_target(arguments, auth.target)
    path = _AUTH_PATH if arguments.auth is None else _WEB_COMMAND_PATH
    if target is None:
        findings.append(
            _serve_diagnostic(
                "SERVE_AUTH_MISSING",
                path=_AUTH_PATH,
                message=(
                    "`cayu serve` refuses to start an unauthenticated server outside --dev, "
                    "and neither [tool.cayu.serve].auth nor --auth names a target."
                ),
                hint=_auth_setting_hint(document, root, uploaded),
            )
        )
    elif target == ENVIRONMENT_OPERATOR_AUTH_TARGET:
        unavailable = environment_auth_unavailable_reason(document, root=root, uploaded=uploaded)
        if unavailable is not None:
            findings.append(_environment_auth_unavailable(document, unavailable, path=path))
    elif not _is_generated_auth_module(root, target):
        if check_auth_source:
            blocked = import_blocking_findings(
                check_declared_scaffold_source(root, entry_targets=(target,))
            )
            if blocked:
                return (*findings, *blocked), None
        finding, reason = _resolve_auth_target(root, target, path=path)
        if finding is not None:
            findings.append(finding)
    return tuple(findings), reason


def _auth_setting_hint(
    document: Mapping[str, Any], root: Path, uploaded: Callable[[Path], bool]
) -> str:
    unavailable = environment_auth_unavailable_reason(document, root=root, uploaded=uploaded)
    if unavailable is None:
        return (
            f'Set auth = "{ENVIRONMENT_OPERATOR_AUTH_TARGET}" (or your own auth '
            "dependency) under [tool.cayu.serve], or run `cayu cloud init --force`."
        )
    module = GENERATED_AUTH_MODULE
    return (
        f"Run `cayu cloud init --force`, which writes {module.path} and sets auth = "
        f"{json.dumps(module.target)} because {unavailable}, or set "
        "[tool.cayu.serve].auth to your own auth dependency."
    )


def _dev_finding(host: str) -> ProjectDiagnostic:
    try:
        require_loopback_dev_host(host)
    except ServeError as exc:
        message = f"`cayu serve --dev` would refuse to start: {exc}"
    else:
        message = (
            "`cayu serve --dev` serves an unauthenticated API and Developer dashboard on "
            f"loopback host {host}, which Cayu Cloud cannot route requests to."
        )
    return _serve_diagnostic(
        "SERVE_DEV_MODE",
        path=_WEB_COMMAND_PATH,
        message=message,
        hint=(
            "Remove --dev from the [web] command in cayu-cloud.toml and authenticate "
            "the Developer dashboard with [tool.cayu.serve].auth or --auth."
        ),
    )


def _environment_auth_unavailable(
    document: Mapping[str, Any], unavailable: str, *, path: str
) -> ProjectDiagnostic:
    module = GENERATED_AUTH_MODULE
    return _serve_diagnostic(
        "SERVE_AUTH_TARGET_UNRESOLVABLE",
        path=path,
        message=(
            f"`cayu serve` cannot load its auth target {ENVIRONMENT_OPERATOR_AUTH_TARGET}: "
            f"{unavailable}."
        ),
        hint=" ".join(environment_auth_upgrade_edits(document))
        + " Then run `uv lock`. Or point the auth target at a project module that builds "
        f"BasicAuth, such as the {module.path} `cayu cloud init` writes "
        f"({json.dumps(module.target)}).",
    )


def _is_generated_auth_module(root: Path, target: str) -> bool:
    module = GENERATED_AUTH_MODULE
    if target != module.target:
        return False
    path = root / module.path
    try:
        return (
            not path.is_symlink()
            and not (root / module.path.removesuffix(".py")).exists()
            and path.read_text(encoding="utf-8") == module.content
        )
    except (OSError, UnicodeError):
        return False


def _resolve_auth_target(
    root: Path, target: str, *, path: str
) -> tuple[ProjectDiagnostic | None, str | None]:
    where = "--auth in the [web] command" if path == _WEB_COMMAND_PATH else "[tool.cayu.serve].auth"
    mismatch = installed_project_mismatch(root)
    if mismatch is not None:
        return None, mismatch
    module_name = target.partition(":")[0]
    local = module_name.partition(".")[0] in _project_import_roots(root)
    try:
        with project_context(root), contextlib.redirect_stdout(sys.stderr):
            origin_mismatch = target_origin_mismatch(root, target)
            if origin_mismatch is not None:
                return None, origin_mismatch
            auth = load_target(target, label="Serve authentication target", normalize_errors=True)
    except TargetResolutionError as exc:
        if "module was not found" in str(exc) and not local:
            # It may come from a dependency Cloud installs but this environment lacks.
            return None, f"{exc} It may be installed on Cayu Cloud but not here."
        return (
            _serve_diagnostic(
                "SERVE_AUTH_TARGET_UNRESOLVABLE",
                path=path,
                message=f"`cayu serve` cannot load its auth target {target}: {exc}",
                hint=f"Point {where} at a module:attribute in the project.",
            ),
            None,
        )
    except (Exception, SystemExit) as exc:
        return None, (
            f"The auth target {target} could not be loaded here ({type(exc).__name__}: {exc}). "
            "It may need credentials or packages that only Cayu Cloud has."
        )
    if not callable(auth):
        return (
            _serve_diagnostic(
                "SERVE_AUTH_TARGET_UNRESOLVABLE",
                path=path,
                message=f"`cayu serve` auth target {target} is not callable.",
                hint="Point it at an auth dependency that takes a request and returns AuthContext.",
            ),
            None,
        )
    return None, None


def _serve_diagnostic(code: str, *, path: str, message: str, hint: str) -> ProjectDiagnostic:
    return ProjectDiagnostic(
        code=code,
        severity=DiagnosticSeverity.ERROR,
        subject="cayu serve",
        path=path,
        message=message,
        hint=hint,
        tags=("deploy",),
        documentation_anchor="cayu guide references#server",
        verification_command="cayu serve --host 0.0.0.0 --port 8000",
    )


def deploy_check_refusal(check: CloudDeployCheck, *, bundling: bool = False) -> str:
    """The refusal `cayu cloud deploy` (or, ``bundling``, `cayu cloud bundle`) reports for a
    failed check."""

    serve, worker, service = _split_blocking(check)
    reasons: list[str] = []
    lock = _lock_blocking(check)
    if lock:
        reasons.append(
            "its image build would fail: "
            + " ".join(f"{item.message} {item.hint}" for item in lock)
        )
    if serve:
        reasons.append(
            "its `cayu serve` web process could not start: "
            + " ".join(f"{item.message} {item.hint}" for item in serve)
        )
    if worker:
        reasons.append(
            "its `cayu worker` process could not start: "
            + " ".join(f"{item.message} {item.hint}" for item in worker)
        )
    if service:
        reasons.append(
            "`cayu serve` refuses the public service because the deploy check reports "
            + ", ".join(item.code for item in service)
            + f"; fix the findings and rerun `{DEPLOY_CHECK_COMMAND}`"
        )
    return (
        "This Agent would not start on Cayu Cloud: "
        + "; and ".join(reasons)
        + (
            f". Nothing was written. Pass {SKIP_DEPLOY_CHECK_FLAG} to write the bundle anyway."
            if bundling
            else f". Nothing was uploaded. Pass {SKIP_DEPLOY_CHECK_FLAG} to upload anyway."
        )
    )


def _split_blocking(
    check: CloudDeployCheck,
) -> tuple[list[ProjectDiagnostic], list[ProjectDiagnostic], list[ProjectDiagnostic]]:
    """The blocking findings for the web command, the worker command and the service."""

    serve: list[ProjectDiagnostic] = []
    worker: list[ProjectDiagnostic] = []
    service: list[ProjectDiagnostic] = []
    for item in check.blocking:
        if item.code == LOCK_OUT_OF_DATE:
            continue
        if item.code.startswith("SERVE_"):
            serve.append(item)
        elif item.code.startswith("WORKER_"):
            worker.append(item)
        else:
            service.append(item)
    return serve, worker, service


def _lock_blocking(check: CloudDeployCheck) -> list[ProjectDiagnostic]:
    """The blocking findings for `uv.lock`, which the image build installs from."""

    return [item for item in check.blocking if item.code == LOCK_OUT_OF_DATE]


def deploy_check_hint(check: CloudDeployCheck) -> str:
    """Where the failed check's findings looked for the environment, and how to change it."""

    serve, worker, service = _split_blocking(check)
    hints = []
    if not (serve or worker or service):
        # Only uv.lock is out of date, which this shell's environment doesn't change.
        return "Run `uv lock` and commit uv.lock."
    if serve or service or not worker:
        hints.append(DEPLOY_CHECK_ENVIRONMENT_HINT)
    if worker:
        hints.append(DEPLOY_CHECK_WORKER_ENVIRONMENT_HINT)
    return " ".join(hints)


def init_deploy_check_notice(check: CloudDeployCheck) -> str | None:
    """What `cayu cloud init` tells the author about the deploy check, if anything."""

    if check.status == "failed":
        # Plain `cayu cloud init` doesn't run the worker check, so there are no worker findings.
        serve, _, service = _split_blocking(check)
        parts: list[str] = [
            "Its image build would fail on Cayu Cloud: " + f"{item.message} {item.hint}"
            for item in _lock_blocking(check)
        ]
        if serve:
            parts.append(
                "Its `cayu serve` web process can't start yet: "
                + " ".join(f"{item.message} {item.hint}" for item in serve)
            )
        if service:
            placeholder = any(
                item.parameters.get("configured") == "placeholder" for item in service
            )
            reason = (
                " Its product or Developer dashboard access is still a placeholder."
                if placeholder
                else ""
            )
            parts.append(
                "This public service won't start on Cayu Cloud yet: the deploy check reports "
                f"{', '.join(item.code for item in service)}, so `cayu serve` refuses it and "
                f"`cayu cloud deploy` won't upload it.{reason} Configure it, then run "
                f"`{DEPLOY_CHECK_COMMAND}` until it passes. {DEPLOY_CHECK_ENVIRONMENT_HINT}"
            )
        return " ".join(parts)
    if check.status == "unavailable":
        return (
            "This Agent's web process could not be fully checked here"
            + (f": {check.reason}" if check.reason else ".")
            + f" Run `{DEPLOY_CHECK_COMMAND}` in the project environment before deploying; "
            "`cayu serve` refuses to start a service it reports problems for."
        )
    return None
