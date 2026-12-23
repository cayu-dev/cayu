"""`cayu objectives`: validate a project's improvement declaration and objectives file."""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import stat
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, output_destination, terminal_safe

if TYPE_CHECKING:
    from cayu.evals.objectives import (
        ProjectImprovementDeclaration,
        _ReportInputs,
    )

_REPORT_HELP = (
    "Write a report only if all declarations parse and every input path and module reference "
    "can be checked. Schema errors still go to the file when all inputs are known. "
    "Otherwise the report stays on the terminal because writing it could replace an input. "
    "Whenever --output is refused, the command exits 2 and leaves any older file at the "
    "destination untouched; check the refusal message rather than the exit code alone, "
    "because schema errors also exit 2 when the file is written."
)

_COMMAND_FAILED = "OBJECTIVES_COMMAND_FAILED"
_AUTHORITY = "Only a host can perform these checks. Offline validation grants no authority."


def add_objectives_parser(subparsers: Any) -> None:
    group = subparsers.add_parser(
        "objectives",
        help="Validate the project's objectives and improvement evals.",
        description=(
            "Read [tool.cayu.improvement] and the objectives file it names. Never imports "
            "project code or runs an eval."
        ),
    )
    commands = group.add_subparsers(dest="objectives_command", required=True)
    validate = commands.add_parser(
        "validate",
        help="Validate the declaration against the checkout and print its fingerprint.",
        description=(
            "Find the nearest Cayu project, load its objectives and improvement evals, and "
            "check every declared file. Exits 0 when valid and 2 otherwise. Also reports "
            "what an improvement mission on Cayu Cloud still needs; that never changes "
            "the exit status."
        ),
    )
    validate.add_argument(
        "project",
        nargs="?",
        default=None,
        metavar="PROJECT_DIR",
        help="Directory to search upward from (default: the working directory).",
    )
    add_output_options(
        validate, formats=("json", "table"), default="table", output_help=_REPORT_HELP
    )


def run_objectives(args: argparse.Namespace) -> int:
    return run_declaration(args, listing=False)


def run_declaration(args: argparse.Namespace, *, listing: bool) -> int:
    from cayu.evals.metric_catalog import pending_host_checks
    from cayu.evals.objectives import (
        ProjectImprovementError,
        _discover_improvement,
        _InexactInputs,
        _ReportInputs,
        validate_project_improvement,
    )

    start = Path.cwd() if args.project is None else Path(args.project)
    declaration: ProjectImprovementDeclaration | None = None
    # Why the declaration could not be read, as a readiness code, once the search starts.
    unloaded: str | None = None
    inputs: _ReportInputs | None = None
    issues: list[str] = []
    project_not_directory = False
    try:
        # Discovery walks upward, so a mistyped directory would silently validate
        # whichever project encloses it.
        if args.project is not None and not start.is_dir():
            project_not_directory = True
            raise ProjectImprovementError(f"{args.project} is not a directory.")
        unloaded = "invalid_improvement_declaration"
        try:
            source = _discover_improvement(
                start, report_issues=issues if args.output is not None else None
            )
        except Exception as exc:
            if args.output is None or isinstance(exc, (OSError, ValueError, RecursionError)):
                raise
            raise ProjectImprovementError("Could not inspect the project file.") from exc
        if args.output is not None and not issues:
            # None is the fail-closed state. A successful search with no
            # declaration has an exact, empty set apart from project files.
            try:
                inputs = source.report_inputs() if source is not None else _ReportInputs({}, set())
            except _InexactInputs as exc:
                issues.append(str(exc))
            except Exception:
                issues.append("the declaration inputs could not all be checked")
        if source is None:
            unloaded = "no_improvement_declaration"
            raise ProjectImprovementError(
                "No Cayu project with [tool.cayu.improvement] found. Add "
                'objectives = "cayu-objectives.toml" and the improvement evals under '
                "[tool.cayu.improvement]."
            )
        declaration = source.load()
        problems = validate_project_improvement(declaration)
    except (OSError, ValueError, RecursionError) as exc:
        if args.output_format == "table":
            print(terminal_safe(f"error: {exc}", keep_lines=True), file=sys.stderr)
        diagnostics = []
        if isinstance(exc, ProjectImprovementError):
            diagnostics = [d.model_dump(mode="json") for d in exc.diagnostics]
        if diagnostics and args.output_format == "table":
            print(_AUTHORITY, file=sys.stderr)
            for item in pending_host_checks(None):
                print(f"- {item['message']}", file=sys.stderr)
        report = _error_report(
            args,
            str(exc),
            readiness=_unloaded_readiness(unloaded, metrics=bool(diagnostics)),
            diagnostics=diagnostics,
        )
        status = 2
    else:
        if listing and not problems:
            from cayu.cli.metrics import catalog_report

            report = catalog_report(args, declaration)
        elif listing and args.output_format == "json":
            from cayu.evals.objectives import metric_project_diagnostics

            report = _error_report(
                args,
                "\n".join(problems),
                readiness=_readiness(declaration, problems),
                diagnostics=[
                    d.model_dump(mode="json") for d in metric_project_diagnostics(declaration)
                ],
            )
        else:
            report = _report(args, declaration, problems)
        status = 2 if problems else 0
    message = None
    if args.output is not None:
        try:
            if inputs is None:
                raise _InexactInputs(
                    issues[0] if issues else "the project file could not be read and parsed"
                )
            # Whole-project validation enumerates even files outside named input
            # trees. Keep existing entries intact, while allowing a new report.
            if (
                declaration is not None
                and declaration.objectives.mutable_surfaces.scope == "whole_agent"
                and os.path.lexists(Path(args.output))
            ):
                inputs.paths[declaration.root] = True
            message = _output_refusal(args.output, start, inputs)
        except Exception as exc:
            if project_not_directory:
                reason = "the project path is not a directory"
                next_step = "Pass a project directory or run again without --output."
            elif isinstance(exc, _DestinationCheckError):
                reason = "the report destination could not be checked"
                next_step = "Choose another report path or run again without --output."
            else:
                reason = (
                    str(exc)
                    if isinstance(exc, _InexactInputs)
                    else "an input or destination could not be checked"
                )
                next_step = "Fix the declaration or run again without --output."
            message = f"The report was not written to {args.output} because {reason}. {next_step}"
            notice = _older_file_notice(args.output)
            if notice is not None:
                message = f"{message} {notice}"
            # Preserve the terminal report, including any structured diagnostics.
            if args.output_format == "json":
                document = json.loads(report)
                error = document.setdefault("error", {"code": _COMMAND_FAILED})
                original = error.get("message")
                error["message"] = f"{original}\n{message}" if original else message
                print(_json(document), end="")
            else:
                print(report, end="")
                print(terminal_safe(f"error: {message}"), file=sys.stderr)
            return 2
    if message is not None:
        notice = _older_file_notice(args.output)
        if notice is not None:
            message = f"{message} {notice}"
        if args.output_format == "json":
            print(_error_report(args, message), end="")
        else:
            print(terminal_safe(f"error: {message}"), file=sys.stderr)
        return 2
    # Once the destination is safe, refresh it even on a validation error.
    try:
        with output_destination(args.output) as stream:
            stream.write(report)
    except OSError as exc:
        print(terminal_safe(f"error: could not write output: {exc}"), file=sys.stderr)
        return 2
    return status


def _report(
    args: argparse.Namespace,
    declaration: ProjectImprovementDeclaration,
    problems: tuple[str, ...],
) -> str:
    from cayu.evals.metric_catalog import pending_host_checks
    from cayu.evals.objectives import metric_project_diagnostics, project_improvement_document

    checks = pending_host_checks(declaration)

    readiness = _readiness(declaration, problems)
    if args.output_format == "json":
        document = project_improvement_document(declaration, problems)
        if declaration.metrics:
            document.update(
                **({"authority": _AUTHORITY} if checks else {}),
                pending_host_checks=checks,
                metric_diagnostics=[
                    d.model_dump(mode="json") for d in metric_project_diagnostics(declaration)
                ],
            )
        return _json({**document, "improvement_readiness": readiness})
    if problems:
        report = (
            f"Invalid improvement declaration in {terminal_safe(str(declaration.pyproject))}:\n"
            + "".join(f"- {terminal_safe(problem, keep_lines=True)}\n" for problem in problems)
        )
    else:
        report = (
            f"Valid improvement declaration {declaration.declaration_fingerprint}\n"
            f"Objectives {declaration.objectives_fingerprint} ({terminal_safe(declaration.config.objectives)})\n"
        )
    surface = declaration.objectives.mutable_surfaces
    if surface.scope:
        roots = (
            "project"
            if surface.scope == "whole_agent"
            else ", ".join(surface.body_paths) or "no files"
        )
        report += (
            f"Requested file scope {surface.scope} ({terminal_safe(roots)})\n"
            f"Protected paths {terminal_safe(', '.join(declaration.protected_paths))}\n"
            "The host must authorize edits. File scope grants no model, execution profile, "
            "credential, spend or production access.\n"
        )
    if declaration.metrics:
        report += f"Metrics {declaration.metrics_fingerprint} ({terminal_safe(declaration.config.metrics or '')})\n"
        if checks:
            report += _AUTHORITY + "\n"
        report += "".join(
            f"- {item['metric_id']} {item['code']}: {item['message']}\n" for item in checks
        )
    report += _readiness_text(readiness)
    if declaration.config.host_scorers:
        report += (
            "A host scorer decides cases only when the eval's plan has a workflow_target. This "
            f"command runs no project code, so it did not check that; see {_GUIDE}.\n"
        )
    if declaration.objectives.mandatory_controls:
        report += (
            "Mandatory controls are declared here, not checked against the application's tool "
            "policies. `cayu check` compares them.\n"
        )
    return terminal_safe(report, keep_lines=True)


def _error_report(
    args: argparse.Namespace,
    message: str,
    *,
    readiness: dict[str, Any] | None = None,
    diagnostics: list[dict[str, Any]] | None = None,
) -> str:
    from cayu.evals.objectives import PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION

    if args.output_format != "json":
        return ""
    document: dict[str, Any] = {
        "schema_version": PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION,
        "error": {"code": _COMMAND_FAILED, "message": message},
    }
    if diagnostics:
        from cayu.evals.metric_catalog import pending_host_checks

        document.update(
            metric_diagnostics=diagnostics,
            authority=_AUTHORITY,
            pending_host_checks=pending_host_checks(None),
        )
    if readiness is not None:
        document["improvement_readiness"] = readiness
    return _json(document)


# What an improvement mission on Cayu Cloud needs from the project, checked locally:
# objectives, an eval target, and for each target a host scorer and a held-out split.
# None of it is a validation error: a project that wants no missions is still valid.
_GUIDE = "`cayu guide improvable-agents`"


def _missing(code: str, message: str, fix: str, eval_target: str | None = None) -> dict[str, Any]:
    return {"code": code, "eval_target": eval_target, "message": message, "fix": fix}


def _unloaded_readiness(code: str | None, *, metrics: bool = False) -> dict[str, Any] | None:
    if code is None:
        return None
    if metrics:
        missing = _missing(
            code,
            "The metrics declaration cannot be loaded.",
            "Fix the metrics pointer or file, then run `cayu objectives validate` again.",
        )
    elif code == "no_improvement_declaration":
        missing = _missing(
            code,
            "The project declares no objectives or improvement evals.",
            "Ask the Agent's owner for the objectives, write them to cayu-objectives.toml, "
            f"and name it in [tool.cayu.improvement] in pyproject.toml; see {_GUIDE}.",
        )
    else:
        missing = _missing(
            code,
            "The improvement declaration or its objectives file cannot be loaded.",
            "Fix the error reported in [tool.cayu.improvement] or the objectives file, then "
            "run `cayu objectives validate` again.",
        )
    return {"ready_for_missions": False, "missing": [missing]}


def _readiness(
    declaration: ProjectImprovementDeclaration, problems: tuple[str, ...]
) -> dict[str, Any]:
    config = declaration.config
    missing: list[dict[str, Any]] = []
    if problems:
        missing.append(
            _missing(
                "invalid_improvement_declaration",
                "The improvement declaration has problems.",
                "Fix each problem listed, then run `cayu objectives validate` again.",
            )
        )
    if declaration.objectives.mutable_surfaces.scope == "whole_agent":
        missing.append(
            _missing(
                "host_verification_required",
                "Local validation cannot authorize whole-Agent editing.",
                "Have the host verify the project boundary and check the declared controls for this release.",
            )
        )
    if not config.eval_targets:
        missing.append(
            _missing(
                "no_eval_target",
                "No eval target: missions evaluate a change on `eval_targets` only.",
                'Add eval_targets = ["evals.agent:build_eval"] (the module:attribute of an '
                "eval) to [tool.cayu.improvement] in pyproject.toml.",
            )
        )
    for target in config.eval_targets:
        if target not in config.host_scorers:
            missing.append(
                _missing(
                    "no_host_scorer",
                    "No host scorer decides this eval's cases outside the agent's process.",
                    f'Add [tool.cayu.improvement.host_scorers."{target}"] with an entry_point '
                    f"to pyproject.toml; see {_GUIDE}.",
                    target,
                )
            )
        split = config.held_out.get(target)
        if split is None:
            missing.append(
                _missing(
                    "no_held_out_split",
                    "No held-out split names the sealed cases a change is accepted on.",
                    f'Add [tool.cayu.improvement.held_out."{target}"] with a split file under '
                    f"evaluator_only_paths to pyproject.toml; see {_GUIDE}.",
                    target,
                )
            )
        elif not (declaration.root / split.split).is_file():
            missing.append(
                _missing(
                    "held_out_split_missing",
                    f"The held-out split file {split.split} does not exist.",
                    f"Write {split.split} with the sealed case ids and submission_limit; "
                    f"see {_GUIDE}.",
                    target,
                )
            )
    return {"ready_for_missions": not missing, "missing": missing}


def _readiness_text(readiness: dict[str, Any]) -> str:
    if readiness["ready_for_missions"]:
        return (
            "Ready for improvement missions on Cayu Cloud. Once deployed, "
            "`cayu cloud compound readiness --application APP` checks the rest.\n"
        )
    lines = ["Not ready for improvement missions on Cayu Cloud:"]
    for item in readiness["missing"]:
        target = "" if item["eval_target"] is None else f" {item['eval_target']}"
        lines.append(
            terminal_safe(f"- {item['code']}{target}: {item['message']} Fix: {item['fix']}")
        )
    return "\n".join(lines) + "\n"


def _safe_path(path: str | os.PathLike[str]) -> str:
    """Format a path safely for terminal and JSON messages, escaping controls and raw bytes."""
    text = os.fspath(path)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        try:
            text = text.encode("utf-8", errors="surrogateescape").decode(
                "utf-8", errors="backslashreplace"
            )
        except UnicodeEncodeError:
            text = text.encode("utf-8", errors="backslashreplace").decode("utf-8")
    return terminal_safe(text)


def _older_file_notice(output: str) -> str | None:
    """Note when an older non-directory entry sits at ``output``, without following symlinks."""
    if "\x00" in output:
        return None
    try:
        info = os.lstat(Path(output))
    except Exception:
        return None
    if stat.S_ISDIR(info.st_mode):
        return None
    return f"An older file at {_safe_path(output)} was left unchanged. It is not from this run."


class _DestinationCheckError(Exception):
    """The report destination path itself could not be inspected."""


def _output_refusal(output: str, start: Path, inputs: _ReportInputs) -> str | None:
    """Compare the destination with an exact snapshot before the sole open."""
    if "\x00" in output:
        return "Remove the NUL byte from --output."
    abspath = os.path.abspath
    sep = os.sep
    posix_fast_path = os.name == "posix" and sep == "/" and abspath is posixpath.abspath
    requested = Path(abspath(output))
    try:
        try:
            destination = Path(output).resolve(strict=True)
            info = destination.stat()
            if not stat.S_ISDIR(info.st_mode) and info.st_nlink > 1:
                return "--output must not overwrite a file with multiple hard links. Choose another report path."
        except FileNotFoundError:
            info = None
            destination = Path(output).resolve()
    except Exception as exc:
        raise _DestinationCheckError() from exc
    req_key: str | Path = str(requested) if posix_fast_path else requested
    dest_key: str | Path = str(destination) if posix_fast_path else destination
    exact_keys: tuple[str | Path, str | Path] = (req_key, dest_key)
    req_ancestors: set[str | Path] = (
        {str(p) for p in (requested, *requested.parents)}
        if posix_fast_path
        else {requested, *requested.parents}
    )
    dest_ancestors: set[str | Path] = (
        {str(p) for p in (destination, *destination.parents)}
        if posix_fast_path
        else {destination, *destination.parents}
    )
    directory = start.resolve()
    project_files = ((p / "pyproject.toml", False) for p in (directory, *directory.parents))

    def candidates(snapshot: _ReportInputs) -> Iterable[tuple[Path, bool]]:
        yield from snapshot.paths.items()
        # Check every candidate name, including dangling links a new file
        # could activate. A hard link can have an unrelated basename.
        for path in snapshot.candidates():
            if path.name not in (requested.name, destination.name):
                try:
                    mode = path.lstat().st_mode
                except (FileNotFoundError, NotADirectoryError):
                    continue  # An absent candidate cannot be an alias.
                if not stat.S_ISLNK(mode):
                    continue
            yield path, False

    parents: dict[Path, str] = {}

    def resolve_parent(parent: Path) -> str:
        resolved = parents.get(parent)
        if resolved is None:
            resolved = str(parent.resolve())
            parents[parent] = resolved
        return resolved

    def join_abs(parent_abs: str, name: str) -> str:
        return f"{parent_abs}{sep}{name}" if not parent_abs.endswith(sep) else f"{parent_abs}{name}"

    def check_one(path: Path, tree: bool) -> str | None:
        lex_key: str | Path = abspath(str(path)) if posix_fast_path else Path(abspath(path))
        conflict = (
            (lex_key in req_ancestors or lex_key in dest_ancestors)
            if tree
            else (lex_key in exact_keys)
        )
        if not conflict:
            try:
                path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                # Resolve even a missing leaf through its real parent.
                joined = join_abs(resolve_parent(path.parent), path.name)
                res_key: str | Path = abspath(joined) if posix_fast_path else Path(abspath(joined))
            else:
                resolved_path = path.resolve()
                res_key = str(resolved_path) if posix_fast_path else resolved_path
                if info is not None:
                    try:
                        conflict = os.path.samestat(info, path.stat())
                    except FileNotFoundError:
                        # A dangling link still reserves its resolved name.
                        conflict = False
            conflict |= (res_key in dest_ancestors) if tree else (res_key == dest_key)
        if conflict:
            return f"--output must not overwrite {path}. Choose another report path."
        return None

    def check_paths(paths: Iterable[tuple[Path, bool]]) -> str | None:
        for path, tree in paths:
            refusal = check_one(path, tree)
            if refusal is not None:
                return refusal
        return None

    def check_relative(root: Path, relative_paths: dict[str, bool]) -> str | None:
        root_str = str(root)
        prefix = root_str if root_str.endswith(sep) else root_str + sep
        root_abs = abspath(root_str)
        parent_abs_cache: dict[str, str] = {"": root_abs}
        rel_parents: dict[str, str] = {}

        def get_parent_abs(dir_rel: str) -> str:
            cached = parent_abs_cache.get(dir_rel)
            if cached is None:
                up_rel, _, leaf = dir_rel.rpartition("/")
                cached = join_abs(get_parent_abs(up_rel), leaf)
                parent_abs_cache[dir_rel] = cached
            return cached

        for rel, tree in relative_paths.items():
            parent_rel, _, name = rel.rpartition("/")
            if posix_fast_path:
                lex_key: str | Path = join_abs(get_parent_abs(parent_rel), name)
                path = None
            else:
                path = root / rel
                lex_key = Path(abspath(path))
            conflict = (
                (lex_key in req_ancestors or lex_key in dest_ancestors)
                if tree
                else (lex_key in exact_keys)
            )
            if conflict:
                if path is None:
                    path = Path(prefix + rel)
                return f"--output must not overwrite {path}. Choose another report path."
            if path is None:
                path = Path(prefix + rel)
            try:
                path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                res_parent = rel_parents.get(parent_rel)
                if res_parent is None:
                    if parent_rel:
                        parent_path = (
                            Path(prefix + parent_rel) if posix_fast_path else root / parent_rel
                        )
                    else:
                        parent_path = root
                    res_parent = resolve_parent(parent_path)
                    rel_parents[parent_rel] = res_parent
                joined = join_abs(res_parent, name)
                res_key: str | Path = joined if posix_fast_path else Path(abspath(joined))
            else:
                resolved_path = path.resolve()
                res_key = str(resolved_path) if posix_fast_path else resolved_path
                if info is not None:
                    try:
                        conflict = os.path.samestat(info, path.stat())
                    except FileNotFoundError:
                        # A dangling link still reserves its resolved name.
                        conflict = False
            conflict |= (res_key in dest_ancestors) if tree else (res_key == dest_key)
            if conflict:
                return f"--output must not overwrite {path}. Choose another report path."
        return None

    return (
        check_paths(project_files)
        or (
            check_relative(inputs.root, inputs.relative_paths)
            if inputs.root is not None and inputs.relative_paths
            else None
        )
        or check_paths(candidates(inputs))
    )


def _json(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"
