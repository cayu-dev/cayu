"""`cayu objectives`: validate a project's improvement declaration and objectives file."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, output_destination

if TYPE_CHECKING:
    from cayu.evals.objectives import ProjectImprovementDeclaration

_COMMAND_FAILED = "OBJECTIVES_COMMAND_FAILED"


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
    add_output_options(validate, formats=("json", "table"), default="table")


def run_objectives(args: argparse.Namespace) -> int:
    from cayu.evals.objectives import (
        ProjectImprovementError,
        discover_project_improvement,
        validate_project_improvement,
    )

    start = Path.cwd() if args.project is None else Path(args.project)
    declaration: ProjectImprovementDeclaration | None = None
    # Why the declaration could not be read, as a readiness code, once the search starts.
    unloaded: str | None = None
    try:
        # Discovery walks upward, so a mistyped directory would silently validate
        # whichever project encloses it.
        if args.project is not None and not start.is_dir():
            raise ProjectImprovementError(f"{args.project} is not a directory.")
        unloaded = "invalid_improvement_declaration"
        declaration = discover_project_improvement(start)
        if declaration is None:
            unloaded = "no_improvement_declaration"
            raise ProjectImprovementError(
                "No Cayu project with [tool.cayu.improvement] found. Add "
                'objectives = "cayu-objectives.toml" and the improvement evals under '
                "[tool.cayu.improvement]."
            )
        problems = validate_project_improvement(declaration)
    except (OSError, ValueError) as exc:
        if args.output_format == "table":
            print(f"error: {exc}", file=sys.stderr)
        report = _error_report(args, str(exc), readiness=_unloaded_readiness(unloaded))
        status = 2
    else:
        report = _report(args, declaration, problems)
        status = 2 if problems else 0
    # Everything is read before the report is written, and the report never replaces
    # a file the declaration depends on.
    if (overwritten := _overwritten_input(args.output, start, declaration)) is not None:
        message = f"--output must not overwrite {overwritten}."
        if args.output_format == "json":
            print(_error_report(args, message), end="")
        else:
            print(f"error: {message}", file=sys.stderr)
        return 2
    # Written on every run, like `cayu check`, so a report file never keeps the
    # result of an earlier run.
    try:
        with output_destination(args.output) as stream:
            stream.write(report)
    except OSError as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 2
    return status


def _report(
    args: argparse.Namespace,
    declaration: ProjectImprovementDeclaration,
    problems: tuple[str, ...],
) -> str:
    from cayu.evals.objectives import project_improvement_document

    readiness = _readiness(declaration, problems)
    if args.output_format == "json":
        document = project_improvement_document(declaration, problems)
        return _json({**document, "improvement_readiness": readiness})
    if problems:
        report = f"Invalid improvement declaration in {declaration.pyproject}:\n" + "".join(
            f"- {problem}\n" for problem in problems
        )
    else:
        report = (
            f"Valid improvement declaration {declaration.declaration_fingerprint}\n"
            f"Objectives {declaration.objectives_fingerprint} ({declaration.config.objectives})\n"
        )
    return report + _readiness_text(readiness)


def _error_report(
    args: argparse.Namespace, message: str, *, readiness: dict[str, Any] | None = None
) -> str:
    from cayu.evals.objectives import PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION

    if args.output_format != "json":
        return ""
    document: dict[str, Any] = {
        "schema_version": PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION,
        "error": {"code": _COMMAND_FAILED, "message": message},
    }
    if readiness is not None:
        document["improvement_readiness"] = readiness
    return _json(document)


# What an improvement mission on Cayu Cloud needs from the project, checked locally:
# objectives, an eval target, and for each target a host scorer and a held-out split.
# None of it is a validation error: a project that wants no missions is still valid.
_GUIDE = "`cayu guide improvable-agents`"


def _missing(code: str, message: str, fix: str, eval_target: str | None = None) -> dict[str, Any]:
    return {"code": code, "eval_target": eval_target, "message": message, "fix": fix}


def _unloaded_readiness(code: str | None) -> dict[str, Any] | None:
    if code is None:
        return None
    if code == "no_improvement_declaration":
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
        lines.append(f"- {item['code']}{target}: {item['message']} Fix: {item['fix']}")
    return "\n".join(lines) + "\n"


def _overwritten_input(
    output: str | None, start: Path, declaration: ProjectImprovementDeclaration | None
) -> Path | None:
    """The input an ``--output`` path would replace: a ``pyproject.toml`` discovery may
    read, or a path the declaration protects, including anything inside a protected
    directory."""

    if output is None:
        return None
    destination = Path(output).resolve()
    directory = start.resolve()
    inputs = [candidate / "pyproject.toml" for candidate in (directory, *directory.parents)]
    if declaration is not None:
        inputs.extend(declaration.root / path for path in declaration.protected_paths)
    for path in inputs:
        if destination == path or (path.is_dir() and destination.is_relative_to(path)):
            return path
        try:
            if destination.exists() and path.exists() and os.path.samefile(destination, path):
                return path
        except OSError:
            continue
    return None


def _json(document: dict[str, Any]) -> str:
    return json.dumps(document, indent=2, sort_keys=True) + "\n"
