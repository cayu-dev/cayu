"""Read a project's declared metric catalog without loading application code."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

from cayu.cli._output import add_output_options, terminal_safe
from cayu.cli.objectives import _REPORT_HELP, run_declaration

if TYPE_CHECKING:
    from cayu.evals.objectives import ProjectImprovementDeclaration


def add_metrics_parser(subparsers: Any) -> None:
    group = subparsers.add_parser(
        "metrics",
        help="Inspect declared metrics and targets offline.",
        description="Use cayu metrics list to inspect a project's metrics and targets offline.",
    )
    commands = group.add_subparsers(dest="metrics_command", required=True)
    listing = commands.add_parser(
        "list",
        help="List built-in and custom metrics without measuring them.",
        description="Show declared targets and sources offline. No project code runs and no outcomes are measured.",
    )
    listing.add_argument(
        "project",
        nargs="?",
        metavar="PROJECT_DIR",
        help="Directory to search upward from (default: the working directory).",
    )
    add_output_options(listing, default="table", output_help=_REPORT_HELP)


def run_metrics(args: argparse.Namespace) -> int:
    return run_declaration(args, listing=True)


def catalog_report(args: argparse.Namespace, declaration: ProjectImprovementDeclaration) -> str:
    from cayu.evals.metric_catalog import project_metric_catalog

    catalog = project_metric_catalog(declaration).model_dump(mode="json")
    if args.output_format == "json":
        return json.dumps(catalog, indent=2, sort_keys=True) + "\n"
    lines = ["Declared metrics"]
    width = max(len(row["id"]) for row in catalog["metrics"])
    units = [
        row["unit"].replace("_", " ").replace("money", row.get("currency", "money"))
        if row["id"] == "cost"
        else row.get("currency", row["unit"])
        for row in catalog["metrics"]
    ]
    unit_width = max(map(len, units))
    for row, unit in zip(catalog["metrics"], units, strict=True):
        target = row["target"] if row["target"] is not None else "no numeric target"
        floor = "  suite floor applies" if row.get("suite_floor") else ""
        lines.append(
            f"{row['id']:<{width}}  {row['direction']}  {unit:<{unit_width}}  {target}{floor}"
        )
        if "source" in row:
            source = row["source"]
            name = source.get("scorer") or source.get("connection") or source["check"]
            baseline = row["baseline"]
            reference = (
                baseline.get("sample")
                or f"{baseline['release']} [{baseline['start']}, {baseline['end']})"
            )
            lines.extend(
                [
                    f"  {row['display_name']} · {source['kind']} {name} ({source['revision']})",
                    f"  {row['meaning']}",
                    f"  Baseline {baseline['kind']} {reference} · minimum gain {row['minimum_gain']} · host checks pending",
                ]
            )
    return "".join(terminal_safe(line) + "\n" for line in lines)
