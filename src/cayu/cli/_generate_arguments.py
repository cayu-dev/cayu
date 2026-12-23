"""The `cayu generate` options, without the generator models `run_generate` imports."""

from __future__ import annotations

import argparse
from typing import Any

from cayu.cli._output import add_output_options

# `cayu generate slice --environment` values that are not environment names.
SLICE_NO_ENVIRONMENT = "none"
SLICE_APPLICATION_ENVIRONMENT = "default"


def add_generate_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "generate",
        help="Plan or add reviewable generated Cayu application slices.",
        description=(
            "Plan or add reviewable generated Cayu application slices. "
            "Use `--dry-run` to inspect the plan without writing files."
        ),
    )
    generators = parser.add_subparsers(dest="generate_command", required=True)
    slice_parser = generators.add_parser(
        "slice",
        help="Add one agent, typed tool, runtime test, and trajectory eval.",
        description=(
            "Add one agent, typed tool, runtime test, and trajectory eval. "
            "Finish the generated tracer bullet, then run its verification commands."
        ),
    )
    slice_parser.add_argument("name", help="snake_case agent/slice name.")
    slice_parser.add_argument("--tool", required=True, help="snake_case tool name.")
    slice_parser.add_argument(
        "--effect",
        choices=("none", "idempotent", "external"),
        required=True,
        help="Declared ToolEffect. See `cayu guide tool-effects` for the decision table.",
    )
    slice_parser.add_argument(
        "--environment",
        default=SLICE_NO_ENVIRONMENT,
        metavar="NAME",
        help=(
            "Environment the new agent's runs use when a request names none: "
            f"'{SLICE_NO_ENVIRONMENT}' (default) registers it with NO_ENVIRONMENT, so "
            "this tool-only agent gets no workspace, runner or sandbox; "
            f"'{SLICE_APPLICATION_ENVIRONMENT}' keeps the application default "
            "environment; any other value names a registered environment."
        ),
    )
    slice_parser.add_argument("--dry-run", action="store_true", help="Plan without writes.")
    add_output_options(slice_parser)
    tool_parser = generators.add_parser(
        "tool",
        help="Attach the first generated tool tracer bullet to the starter agent.",
        description=(
            "Attach the first generated tool tracer bullet to the starter agent. "
            "Finish its domain behavior, then run `cayu check`."
        ),
    )
    tool_parser.add_argument("name", help="snake_case tool name.")
    tool_parser.add_argument(
        "--agent",
        required=True,
        help="Existing scaffolded starter agent name.",
    )
    tool_parser.add_argument(
        "--effect",
        choices=("none", "idempotent", "external"),
        required=True,
        help="Declared ToolEffect. See `cayu guide tool-effects` for the decision table.",
    )
    tool_parser.add_argument("--dry-run", action="store_true", help="Plan without writes.")
    add_output_options(tool_parser)
    portable = generators.add_parser(
        "portable",
        help="Generate a single-turn evaluation adapter and its scripted test.",
        description=(
            "Record the final tool call in an isolated evaluation. "
            "Run the generated test before deploying the project."
        ),
    )
    portable.add_argument("--agent", required=True, help="Registered agent name.")
    portable.add_argument("--answer-tool", required=True, help="Final answer tool to record.")
    portable.add_argument("--dry-run", action="store_true", help="Plan without writes.")
    add_output_options(portable)
    service_context_parser = generators.add_parser(
        "service-context",
        help="Migrate a generated maintained service to Cayu project context assembly.",
        description=(
            "Safely add the framework-owned project_context pass-through required for "
            "zero-code Developer dashboard features. Customized factories receive manual "
            "guidance."
        ),
    )
    service_context_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan without writes.",
    )
    add_output_options(service_context_parser)
    add_preset_parser(generators)


def add_preset_parser(generators: argparse._SubParsersAction) -> None:
    from cayu.cli.scaffold_plan import ADAPTERS, PRESETS

    parser = generators.add_parser(
        "preset",
        help="Convert this scaffolded project to another preset, such as coding with Docker.",
        description=(
            "Convert this scaffolded project to another preset with the same templates "
            "`cayu new` uses. Files you changed are never overwritten: they are reported "
            "as conflicts and nothing is written. Use `--dry-run` to review the plan."
        ),
    )
    parser.add_argument(
        "preset",
        choices=tuple(spec.name for spec in PRESETS),
        help="Target preset.",
    )
    parser.add_argument(
        "--execution",
        choices=tuple(spec.name for spec in ADAPTERS if spec.kind == "execution"),
        help="Target execution adapter (default: the project's declared execution).",
    )
    parser.add_argument(
        "--provider",
        choices=tuple(spec.name for spec in ADAPTERS if spec.kind == "provider"),
        help="Target provider adapter (default: the project's declared provider).",
    )
    parser.add_argument(
        "--with",
        dest="with_capabilities",
        action="append",
        default=[],
        metavar="CAPABILITY",
        help="Enable a maintained optional capability, as with `cayu new`.",
    )
    parser.add_argument(
        "--without",
        dest="without_capabilities",
        action="append",
        default=[],
        metavar="CAPABILITY",
        help="Turn off a default capability of the target preset, as with `cayu new`.",
    )
    parser.add_argument(
        "--agent-name",
        help="Registered first-agent name (default: the name in agents/agent.py).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan without writes.")
    add_output_options(parser)


def run_generate(args: argparse.Namespace) -> int:
    from cayu.cli.generate import run_generate

    return run_generate(args)
