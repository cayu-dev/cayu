from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

from cayu._version import package_version


def _version() -> str:
    return package_version()


def _run_version(args: argparse.Namespace) -> int:
    if not getattr(args, "json", False):
        print(f"cayu {_version()}")
        return 0
    import json

    from cayu.cli._release_check import (
        install_method,
        installed_release,
        newer_release,
        newer_release_notice,
    )

    installed = installed_release()
    method = install_method()
    newer = None
    if method != "source":
        # The same cached answer the notice uses, or one bounded PyPI request; any
        # failure reads as "not known" and never fails the command.
        try:
            newer = newer_release(installed)
        except Exception:
            newer = None
    print(
        json.dumps(
            {
                "schema_version": "1",
                "version": installed,
                "install_method": method,
                "newer_release": None if newer is None else newer_release_notice(newer, method),
            },
            sort_keys=True,
        )
    )
    return 0


class _Command(NamedTuple):
    """One ``cayu`` command: where its parser and runner live, and its one-line help.

    The help is the same text the command's module gives ``add_parser``; it is kept here
    so ``cayu --help`` can list every command without importing any of them.
    """

    module: str
    add_parser: str
    runner: str
    help: str


_COMMANDS: dict[str, _Command] = {
    "agent": _Command(
        "cayu.cli.agent", "add_agent_parser", "run_agent", "Manage portable Cayu agents."
    ),
    "artifact": _Command(
        "cayu.cli.artifact",
        "add_artifact_parser",
        "run_artifact",
        "Inspect an agent's saved files.",
    ),
    "auth": _Command(
        "cayu.cli.auth", "add_auth_parser", "run_auth", "Manage local provider sign-ins."
    ),
    "budget": _Command(
        "cayu.cli.budget",
        "add_budget_parser",
        "run_budget",
        "Manage self-hosted budget amounts and settle late provider charges.",
    ),
    "check": _Command(
        "cayu.cli.check",
        "add_check_parser",
        "run_check",
        "Validate a booted Cayu project with actionable diagnostics.",
    ),
    "cloud": _Command("cayu.cli.cloud", "add_cloud_parser", "run_cloud", "Manage Cayu Cloud."),
    "console": _Command(
        "cayu.cli.console",
        "add_console_parser",
        "run_console",
        "Open an IPython console with a booted Cayu application.",
    ),
    "dashboard": _Command(
        "cayu.cli.dashboard",
        "add_dashboard_parser",
        "run_dashboard",
        "Manage the bundled Cayu Developer dashboard source.",
    ),
    "data-move": _Command(
        "cayu.cli.data_move",
        "add_data_move_parser",
        "run_data_move_command",
        "Run a data move: copy or reshape records, item by item or all or nothing.",
    ),
    "dev": _Command(
        "cayu.cli.dev",
        "add_dev_parser",
        "run_dev",
        "Local development helpers, such as a throwaway PostgreSQL for the tests.",
    ),
    "diagnostics": _Command(
        "cayu.cli.diagnostics",
        "add_diagnostics_parser",
        "run_diagnostics",
        "Read live diagnostics from a running Cayu server.",
    ),
    "doctor": _Command(
        "cayu.cli._doctor_arguments",
        "add_doctor_parser",
        "run_doctor",
        "Write a bounded, redacted diagnostic support bundle.",
    ),
    "environment": _Command(
        "cayu.cli.environment",
        "add_environment_parser",
        "run_environment",
        "Inspect an agent's environments.",
    ),
    "eval": _Command(
        "cayu.cli.evals",
        "add_eval_parser",
        "run_eval_command",
        "Run and report Cayu runtime-native evals.",
    ),
    "execution-profile": _Command(
        "cayu.cli.execution_profile",
        "add_execution_profile_parser",
        "run_execution_profile",
        "Predict whether stored sessions resume on this release.",
    ),
    "generate": _Command(
        "cayu.cli._generate_arguments",
        "add_generate_parser",
        "run_generate",
        "Plan or add reviewable generated Cayu application slices.",
    ),
    "grants": _Command(
        "cayu.cli.grants",
        "add_grants_parser",
        "run_grants",
        "List, inspect and revoke remembered approvals.",
    ),
    "guide": _Command(
        "cayu.cli.guide",
        "add_guide_parser",
        "run_guide",
        "Print package-shipped Cayu application guidance.",
    ),
    "inbox": _Command(
        "cayu.cli.inbox",
        "add_inbox_parser",
        "run_inbox",
        "Review and decide what an agent is waiting on a person for.",
    ),
    "inspect": _Command(
        "cayu.cli.inspect",
        "add_inspect_parser",
        "run_inspect",
        "Describe a booted Cayu project without running it.",
    ),
    "kept-runs": _Command(
        "cayu.cli.kept_runs",
        "add_kept_runs_parser",
        "run_kept_runs",
        "List and drop kept coding CLI run directories.",
    ),
    "keys": _Command(
        "cayu.cli.keys",
        "add_keys_parser",
        "run_keys",
        "Generate and check keys that Cayu reads from the environment.",
    ),
    "knowledge": _Command(
        "cayu.cli.knowledge",
        "add_knowledge_parser",
        "run_knowledge",
        "Inspect and add knowledge, keep or drop proposals, archive kept entries, "
        "and prune expired ones.",
    ),
    "lambda-microvm": _Command(
        "cayu.cli.lambda_microvm",
        "add_lambda_microvm_parser",
        "run_lambda_microvm",
        "Manage AWS Lambda MicroVM support artifacts.",
    ),
    "memberships": _Command(
        "cayu.cli.memberships",
        "add_memberships_parser",
        "run_memberships",
        "List, add and remove the members of an application's organizations.",
    ),
    "metrics": _Command(
        "cayu.cli.metrics",
        "add_metrics_parser",
        "run_metrics",
        "Inspect declared metrics and targets offline.",
    ),
    "new": _Command(
        "cayu.cli.scaffold", "add_new_parser", "run_new", "Scaffold a new Cayu agent project."
    ),
    "objectives": _Command(
        "cayu.cli.objectives",
        "add_objectives_parser",
        "run_objectives",
        "Validate the project's objectives and improvement evals.",
    ),
    "preauthorizations": _Command(
        "cayu.cli.preauthorizations",
        "add_preauthorizations_parser",
        "run_preauthorizations",
        "Authorize one exact tool call for a task before it runs.",
    ),
    "providers": _Command(
        "cayu.cli.providers",
        "add_providers_parser",
        "run_providers",
        "Check the model providers a Cayu project registers.",
    ),
    "recovery": _Command(
        "cayu.cli.recovery",
        "add_recovery_parser",
        "run_recovery",
        "Plan and execute bounded recovery through the registered application.",
    ),
    "serve": _Command(
        "cayu.cli.serve",
        "add_serve_parser",
        "run_serve",
        "Serve a configured Cayu project's API and Developer dashboard.",
    ),
    "session": _Command(
        "cayu.cli.session",
        "add_session_parser",
        "run_session",
        "Inspect durable sessions, start or continue one, and resolve provider work.",
    ),
    "storage": _Command(
        "cayu.cli.storage",
        "add_storage_parser",
        "run_storage",
        "Inspect, migrate, and export Cayu storage.",
    ),
    "task": _Command(
        "cayu.cli.task", "add_task_parser", "run_task", "Inspect and control durable tasks."
    ),
    "tools": _Command(
        "cayu.cli.tools",
        "add_tools_parser",
        "run_tools",
        "Work with an agent's tools from the terminal.",
    ),
    "usage": _Command(
        "cayu.cli.usage",
        "add_usage_parser",
        "run_usage",
        "Inspect event-window usage and session starts.",
    ),
    "worker": _Command(
        "cayu.cli.worker",
        "add_worker_parser",
        "run_worker",
        "Run a configured Cayu worker entrypoint.",
    ),
}

# Commands that run the application rather than operate on it; they never print
# the newer-release notice.
_APPLICATION_PROCESS_COMMANDS = frozenset({"serve", "worker"})


def _load_command(
    name: str,
) -> tuple[
    Callable[[argparse._SubParsersAction], None],
    Callable[[argparse.Namespace], int],
]:
    command = _COMMANDS[name]
    module = importlib.import_module(command.module)
    return getattr(module, command.add_parser), getattr(module, command.runner)


def _selected_command(arguments: Sequence[str]) -> str | None:
    """The command ``arguments`` name, found the way argparse finds it.

    The top-level parser has only flag options, so the command is the first token
    that is not an option, or the token after ``--``.
    """

    for index, token in enumerate(arguments):
        if token == "--":
            return arguments[index + 1] if index + 1 < len(arguments) else None
        if not token.startswith("-"):
            return token
    return None


def _build_parser(commands: Iterable[str] | None = None) -> argparse.ArgumentParser:
    """The ``cayu`` parser, with every command's own parser or only ``commands``'.

    A command left out still appears, with its help, in ``cayu --help`` and in the
    choices argparse reports, but its module is not imported; parsing a command line
    that names it would find no options, so pass every command a line can name.
    """

    from cayu.cli._agent_commands import add_organization_options

    loaded = set(_COMMANDS) if commands is None else set(commands) & set(_COMMANDS)
    parser = argparse.ArgumentParser(
        prog="cayu",
        description="Build, evaluate and operate agents with the Cayu Python framework.",
    )
    parser.add_argument("--version", action="version", version=f"cayu {_version()}")
    subparsers = parser.add_subparsers(dest="command")

    version_parser = subparsers.add_parser(
        "version",
        help="Print the Cayu version.",
        description="Print the installed Cayu version, then return to `cayu --help`.",
    )
    version_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the version, how Cayu was installed and any newer release as JSON.",
    )
    version_parser.set_defaults(_runner=_run_version)

    for name, command in _COMMANDS.items():
        if name not in loaded:
            subparsers.add_parser(name, help=command.help)
            continue
        add_parser, runner = _load_command(name)
        add_parser(subparsers)
        subparsers.choices[name].set_defaults(_runner=runner)
        if name != "cloud":
            # `cayu cloud` has its own, for the commands that name no Agent too.
            add_organization_options(subparsers.choices[name])

    return parser


def _newer_release_notice(arguments: list[str]) -> None:
    # `cayu new` prints its own notice, with the command that scaffolds with the
    # newer release, before it creates anything; `cayu version --json` reports it in
    # its own output.
    if arguments and (
        arguments[0] == "new" or (arguments[0] == "version" and "--json" in arguments)
    ):
        return
    # `cayu serve` and `cayu worker` are the deployed application's own processes:
    # their output goes to logs and the project's lock fixes their release, so the
    # notice has no reader and the lookup no use. Skip them before any cache read.
    if arguments and arguments[0] in _APPLICATION_PROCESS_COMMANDS:
        return
    from cayu.cli._output import noted_output_kind
    from cayu.cli._release_check import print_newer_release_notice

    print_newer_release_notice(arguments, output=noted_output_kind())


def main(argv: list[str] | None = None) -> int:
    """Run one `cayu` command, then mention a newer release on stderr once a day per session."""

    arguments = sys.argv[1:] if argv is None else argv
    from cayu.cli._output import forget_output_kind

    forget_output_kind()
    try:
        code = _run_command(arguments)
    except SystemExit:
        _newer_release_notice(arguments)
        raise
    _newer_release_notice(arguments)
    return code


def _run_command(arguments: list[str]) -> int:
    if arguments and arguments[0] == "cloud":
        from cayu.cli.cloud import run_cloud_cli

        return run_cloud_cli(arguments[1:])

    from cayu.cli._cursor_arguments import attach_cursor_values

    selected = _selected_command(arguments)
    parser = _build_parser(() if selected is None else (selected,))
    args = parser.parse_args(attach_cursor_values(parser, arguments))
    from cayu.cli._output import keeping_cloud_login, note_output_kind, parsed_output_kind

    note_output_kind(parsed_output_kind(args))
    runner = getattr(args, "_runner", None)
    if runner is not None:
        from cayu.cli._agent_commands import acting_as_named, names_organization_alone

        if names_organization_alone(args):
            parser.error("--organization applies only with --application")
        with acting_as_named(args), keeping_cloud_login(args):
            return runner(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
