from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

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
        # The same day-old cache the notice uses, or one bounded PyPI request; any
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


def _command_specs() -> tuple[
    tuple[
        str,
        Callable[[argparse._SubParsersAction], None],
        Callable[[argparse.Namespace], int],
    ],
    ...,
]:
    from cayu.cli.agent import add_agent_parser, run_agent
    from cayu.cli.artifact import add_artifact_parser, run_artifact
    from cayu.cli.auth import add_auth_parser, run_auth
    from cayu.cli.check import add_check_parser, run_check
    from cayu.cli.cloud import add_cloud_parser, run_cloud
    from cayu.cli.console import add_console_parser, run_console
    from cayu.cli.dashboard import add_dashboard_parser, run_dashboard
    from cayu.cli.data_move import add_data_move_parser, run_data_move_command
    from cayu.cli.dev import add_dev_parser, run_dev
    from cayu.cli.diagnostics import add_diagnostics_parser, run_diagnostics
    from cayu.cli.doctor import add_doctor_parser, run_doctor
    from cayu.cli.environment import add_environment_parser, run_environment
    from cayu.cli.evals import add_eval_parser, run_eval_command
    from cayu.cli.execution_profile import (
        add_execution_profile_parser,
        run_execution_profile,
    )
    from cayu.cli.generate import add_generate_parser, run_generate
    from cayu.cli.grants import add_grants_parser, run_grants
    from cayu.cli.guide import add_guide_parser, run_guide
    from cayu.cli.inbox import add_inbox_parser, run_inbox
    from cayu.cli.inspect import add_inspect_parser, run_inspect
    from cayu.cli.keys import add_keys_parser, run_keys
    from cayu.cli.knowledge import add_knowledge_parser, run_knowledge
    from cayu.cli.lambda_microvm import add_lambda_microvm_parser, run_lambda_microvm
    from cayu.cli.memberships import add_memberships_parser, run_memberships
    from cayu.cli.objectives import add_objectives_parser, run_objectives
    from cayu.cli.preauthorizations import (
        add_preauthorizations_parser,
        run_preauthorizations,
    )
    from cayu.cli.providers import add_providers_parser, run_providers
    from cayu.cli.recovery import add_recovery_parser, run_recovery
    from cayu.cli.scaffold import add_new_parser, run_new
    from cayu.cli.serve import add_serve_parser, run_serve
    from cayu.cli.session import add_session_parser, run_session
    from cayu.cli.storage import add_storage_parser, run_storage
    from cayu.cli.task import add_task_parser, run_task
    from cayu.cli.tools import add_tools_parser, run_tools
    from cayu.cli.usage import add_usage_parser, run_usage
    from cayu.cli.worker import add_worker_parser, run_worker

    return (
        ("agent", add_agent_parser, run_agent),
        ("artifact", add_artifact_parser, run_artifact),
        ("auth", add_auth_parser, run_auth),
        ("check", add_check_parser, run_check),
        ("cloud", add_cloud_parser, run_cloud),
        ("console", add_console_parser, run_console),
        ("dashboard", add_dashboard_parser, run_dashboard),
        ("data-move", add_data_move_parser, run_data_move_command),
        ("dev", add_dev_parser, run_dev),
        ("diagnostics", add_diagnostics_parser, run_diagnostics),
        ("doctor", add_doctor_parser, run_doctor),
        ("environment", add_environment_parser, run_environment),
        ("eval", add_eval_parser, run_eval_command),
        ("execution-profile", add_execution_profile_parser, run_execution_profile),
        ("generate", add_generate_parser, run_generate),
        ("grants", add_grants_parser, run_grants),
        ("guide", add_guide_parser, run_guide),
        ("inbox", add_inbox_parser, run_inbox),
        ("inspect", add_inspect_parser, run_inspect),
        ("keys", add_keys_parser, run_keys),
        ("knowledge", add_knowledge_parser, run_knowledge),
        ("lambda-microvm", add_lambda_microvm_parser, run_lambda_microvm),
        ("memberships", add_memberships_parser, run_memberships),
        ("new", add_new_parser, run_new),
        ("objectives", add_objectives_parser, run_objectives),
        ("preauthorizations", add_preauthorizations_parser, run_preauthorizations),
        ("providers", add_providers_parser, run_providers),
        ("recovery", add_recovery_parser, run_recovery),
        ("serve", add_serve_parser, run_serve),
        ("session", add_session_parser, run_session),
        ("storage", add_storage_parser, run_storage),
        ("task", add_task_parser, run_task),
        ("tools", add_tools_parser, run_tools),
        ("usage", add_usage_parser, run_usage),
        ("worker", add_worker_parser, run_worker),
    )


def _build_parser() -> argparse.ArgumentParser:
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

    for name, add_parser, runner in _command_specs():
        add_parser(subparsers)
        subparsers.choices[name].set_defaults(_runner=runner)

    return parser


def _newer_release_notice(arguments: list[str]) -> None:
    # `cayu new` prints its own notice, with the command that scaffolds with the
    # newer release, before it creates anything; `cayu version --json` reports it in
    # its own output.
    if arguments and (
        arguments[0] == "new" or (arguments[0] == "version" and "--json" in arguments)
    ):
        return
    from cayu.cli._release_check import print_newer_release_notice

    print_newer_release_notice(arguments)


def main(argv: list[str] | None = None) -> int:
    """Run one `cayu` command, then mention a newer release on stderr at most once a day."""

    arguments = sys.argv[1:] if argv is None else argv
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

    parser = _build_parser()
    args = parser.parse_args(attach_cursor_values(parser, arguments))
    runner = getattr(args, "_runner", None)
    if runner is not None:
        return runner(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
