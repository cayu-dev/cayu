"""`cayu cloud admin`'s registration, and what `service status` says about a system Agent.

System Agents are the install's own services, which Cloud calls directly. The install names
them in its settings, and Cloud records whether an Agent's service was one when it was last
published or restarted.

``service status`` reports ``system`` from the install's current setting and
``recorded_system`` from the service's last publish or restart; `system_change_warning` says
when they differ. A Cloud that doesn't report ``recorded_system`` reports the recorded value as
``system``, and gets no warning.
"""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from cayu.cli._cloud_admin_operations import (
    OPERATION_GROUPS,
    add_operation_parsers,
    operation_command,
)
from cayu.cli._cloud_admin_platform import (
    PLATFORM_ADMIN_GROUPS,
    add_platform_admin_parsers,
    platform_admin_command,
)
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_arena_enrollments import (
    add_arena_enrollments_parser,
    arena_enrollments_command,
)
from cayu.cli._cloud_runtime_record import add_runtime_record_parser, runtime_record_command


def add_admin_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    application: Callable[[str], str],
    seconds: Callable[[str], float],
    organization_help: str,
) -> None:
    """``application`` checks an Agent slug argument, ``seconds`` a wait argument, and
    ``organization_help`` describes the acting `--organization`."""

    admin = commands.add_parser(
        "admin",
        help="Administer the install: its configuration, platform administrators, access "
        "requests, and repairs on any Organization's Agents (Cayu platform administrators).",
        description=(
            "Read how this Cayu Cloud install is configured, list its Arena case enrollments "
            "and its Organizations, manage its platform administrators and access requests, "
            "and read or repair any Organization's Agents: their runtime records, moves, "
            "leases and archives. These need a signed-in Cayu platform administrator (`cayu "
            "cloud login`); an Organization admin or an API key can't. The exceptions are "
            "`runtimes`, `cleanup` and `activity-reader`, which act in one Organization: Cloud "
            "lets its developers and admins run `runtimes` and `cleanup`, and its admins "
            "`activity-reader`."
        ),
    )
    actions = admin.add_subparsers(dest="admin_command", required=True)
    add_arena_enrollments_parser(actions)
    add_runtime_record_parser(actions, application=application)
    add_platform_admin_parsers(actions, application=application)
    add_operation_parsers(actions, seconds=seconds, organization_help=organization_help)


def admin_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    recovery_arguments: Sequence[str] = (),
    application_id: Callable[[CloudApiClient, str], str],
    validate_wait: Callable[[float, float], None],
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
) -> dict[str, Any]:
    """``recovery_arguments`` are the command's own ``--context`` and ``--api-key-file``;
    ``application_id`` resolves an `--application` in the acting Organization."""

    if arguments.admin_command == "arena-enrollments":
        return arena_enrollments_command(arguments, client=client)
    if arguments.admin_command == "runtime-record":
        return runtime_record_command(
            arguments, client=client, recovery_arguments=recovery_arguments
        )
    if arguments.admin_command in PLATFORM_ADMIN_GROUPS:
        return platform_admin_command(
            arguments, client=client, recovery_arguments=recovery_arguments
        )
    if arguments.admin_command in OPERATION_GROUPS:
        return operation_command(
            arguments,
            client=client,
            application_id=application_id,
            validate_wait=validate_wait,
            is_transient=is_transient,
            transient_limit=transient_limit,
        )
    raise ValueError(f"Unknown admin command {arguments.admin_command!r}.")


def system_change_warning(
    service: Mapping[str, Any],
    *,
    application: str,
    recovery_arguments: Sequence[str] = (),
) -> str | None:
    """A warning when the Agent's service was recorded under an older system Agent setting.

    The restart command it names keeps ``recovery_arguments`` (the status command's own
    ``--context`` and ``--api-key-file``), so it restarts the same Cloud's Agent.
    """

    current, recorded = service.get("system"), service.get("recorded_system")
    if type(current) is not bool or type(recorded) is not bool or current == recorded:
        return None
    command = shlex.join(
        ["cayu", "cloud", *recovery_arguments, "service", "restart", "--application", application]
    )
    restart = f"`{command}`"
    if current:
        return (
            "The install now names this Agent one of its system Agents, but its service was "
            "last published or restarted before that and is recorded as not one "
            "(`recorded_system: false`). The install's default idle timeout may still apply "
            f"to its web process until its next publish or restart ({restart})."
        )
    return (
        "The install no longer names this Agent one of its system Agents, but its service was "
        "last published or restarted as one (`recorded_system: true`) and keeps that until its "
        f"next publish or restart ({restart})."
    )
