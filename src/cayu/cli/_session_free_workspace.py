"""``cayu session free-workspace``: let others write where a lost worker of a session wrote."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from cayu.cli._output import add_output_options


def add_free_workspace_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "free-workspace",
        help="Free the workspace that a lost worker of a session had for itself.",
        description=(
            "For NativeBinding(exclusive_writes=True). Cayu frees such a workspace by itself "
            "once it can tell that every command of the worker has stopped. It can't after a "
            "restart of the container or the machine, from another host, or if a command's "
            "supervisor was killed. Make sure first that nothing of the session still runs: "
            "Cayu doesn't check it, and another session may write to the workspace right "
            "after this. A session that still runs in a live process on this host is refused, "
            "and so is one that has no workspace. The files aren't touched."
        ),
    )
    parser.add_argument("session_id")
    parser.add_argument("--reason", required=True, help="Why, for the application's log.")
    parser.add_argument(
        "--target",
        metavar="MODULE:FACTORY",
        help="Override project discovery with a module:factory target.",
    )
    add_output_options(parser, formats=("json", "table"))


def run_free_workspace(args: argparse.Namespace) -> dict[str, Any]:
    if not args.reason.strip():
        raise ValueError("--reason must not be blank.")
    return asyncio.run(_free(args))


async def _free(args: argparse.Namespace) -> dict[str, Any]:
    from cayu.cli.project import (
        ProjectError,
        build_project_app,
        close_project_app,
        project_context,
        resolve_project,
    )

    try:
        project = resolve_project(args.target, command="cayu session free-workspace")
        with project_context(project.root):
            app = build_project_app(project.target, command="Session free-workspace")
            try:
                await app.free_session_workspace(args.session_id, reason=args.reason)
            except KeyError:
                raise ValueError(f"Session not found: {args.session_id}") from None
            finally:
                await close_project_app(app)
    except ProjectError as error:
        raise ValueError(str(error)) from None
    return {"freed": True, "session_id": args.session_id}
