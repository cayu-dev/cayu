"""``cayu session discard-sandbox``: go on without the files a sandbox still owes."""

from __future__ import annotations

import argparse
import asyncio
import getpass
from typing import Any

from cayu.cli._output import add_output_options


def add_discard_sandbox_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "discard-sandbox",
        help="Give up the files a session's sandbox still owes, and remove the sandbox.",
        description=(
            "Let a session go on or end whose workspace was never copied back and never will "
            "be, for example because its container is gone. The files are lost, also when the "
            "sandbox could still have given them back; --recover-first tries that once more. "
            "The sandbox is removed; if its provider doesn't confirm that, the answer names it, "
            "for you to check there. It also removes the sandbox that a lost worker left "
            "behind a failed session. Who asked and why is kept in the session's history. A "
            "session that a live worker holds is refused, and so is one with nothing to "
            "discard. It opens the project's application in this process, because the "
            "sandbox is reached through the environment that application registers."
        ),
    )
    parser.add_argument("session_id")
    parser.add_argument("--reason", required=True, help="Why, recorded with the session.")
    parser.add_argument(
        "--recover-first",
        action="store_true",
        help=(
            "First try once more to copy the files back, also when a worker still holds the "
            "session for that, and give them up only if it fails. If there is no way to try, "
            "nothing is given up, and the answer says so."
        ),
    )
    parser.add_argument(
        "--target",
        metavar="MODULE:FACTORY",
        help="Override project discovery with a module:factory target.",
    )
    parser.add_argument(
        "--as",
        dest="discarded_by",
        metavar="SUBJECT",
        help="Who it is recorded as (default: local:<your user name>).",
    )
    add_output_options(parser, formats=("json", "table"))


def run_discard_sandbox(args: argparse.Namespace) -> dict[str, Any]:
    """Carry the request out. ``discarded`` is false if a live owner holds the session, and
    if the files were copied back after all, which ``saved`` says."""

    if not args.reason.strip():
        raise ValueError("--reason must not be blank.")
    return asyncio.run(_discard(args))


async def _discard(args: argparse.Namespace) -> dict[str, Any]:
    from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
    from cayu.cli.project import (
        ProjectError,
        build_project_app,
        close_project_app,
        project_context,
        resolve_project,
    )
    from cayu.sessions.recovery import IncompleteSessionRecoveryAction

    subject = args.discarded_by
    if subject is None:
        try:
            subject = f"local:{getpass.getuser()}"
        except (KeyError, OSError):
            raise ValueError("Can't tell your user name; name yourself with --as.") from None
    actor = ResolutionActor(subject=subject, source=ResolutionActorSource.REQUEST)
    try:
        project = resolve_project(args.target, command="cayu session discard-sandbox")
        with project_context(project.root):
            app = build_project_app(project.target, command="Session discard-sandbox")
            try:
                result = await app.discard_session_sandbox(
                    args.session_id,
                    reason=args.reason,
                    discarded_by=actor,
                    recover_first=args.recover_first,
                )
            except KeyError as missing:
                if await app.session_store.load(args.session_id) is None:
                    raise ValueError(f"Session not found: {args.session_id}") from None
                raise ValueError(str(missing)) from None
            finally:
                await close_project_app(app)
    except ProjectError as error:
        raise ValueError(str(error)) from None
    discarded = IncompleteSessionRecoveryAction.DISCARDED_SANDBOX in result.actions
    return {
        "discarded": discarded,
        "saved": not discarded
        and IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION in result.actions,
        "session_id": args.session_id,
        "status": result.status.value,
        "actions": [action.value for action in result.actions],
        "message": result.message,
    }
