"""``cayu session workspace``: an isolated fork's workspace branch on a running application."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any
from urllib.parse import quote

from cayu.cli._output import add_output_options, print_table

_ABOUT = (
    "A fork made with an isolated workspace runs on a branch of its source's workspace. "
    "The branch is held by the process that made the fork, so these commands reach that "
    "running application: --server-url for a running server, --application for a Cayu "
    "Cloud Agent (both need developer or admin access). A session database cannot show "
    "another process's branches, so there is no local target."
)


def add_session_workspace_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "workspace",
        help="List, read, publish or discard isolated forks' workspace branches.",
        description=_ABOUT,
    )
    actions = parser.add_subparsers(dest="workspace_command", required=True)
    helps = {
        "list": "List the fork branches the application holds.",
        "changes": (
            "Show the paths a fork changed against its baseline and the change-set digest "
            "that publish takes."
        ),
        "publish": (
            "Apply exactly the change set --digest names to the fork's source workspace. "
            "Nothing is applied when the branch changed since, or when a path conflicts with "
            "the source; a committed publish closes the branch, so the fork can't be resumed."
        ),
        "discard": (
            "Roll the fork's branch back without changing the source; the fork can't be "
            "resumed afterwards."
        ),
    }
    for name, text in helps.items():
        action = actions.add_parser(name, help=text, description=f"{text} {_ABOUT}")
        if name != "list":
            action.add_argument("session_id", help="The fork's session ID.")
        if name == "publish":
            action.add_argument(
                "--digest", required=True, help="The change_set_digest `changes` printed."
            )
        _add_target_options(action)
        add_output_options(action, formats=("json", "table"), default="table")


def _add_target_options(parser: argparse.ArgumentParser) -> None:
    from cayu.cli._read_targets import add_read_target_options

    add_read_target_options(parser, allow_store=False)


def run_session_workspace(args: argparse.Namespace) -> int:
    from cayu.cli._cloud_agent_api import CayuApiError, CayuApiNotFound
    from cayu.cli._output import terminal_safe
    from cayu.cli.environment import _open_api, _target

    try:
        if args.context is not None and args.application is None:
            raise ValueError("--context applies only with --application.")
        api = _open_api(_target(args))
        try:
            result = _call(args, api)
        except CayuApiNotFound:
            raise ValueError(f"No workspace branch is held for fork: {args.session_id}") from None
        except CayuApiError as exc:
            if exc.detail and exc.category == "request_rejected":
                raise ValueError(exc.detail) from None
            raise
        finally:
            api.close()
    except Exception as exc:
        if args.output_format == "json":
            error = {"code": "SESSION_WORKSPACE_FAILED", "message": str(exc)}
            print(json.dumps({"schema_version": "1", "error": error}, sort_keys=True))
        else:
            print(f"error: {terminal_safe(str(exc))}", file=sys.stderr)
        return 1
    _render(args, result)
    if args.workspace_command == "publish":
        return 0 if result.get("status") == "committed" else 1
    return 0


def _call(args: argparse.Namespace, api: Any) -> dict[str, Any]:
    if args.workspace_command == "list":
        return api.get("/fork-workspaces", resource="fork workspaces")
    path = f"/sessions/{quote(args.session_id, safe='')}/fork-workspace"
    if args.workspace_command == "changes":
        return api.get(path, resource="fork workspace")
    body = {"change_set_digest": args.digest} if args.workspace_command == "publish" else {}
    return api.mutate(f"{path}/{args.workspace_command}", body, resource="fork workspace")


def _render(args: argparse.Namespace, result: dict[str, Any]) -> None:
    if args.output_format == "json":
        print(json.dumps({"schema_version": "1", **result}, ensure_ascii=False, sort_keys=True))
        return
    headers = ("session_id", "source_session_id", "branch_id", "lifecycle_status", "active")
    if args.workspace_command == "list":
        print_table(headers, result["branches"])
        return
    if args.workspace_command == "discard":
        print_table(headers, [result])
        return
    from cayu.cli._output import terminal_safe

    # Paths and names come from the fork's agent: never send their control characters.
    branch = result["branch"]
    lines = [
        f"Fork {branch['session_id']}, branch {branch['branch_id']} ({branch['lifecycle_status']})"
    ]
    if args.workspace_command == "changes":
        lines.append(f"change_set_digest: {result['change_set_digest']}")
    else:
        lines.append(f"status: {result['status']}")
        lines.extend(f"conflict: {path}" for path in result["conflict_paths"])
    for line in lines:
        print(terminal_safe(line))
    if args.workspace_command == "changes":
        print_table(("operation", "path"), result["changes"])
