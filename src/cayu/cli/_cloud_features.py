"""`cayu cloud features list|show|enable|disable`: the Organization's built-in features.

A built-in feature is something Cayu Cloud runs for the Organization as built-in Agents, such
as continuous improvement (Compass alone, or with Compound and Arena) or Console. Each command
calls the Organization's built-in features routes (`/v1/organization/builtin-features`) with the
`cayu cloud login` (or a selected context's API key) and prints the feature as text, or the
JSON envelope with `--json`.

Reading needs a developer or an admin, or an API key that can read. `enable` and `disable` need
a signed-in Organization admin; Cloud refuses an API key. A change only records what the
Organization asked for: the feature is `pending` until Cloud has carried it out, then `applied`,
or `failed` with `last_error`, the request still standing.

The command names no feature or level of its own: it sends what it is given and reports Cloud's
refusal of a feature or level it doesn't have, so it keeps working as Cloud adds features.
"""

from __future__ import annotations

import argparse
import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_PATH = "/v1/organization/builtin-features"
#: The `features` commands that change what the Organization asked for.
WRITES = ("enable", "disable")
#: A feature's name as Cloud gives it (such as a paused Compass's), put into a command only
#: when it is one.
FEATURE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")


def resume_command(
    feature: object, reason: object, recovery_arguments: Sequence[str] = ()
) -> str | None:
    """The whole command that turns ``feature`` on again for what it paused, in the Cloud and
    Organization the pause was read in (``recovery_arguments``): with ``--level LEVEL`` when
    the feature is on at a level without the paused Agent (``not_in_level``), since enabling
    without one keeps that level. Never with ``--api-key-file``: only a signed-in Organization
    admin changes a feature, and an explicit key would take precedence over their login. None
    for a feature name that isn't one."""

    if not isinstance(feature, str) or not FEATURE_NAME.fullmatch(feature):
        return None
    scope = list(recovery_arguments)
    if "--api-key-file" in scope:
        index = scope.index("--api-key-file")
        del scope[index : index + 2]
    command = ["cayu", "cloud", *scope, "features", "enable", feature]
    if reason == "not_in_level":
        command += ["--level", "LEVEL"]
    return shlex.join(command)


UNSUPPORTED = "This Cayu Cloud doesn't support built-in features; it may be older than them."
_ERROR_LIMIT = 500
#: Every field's label is padded to the longest one's, "Last error:".
_LABEL_WIDTH = len("Last error:")


def add_features_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `features` to `cayu cloud`."""

    group = commands.add_parser(
        "features",
        help="Show and turn on or off the Organization's built-in features.",
        description=(
            "Show the built-in features Cayu Cloud runs for the Organization, such as "
            "continuous improvement or Console, and turn them on or off. Reading needs a "
            "developer or an admin; a change needs a signed-in Organization admin "
            "(`cayu cloud login`), since Cloud refuses an API key there."
        ),
    )
    actions = group.add_subparsers(dest="features_command", required=True)
    listed = actions.add_parser(
        "list",
        help="List every built-in feature and where it stands.",
        description=(
            "List every built-in feature, the ones the Organization never asked for included: "
            "its status, level, revision and the built-in Agents it runs, with their versions."
        ),
    )
    add_output_argument(listed, render_features)

    show = actions.add_parser(
        "show",
        help="Show one built-in feature.",
        description="Show one built-in feature: its status, level, revision and Agents.",
    )
    _add_feature_argument(show)
    add_output_argument(show, render_features)

    enable = actions.add_parser(
        "enable",
        help="Turn a built-in feature on.",
        description=(
            "Ask Cayu Cloud to turn a built-in feature on. A feature with levels (continuous "
            "improvement: compass or full) needs --level the first time; later, a change "
            "without one keeps the level it had. The feature is pending until Cloud has "
            "carried the change out; `features show` says when it is applied."
        ),
    )
    _add_feature_argument(enable)
    enable.add_argument(
        "--level",
        help="The level to run it at, such as compass or full for improvement; see `show`.",
    )
    _add_revision_argument(enable)
    add_output_argument(enable, render_features)

    disable = actions.add_parser(
        "disable",
        help="Turn a built-in feature off.",
        description=(
            "Ask Cayu Cloud to turn a built-in feature off. Its built-in Agents are stopped, "
            "and their data is kept, so turning it on again resumes them. Turning continuous "
            "improvement off pauses the Agents enrolled in its Compass and their grants, and "
            "turning it on brings them back as they were; an older Cayu Cloud refuses instead "
            "while Agents are enrolled (compass_enrollments_active). Turning off a feature "
            "never asked for changes nothing."
        ),
    )
    _add_feature_argument(disable)
    _add_revision_argument(disable)
    add_output_argument(disable, render_features)


def _add_feature_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "feature", help="The feature's name, such as improvement or console (see `list`)."
    )


def _add_revision_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expected-revision",
        type=_revision,
        metavar="N",
        help=(
            "Change it only if it is still at this revision, from `show` (0 for a feature "
            "never asked for); otherwise Cloud refuses and nothing changes."
        ),
    )


def _revision(value: str) -> int:
    if not value.isdecimal():
        raise argparse.ArgumentTypeError("must be a whole number, 0 or more")
    return int(value)


def features_command(arguments: argparse.Namespace, *, client: CloudApiClient) -> dict[str, Any]:
    """Run one `cayu cloud features` command and return its JSON answer."""

    action = arguments.features_command
    try:
        result = _request(arguments, client=client)
    except CloudApiError as exc:
        raise _explained(exc, arguments) from None
    return {"operation": f"features.{action}", "result": result}


def _request(arguments: argparse.Namespace, *, client: CloudApiClient) -> dict[str, Any]:
    action = arguments.features_command
    if action == "list":
        listing = client.request("GET", _PATH)
        items = listing.get("items")
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise CloudApiError(
                "api_response_invalid", "Cayu Cloud's list of built-in features is invalid."
            )
        return {"items": items}
    path = f"{_PATH}/{quote(arguments.feature, safe='')}"
    if action == "show":
        return client.request("GET", path)
    payload: dict[str, object] = {"desired": "enabled" if action == "enable" else "disabled"}
    if getattr(arguments, "level", None) is not None:
        payload["level"] = arguments.level
    if arguments.expected_revision is not None:
        payload["expected_revision"] = arguments.expected_revision
    return client.request("PUT", path, payload=payload)


def _explained(exc: CloudApiError, arguments: argparse.Namespace) -> CloudApiError:
    """``exc`` in words: a Cloud without built-in features, a change made in between, or who
    may change a feature. Cloud's other refusals keep its own code and message."""

    if exc.status_code == 405 or (
        exc.status_code == 404 and exc.uncoded and exc.detail in {None, "Not Found"}
    ):
        return _reworded(exc, UNSUPPORTED, category="builtin_features_unsupported")
    action = arguments.features_command
    if exc.code == "builtin_feature_conflict":
        revision = (exc.body or {}).get("revision")
        now = (
            f" It is at revision {revision} now: check it with `cayu cloud features show "
            f"{_cell(arguments.feature)}`, then run the command again with "
            f"--expected-revision {revision}."
            if type(revision) is int and revision >= 0
            else " Check it with `cayu cloud features show` and run the command again."
        )
        return _reworded(exc, f"{exc}{now}")
    if exc.status_code == 403 and exc.uncoded and action in WRITES:
        # A bare 403 is Cloud's sign-in or admin check.
        return _reworded(
            exc,
            f"`cayu cloud features {action}` needs a signed-in Organization admin "
            "(`cayu cloud login`); an Organization API key can't change built-in features.",
            category="organization_admin_required",
        )
    return exc


def _reworded(exc: CloudApiError, message: str, *, category: str | None = None) -> CloudApiError:
    return CloudApiError(
        category or exc.category,
        message,
        status_code=exc.status_code,
        detail=exc.detail,
        code=exc.code,
        rejected_fields=exc.rejected_fields,
        body=exc.body,
        transport_error=exc.transport_error,
        request=exc.request,
        retry_after=exc.retry_after,
        validation_messages=exc.validation_messages,
        structured=exc.structured,
        reported_code=exc.reported_code,
    )


def render_features(output: Mapping[str, Any]) -> str:
    """What `list`, `show`, `enable` and `disable` print without `--json`."""

    result = output["result"]
    if output["operation"] == "features.list":
        items = result["items"]
        if not items:
            return "This Organization has no built-in features."
        blocks = [_feature_lines(item) for item in items]
        return "\n\n".join("\n".join(block) for block in blocks)
    lines = _feature_lines(result)
    changed = output["operation"] in {"features.enable", "features.disable"}
    if changed and result.get("status") == "pending":
        lines += [
            "",
            "Cayu Cloud carries the change out in the background; "
            f"`cayu cloud features show {_cell(result.get('feature'))}` says when it is "
            "applied.",
        ]
    return "\n".join(lines)


def _feature_lines(feature: Mapping[str, Any]) -> list[str]:
    lines = [f"{_cell(feature.get('feature'))}: {_status(feature.get('status'))}"]
    wanted = _cell(feature.get("desired"))
    level = feature.get("level")
    if level is not None:
        wanted += f", level {_cell(level)}"
    fields: list[tuple[str, str]] = [("Asked for", wanted)]
    levels = feature.get("levels")
    if isinstance(levels, list) and levels:
        fields.append(("Levels", ", ".join(_cell(item) for item in levels)))
    products = feature.get("products")
    if isinstance(products, list) and products:
        fields.append(("Products", ", ".join(_cell(item) for item in products)))
    applied = feature.get("applied_revision")
    revision = _cell(feature.get("revision"))
    if applied is not None:
        revision += f" (applied: {_cell(applied)})"
    fields.append(("Revision", revision))
    if feature.get("changed_at") is not None or feature.get("changed_by") is not None:
        fields.append(
            ("Changed", f"{_cell(feature.get('changed_at'))} by {_cell(feature.get('changed_by'))}")
        )
    error = feature.get("last_error")
    if error is not None:
        fields.append(("Last error", _cell(error, limit=_ERROR_LIMIT)))
    lines += [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]
    agents = feature.get("agents")
    rows = _agent_rows(agents if isinstance(agents, list) else [])
    if rows:
        lines.append("  Agents:")
        lines += [f"    {line}" for line in _table(("PRODUCT", "AGENT", "VERSION"), rows)]
    else:
        lines.append(f"  {'Agents:'.ljust(_LABEL_WIDTH)} none")
    return lines


def _agent_rows(agents: Sequence[Any]) -> list[tuple[str, str, str]]:
    return [
        (
            _cell(agent.get("product")),
            _cell(agent.get("application_id")),
            _cell(agent.get("version")),
        )
        for agent in agents
        if isinstance(agent, dict)
    ]


def _status(value: object) -> str:
    return "not requested" if value == "not_requested" else _cell(value)
