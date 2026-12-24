"""Who makes a decision that `cayu` sends Cayu Cloud under a person's login.

A coding agent decides with the login of the person it works for, so the login alone can't tell
the two apart. Cloud keeps what the `X-Cayu-Actor` header says beside the person whose authority
the decision has: `person`, or `agent:NAME[:SESSION]`. It is a record only: it changes nothing
about who may decide, and a Cloud that doesn't read it ignores it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import TextIO

ACTOR_HEADER = "X-Cayu-Actor"
#: Names the agent that decides, for a caller that sets no marker of its own.
ACTING_AGENT_VARIABLE = "CAYU_ACTING_AGENT"
#: What coding agents set in the commands they run, to name the session running them.
AGENT_SESSION_VARIABLES = {
    "CLAUDE_CODE_SESSION_ID": "claude-code",
    "CODEX_THREAD_ID": "codex",
    "ANTIGRAVITY_CONVERSATION_ID": "antigravity",
}
ACTOR_TYPES = ("person", "agent")
_AGENT = re.compile(r"[a-z0-9][a-z0-9._-]*(:[!-~]+)?")


def acting_agent(value: str) -> str:
    """An `--acting-agent` value, `NAME` or `NAME:SESSION`."""

    if _AGENT.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            "name the agent as NAME or NAME:SESSION, where NAME is lowercase letters, digits, "
            "dots, dashes and underscores, and SESSION has no spaces"
        )
    return value


def add_acting_agent_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--acting-agent",
        type=acting_agent,
        metavar="NAME[:SESSION]",
        help=(
            "The agent deciding for you, with its session if it has one, which Cayu Cloud "
            "records beside you. Claude Code, Codex and Antigravity are recognized; any other "
            f"agent can set {ACTING_AGENT_VARIABLE} instead."
        ),
    )


def add_actor_filter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-type",
        choices=ACTOR_TYPES,
        help=(
            "Only decisions a person made themselves, or only those an agent made for one. A "
            "decision whose caller didn't say is in neither."
        ),
    )
    parser.add_argument(
        "--acting-agent", metavar="NAME", help="Only decisions this agent made for a person."
    )


def actor_headers(
    given: str | None,
    *,
    environ: Mapping[str, str] = os.environ,
    stream: TextIO | None = None,
) -> dict[str, str]:
    """The header that says who decides: the agent named by ``given``, by
    `CAYU_ACTING_AGENT` or by a coding agent's own marker, else the person at the terminal.
    Nobody is named without either, or when several agents' markers are set."""

    named = given
    if named is None and (said := environ.get(ACTING_AGENT_VARIABLE, "").strip()):
        try:
            named = acting_agent(said)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f"{ACTING_AGENT_VARIABLE}: {exc}.") from None
    if named is None:
        marks = [
            (name, session)
            for variable, name in AGENT_SESSION_VARIABLES.items()
            if (session := environ.get(variable, "").strip())
        ]
        if len(marks) > 1:
            # One agent runs another, and the markers don't say which of them decides.
            return {}
        for name, session in marks:
            marked = f"{name}:{session}"
            # A session id that can't go in a header is left out; the agent is still named.
            named = marked if _AGENT.fullmatch(marked) else name
    if named is not None:
        return {ACTOR_HEADER: f"agent:{named}"}
    terminal = sys.stdin if stream is None else stream
    try:
        at_terminal = terminal is not None and terminal.isatty()
    except (AttributeError, ValueError):
        at_terminal = False
    return {ACTOR_HEADER: "person"} if at_terminal else {}


def deciding_headers(given: str | None) -> dict[str, str]:
    """`actor_headers` for a `cayu cloud` command, which refuses a bad name as invalid input."""

    from cayu.cli._cloud_api import CloudApiError

    try:
        return actor_headers(given)
    except ValueError as exc:
        raise CloudApiError("invalid_input", str(exc)) from None
