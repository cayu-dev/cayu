"""The Organization a command outside `cayu cloud` acts in when it reads or changes a Cloud Agent.

`cayu` gives `--organization` to every such command that takes `--application`
(`add_organization_options`), and `main` keeps what it named while the command runs
(`acting_as_named`). `cayu.cli.cloud.cloud_client` signs in there, whichever command asks, and the
commands printed for a person to run next name it too (`organization_words`), so a copied one
reaches the same Agent. Without the option, `CAYU_CLOUD_ORGANIZATION` chooses, as in `cayu cloud`.
"""

from __future__ import annotations

import argparse
import os
import shlex
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

_DESTINATION = "cloud_organization"
_NAMED: ContextVar[str | None] = ContextVar("cayu_cloud_organization", default=None)


def add_organization_options(parser: argparse.ArgumentParser) -> None:
    """Give `--organization` to ``parser`` and each command under it that takes `--application`."""

    if "--application" in parser._option_string_actions:
        parser.add_argument(
            "--organization",
            dest=_DESTINATION,
            metavar="ORG_ID",
            help=(
                "With --application: act in this Cayu Cloud Organization (its id, one of `cayu "
                "cloud organizations`) for this command only. Defaults to "
                "CAYU_CLOUD_ORGANIZATION, then to where the login or context acts. An "
                "Organization API key acts only in its own."
            ),
        )
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            # An alias is the same parser under another name.
            for command in {id(item): item for item in action.choices.values()}.values():
                add_organization_options(command)


@contextmanager
def acting_as_named(args: argparse.Namespace) -> Iterator[None]:
    """Act in the Organization ``args`` name while the command runs."""

    token = _NAMED.set(getattr(args, _DESTINATION, None))
    try:
        yield
    finally:
        _NAMED.reset(token)


def names_organization_alone(args: argparse.Namespace) -> bool:
    """Whether ``args`` name an Organization but no Cloud Agent, which nothing would act on."""

    return getattr(args, _DESTINATION, None) is not None and args.application is None


def named_organization() -> str | None:
    """What the running command's `--organization` names; None without it."""

    return _NAMED.get()


def organization_words(organization: str | None = None) -> list[str]:
    """The option that makes a command act in ``organization``, or without one in the
    Organization this command named, by its option or its environment; empty when neither did."""

    from cayu.cli.cloud import _ORGANIZATION_VARIABLE

    named = organization or named_organization() or os.environ.get(_ORGANIZATION_VARIABLE)
    return ["--organization", named] if named else []


def agent_command(words: Sequence[str]) -> str:
    """``words`` as a command for a shell, which acts in the Organization this one did when it
    names a Cloud Agent. A `cayu cloud` command already names its own."""

    outside = "--application" in words and tuple(words[:2]) != ("cayu", "cloud")
    return shlex.join([*words, *(organization_words() if outside else ())])
