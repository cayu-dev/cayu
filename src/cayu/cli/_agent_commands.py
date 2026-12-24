"""The commands `cayu` prints for a person to run next against a Cayu Cloud Agent.

The commands outside `cayu cloud` take the Organization they act in from
`CAYU_CLOUD_ORGANIZATION` alone, so one printed by a command that named it repeats the variable:
a copied command then reaches the same Agent, also from a shell that doesn't set it.
"""

from __future__ import annotations

import os
import shlex
from collections.abc import Sequence


def organization_prefix(organization: str | None = None) -> str:
    """What to write before a command so that it acts in ``organization``, or without one in the
    Organization this command's environment names; empty when neither does."""

    from cayu.cli.cloud import _ORGANIZATION_VARIABLE

    named = organization or os.environ.get(_ORGANIZATION_VARIABLE)
    return f"{_ORGANIZATION_VARIABLE}={shlex.quote(named)} " if named else ""


def agent_command(words: Sequence[str]) -> str:
    """``words`` as a command for a shell, which acts in the Organization this one did when it
    names a Cloud Agent. A `cayu cloud` command names its Organization by its own option."""

    outside = "--application" in words and tuple(words[:2]) != ("cayu", "cloud")
    return (organization_prefix() if outside else "") + shlex.join(words)
