"""What `service status` says about a system Agent.

System Agents are the install's own services, which Cloud calls directly. The install names
them in its settings, and Cloud records whether an Agent's service was one when it was last
published or restarted.

``service status`` reports ``system`` from the install's current setting and
``recorded_system`` from the service's last publish or restart; `system_change_warning` says
when they differ. A Cloud that doesn't report ``recorded_system`` reports the recorded value as
``system``, and gets no warning.
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from typing import Any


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
